"""Translate public SDK tracing callbacks to a versioned local event stream."""
from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

from agents.tracing import TracingProcessor

logger = logging.getLogger(__name__)


class OpenAIAgentsTraceAdapter(TracingProcessor):
    """Write one JSON object per callback, without network export.

    One adapter owns one new file; existing files are never overwritten. Callbacks
    serialize under a lock. Writes are unbuffered but not fsynced. Errors are logged
    and counted instead of interrupting the agent. Each record includes the prior
    error count. Inspect ``write_errors`` after running for errors at the end of
    the recording. Do not close this processor while its agents are still running.
    """

    """ 
    Add. note: custom adapter does not perform network requests, but OpenAPI
    Agents SDK default tracing processor does (to export to OpenAI). Registering
    with add_trace_processor() preserves existing processors. To route only through
    this custom processor, set: processor = OpenAIAgentsTraceAdapter("traces.jsonl")
    and set_trace_processors([processor])
    """

    def __init__(
        self, path: str | Path, *, capture_content: bool = False,
        on_record: Callable[[dict], None] | None = None,
    ):
        """Optionally notify a consumer in write order after each successful append.

        The consumer runs synchronously under the lock and must not reenter the adapter.
        """
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        self._file = os.fdopen(fd, "wb", buffering=0)
        self._on_record = on_record
        self.capture_content = capture_content
        self._lock = Lock()
        self._sequence = 0
        self._last_model_spans: dict[str, str] = {}
        self.write_errors = 0

    def _record(self, event: str, item: Any) -> None:
        with self._lock:
            if event == "trace.ended":
                self._last_model_spans.pop(item.trace_id, None)
            try:
                is_span = event.startswith("span.")
                data = item.span_data if is_span else None
                sdk_type = data.type if data is not None else "trace"
                error = item.error if is_span else None
                details: dict[str, Any] = {}
                if data is not None:
                    for key in ("name", "model", "usage"):
                        value = getattr(data, key, None)
                        if value is not None:
                            details[key] = value
                    response = getattr(data, "response", None)
                    if response is not None:
                        details["model"] = response.model
                        if response.usage is not None:
                            details["usage"] = response.usage.model_dump(mode="json")
                    if self.capture_content:
                        details["sdk_data"] = data.export()
                        if sdk_type == "response":
                            details["input"] = data.input
                            details["response"] = (
                                response.model_dump(mode="json") if response else None
                            )
                record = {
                    "source": "openai-agents",
                    "event": event,
                    "trace_id": item.trace_id,
                    "span_id": item.span_id if is_span else None,
                    "parent_id": item.parent_id if is_span else None,
                    "kind": {"function": "tool", "generation": "model", "response": "model"}.get(sdk_type, sdk_type),
                    "sdk_type": sdk_type,
                    "status": (
                        "started" if event.endswith("started") else
                        "ended" if not is_span else
                        "error" if error else "ended_without_reported_error"
                    ),
                    "started_at": item.started_at if is_span else None,
                    "ended_at": item.ended_at if is_span else None,
                    "error": (error if self.capture_content else {"message": "[content omitted]"}) if error else None,
                    "details": details,
                }
                self._append(record)
                if event == "span.ended" and record["kind"] == "model":
                    self._last_model_spans[item.trace_id] = item.span_id
            except Exception:
                self.write_errors += 1
                # Exception text may include user payloads; do not log it.
                logger.error("Pincer could not record a trace event; inspect write_errors.")

            else:
                if self._on_record is not None:
                    self._on_record(record)

    def _append(self, record: dict) -> None:
        """Append a record while holding the adapter lock."""
        record.update(
            schema_version=1, event_id=str(uuid4()), sequence=self._sequence + 1,
            write_errors=self.write_errors, timestamp=datetime.now(timezone.utc).isoformat(),
        )
        encoded = (json.dumps(record, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")
        written = self._file.write(encoded)
        if written != len(encoded):
            if written:
                self._file.close()
            raise OSError("Incomplete trace write")
        self._sequence += 1

    def record_message(self, trace_id: str, turn: int, role: str, content: str) -> None:
        """Record a conversation message on the same sequence as SDK events."""
        self._record_pincer_event(
            trace_id, "conversation.message", "message",
            {"turn": turn, "role": role, "content": content},
        )

    def record_model_output(
        self, trace_id: str, *, turn_id: str, sequence: int, output_kind: str,
        content: str | None, span_id: str | None = None, item_id: str | None = None,
        output_index: int | None = None, first_output_seconds: float | None = None,
    ) -> None:
        """Record one observed delta, with None for content the caller omits."""
        self._record_pincer_event(trace_id, "model.output.delta", "model", {
            "turn_id": turn_id,
            "sequence": sequence,
            "output_kind": output_kind,
            "content": content,
            "item_id": item_id,
            "output_index": output_index,
            "first_output_seconds": first_output_seconds,
        }, span_id=span_id)

    def _record_pincer_event(
        self, trace_id: str, event: str, kind: str, details: dict, *, span_id: str | None = None,
    ) -> None:
        record = {
            "source": "pincer",
            "event": event,
            "trace_id": trace_id,
            "span_id": span_id,
            "parent_id": None,
            "kind": kind,
            "sdk_type": None,
            "status": "recorded",
            "started_at": None,
            "ended_at": None,
            "error": None,
            "details": details,
        }
        with self._lock:
            self._append(record)
            if self._on_record is not None:
                self._on_record(record)

    def last_model_span_id(self, trace_id: str) -> str | None:
        """Return the latest recorded model boundary within an active trace."""
        with self._lock:
            return self._last_model_spans.get(trace_id)

    def on_trace_start(self, trace):
        self._record("trace.started", trace)

    def on_trace_end(self, trace):
        self._record("trace.ended", trace)

    def on_span_start(self, span):
        self._record("span.started", span)

    def on_span_end(self, span):
        self._record("span.ended", span)

    def force_flush(self):
        with self._lock:
            if not self._file.closed:
                self._file.flush()

    def shutdown(self):
        with self._lock:
            if not self._file.closed:
                self._file.close()
