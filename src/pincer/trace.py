"""Incremental reader for schema-v1 JSONL events."""
import json
from math import isfinite
from codecs import getincrementaldecoder
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO


class TraceRecordReader:
    """Decode complete records from successive chunks of trace text."""

    def __init__(self) -> None:
        self._pending = ""
        self._line_number = 0
        self._sequence = 0

    def feed(self, text: str) -> Iterator[dict]:
        """Yield complete records. Consume the iterator before feeding more text."""
        lines = (self._pending + text).split("\n")
        self._pending = lines.pop()
        for raw in lines:
            yield self._decode(raw)

    def finish(self) -> Iterator[dict]:
        """At permanent EOF, accept a final record without a newline."""
        if self._pending:
            raw = self._pending
            self._pending = ""
            yield self._decode(raw)

    def _decode(self, raw: str) -> dict:
        self._line_number += 1
        try:
            event = json.loads(raw)
            if not isinstance(event, dict) or event["schema_version"] != 1:
                raise ValueError("unsupported record")
            if type(event["sequence"]) is not int or event["sequence"] <= self._sequence:
                raise ValueError("invalid sequence")
            write_errors = event.get("write_errors", 0)
            if type(write_errors) is not int or write_errors < 0:
                raise ValueError("invalid write error count")
            if event["event"] not in (
                "trace.started", "trace.ended", "span.started", "span.ended",
                "conversation.message", "model.output.delta",
            ):
                raise ValueError("unknown event")
            for key in ("trace_id", "kind", "status"):
                if not isinstance(event[key], str) or not event[key]:
                    raise ValueError("invalid label")
            for key in ("span_id", "parent_id"):
                if event[key] is not None and (
                    not isinstance(event[key], str) or not event[key]
                ):
                    raise ValueError("invalid identifier")
            if (
                event["event"] != "model.output.delta"
                and event["event"].startswith("span.") != (event["span_id"] is not None)
            ):
                raise ValueError("invalid span identifier")
            if not isinstance(event["details"], dict):
                raise ValueError("invalid details")
            if event["event"] == "conversation.message":
                details = event["details"]
                if (
                    event["kind"] != "message"
                    or event["parent_id"] is not None
                    or details["role"] not in ("user", "assistant")
                    or type(details["turn"]) is not int or details["turn"] < 1
                    or not isinstance(details["content"], str)
                ):
                    raise ValueError("invalid conversation message")
            if event["event"] == "model.output.delta":
                self._validate_model_output(event)
            if event["error"] is not None and not isinstance(event["error"], dict):
                raise ValueError("invalid error")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid trace record at line {self._line_number}") from exc
        self._sequence = event["sequence"]
        return event


    @staticmethod
    def _validate_model_output(event: dict) -> None:
        details = event["details"]
        turn_id = details["turn_id"]
        sequence = details["sequence"]
        content = details["content"]
        item_id = details["item_id"]
        index = details["output_index"]
        latency = details["first_output_seconds"]
        if (
            event["kind"] != "model"
            or event["parent_id"] is not None
            or not isinstance(turn_id, str) or not turn_id
            or type(sequence) is not int or sequence < 1
            or details["output_kind"] not in (
                "text", "tool_arguments", "reasoning_text", "reasoning_summary", "refusal",
            )
            or (content is not None and (not isinstance(content, str) or not content))
            or (item_id is not None and (not isinstance(item_id, str) or not item_id))
            or (index is not None and (type(index) is not int or index < 0))
            or (latency is not None and (
                sequence != 1 or type(latency) not in (int, float) or latency < 0
                or (type(latency) is float and not isfinite(latency))
            ))
        ):
            raise ValueError("invalid model output delta")


def iter_events(path: str | Path) -> Iterator[dict]:
    reader = TraceRecordReader()
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield from reader.feed(line)
        yield from reader.finish()


def read_events(path: str | Path) -> list[dict]:
    return list(iter_events(path))


class TraceFollower:
    """Read newly available records from an open, growing trace file."""

    def __init__(self, stream: BinaryIO):
        self._stream = stream
        self._reader = TraceRecordReader()
        self._decode = getincrementaldecoder("utf-8")().decode

    def read_available(self) -> Iterator[dict]:
        # Both the UTF-8 decoder and record reader retain their partial input
        # across polls. An empty read leaves the file position as it is.
        while chunk := self._stream.read(64 * 1024):
            yield from self._reader.feed(self._decode(chunk))
