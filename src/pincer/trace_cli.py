"""Run a local prompt with live tracing, or display an existing trace."""
import argparse
import asyncio
import json
import sys
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep
from uuid import uuid4

from agents import Agent, ModelSettings, RunConfig, Runner, set_trace_processors
from agents.tracing import trace
from agents.stream_events import StreamEvent

from .adapter import OpenAIAgentsTraceAdapter
from .local import QWEN_MODEL, local_chat_model
from .trace import TraceFollower, iter_events


_OUTPUT_KINDS = {
    "response.output_text.delta": "text",
    "response.function_call_arguments.delta": "tool_arguments",
    "response.reasoning_text.delta": "reasoning_text",
    "response.reasoning_summary_text.delta": "reasoning_summary",
    "response.refusal.delta": "refusal",
}


@dataclass(frozen=True)
class ModelOutputDelta:
    sequence: int
    kind: str
    text: str
    item_id: str | None
    output_index: int | None
    first_output_seconds: float | None


async def model_output_deltas(
    events: AsyncIterator[StreamEvent], *, request_started_at: float,
) -> AsyncIterator[ModelOutputDelta]:
    """Yield visible model payloads in SDK observation order as the run advances."""
    sequence = 0
    async for event in events:
        if event.type != "raw_response_event":
            continue
        data = event.data
        kind = _OUTPUT_KINDS.get(data.type)
        if kind is None:
            continue
        delta = getattr(data, "delta", None)
        if not isinstance(delta, str) or not delta:
            continue
        sequence += 1
        yield ModelOutputDelta(
            sequence=sequence,
            kind=kind,
            text=delta,
            item_id=getattr(data, "item_id", None),
            output_index=getattr(data, "output_index", None),
            first_output_seconds=monotonic() - request_started_at if sequence == 1 else None,
        )


def _format_model_output(details: dict) -> str:
    fields = [f"Model output {details['sequence']:04d}", details["output_kind"]]
    if details["output_index"] is not None:
        fields.append(f"item={details['output_index']}")
    if details["first_output_seconds"] is not None:
        fields.append(f"first output in {details['first_output_seconds']:.3f}s")
    content = details["content"]
    fields.append("[content omitted]" if content is None else json.dumps(content, ensure_ascii=True))
    return " | ".join(fields)


def format_event(record: dict, *, verbose: bool = False) -> str:
    if verbose:
        return json.dumps(record, ensure_ascii=True)
    event = record["event"]
    details = record["details"]
    if event == "model.output.delta":
        return _format_model_output(details)
    label = details.get("name", details.get("model", details.get("role", record["kind"])))
    fields = [
        f'{record["sequence"]:04d}', event, json.dumps(label),
        json.dumps(record["status"])[1:-1],
    ]
    if record.get("started_at") and record.get("ended_at"):
        try:
            started = datetime.fromisoformat(record["started_at"])
            ended = datetime.fromisoformat(record["ended_at"])
            fields.append(f"{(ended - started).total_seconds():.3f}s")
        except (TypeError, ValueError):
            pass
    if "usage" in details:
        fields.append("usage=" + json.dumps(details["usage"], separators=(",", ":")))
    if record["error"]:
        fields.append("error=" + json.dumps(record["error"], separators=(",", ":")))
    return " ".join(fields)


async def _run_local(args: argparse.Namespace) -> None:
    path = args.output or Path("traces") / f"live-{uuid4().hex}.jsonl"
    display_error = None
    model_span_id = None

    def display(record: dict) -> None:
        nonlocal display_error, model_span_id
        # This command runs exactly one model turn. Keep its start identity even
        # if the SDK queues the last deltas until after the span has ended.
        if record["event"] == "span.started" and record["kind"] == "model":
            model_span_id = record["span_id"]
        if display_error is None:
            try:
                print(format_event(record, verbose=args.verbose), flush=True)
            except OSError as exc:
                display_error = exc

    processor = OpenAIAgentsTraceAdapter(path, on_record=display)
    set_trace_processors([processor])
    try:
        print(f"Trace: {json.dumps(str(path))}", file=sys.stderr, flush=True)
        async with local_chat_model(args.local_url, model=args.model) as model:
            agent = Agent(
                name="Pincer local", model=model,
                model_settings=ModelSettings(max_tokens=256, temperature=0),
            )
            with trace("Pincer local") as run_trace:
                if not args.no_store_prompt:
                    processor.record_message(run_trace.trace_id, 1, "user", args.prompt)
                turn_id = uuid4().hex
                request_started_at = monotonic()
                result = Runner.run_streamed(
                    agent, args.prompt, max_turns=1,
                    run_config=RunConfig(trace_include_sensitive_data=False),
                )
                async for delta in model_output_deltas(
                    result.stream_events(), request_started_at=request_started_at,
                ):
                    content = delta.text if delta.kind == "text" or args.store_model_content else None
                    processor.record_model_output(
                        run_trace.trace_id,
                        turn_id=turn_id,
                        sequence=delta.sequence,
                        output_kind=delta.kind,
                        content=content,
                        span_id=model_span_id,
                        item_id=delta.item_id or None,
                        output_index=delta.output_index,
                        first_output_seconds=delta.first_output_seconds,
                    )
                reply = result.final_output
                if isinstance(reply, str):
                    processor.record_message(run_trace.trace_id, 1, "assistant", reply)
    finally:
        set_trace_processors([])
        processor.shutdown()
        if processor.write_errors:
            print(f"Trace recording errors: {processor.write_errors}", file=sys.stderr)

    if processor.write_errors:
        raise RuntimeError("Trace recording failed")
    if display_error is not None:
        raise display_error
    if reply is not None:
        print(f"Reply: {json.dumps(reply)}", file=sys.stderr if args.verbose else sys.stdout)


def _view(args: argparse.Namespace) -> None:
    if args.follow:
        with args.trace.open("rb") as stream:
            follower = TraceFollower(stream)
            while True:
                for record in follower.read_available():
                    print(format_event(record, verbose=args.verbose), flush=True)
                sleep(0.1)
    else:
        for record in iter_events(args.trace):
            print(format_event(record, verbose=args.verbose))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="pincer trace", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    local = commands.add_parser("local", help="submit a prompt and display trace events live")
    local.add_argument("--prompt", required=True, help="user message")
    local.add_argument("--local-url", default="http://127.0.0.1:8090/v1", help="llama.cpp API root")
    local.add_argument("--model", default=QWEN_MODEL, help="llama.cpp model alias")
    local.add_argument("--output", type=Path, help="new JSONL trace path")
    local.add_argument("--no-store-prompt", action="store_true", help="omit the user message from the trace")
    local.add_argument(
        "--store-model-content", action="store_true",
        help="also store non-text model payloads such as tool arguments and reasoning output",
    )
    view = commands.add_parser("view", help="display JSONL records from a trace file")
    view.add_argument("trace", type=Path)
    view.add_argument("--follow", action="store_true", help="watch for new records until Ctrl-C")
    for command in (local, view):
        command.add_argument("-v", "--verbose", action="store_true", help="emit full records as JSONL")
    args = parser.parse_args(argv)
    try:
        if args.command == "local":
            asyncio.run(_run_local(args))
        else:
            _view(args)
    except KeyboardInterrupt:
        parser.exit(130)
    except Exception as exc:
        parser.exit(1, f"pincer trace: {json.dumps(str(exc))}\n")
