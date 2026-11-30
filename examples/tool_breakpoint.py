"""Pause before a local tool, inspect its call, and resume in a new process."""
import argparse
import asyncio
import sqlite3
from pathlib import Path
from uuid import uuid4

from agents import Agent, ModelSettings, RunConfig, Runner, function_tool, set_trace_processors
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.tracing import generation_span, trace
from agents.usage import Usage
from openai import OpenAIError
from openai.types.responses import ResponseFunctionToolCall, ResponseOutputMessage, ResponseOutputText

from pincer import OpenAIAgentsTraceAdapter
from pincer.debugger import TraceView
from pincer.local import QWEN_MODEL, local_chat_model
from pincer.runner import RecoveryProfile, recover_checkpoint, resume_breakpoint, save_breakpoint
from pincer.trace import iter_events


@function_tool(needs_approval=True, failure_error_function=None)
def lookup(topic: str) -> str:
    """Describe the supplied topic."""
    print("Invoked local tool: lookup")
    return f"{topic} records agent traces locally."


class FakeModel(Model):
    def __init__(self, *, interrupt: bool = False) -> None:
        self.interrupt = interrupt

    async def get_response(self, system_instructions, input, *args, **kwargs):
        with generation_span(model="fake"):
            for item in input:
                if item.get("type") == "function_call_output":
                    if self.interrupt:
                        raise RuntimeError("Demo interrupted after saving the tool result")
                    message = ResponseOutputMessage(
                        id="msg_demo", type="message", role="assistant", status="completed",
                        content=[ResponseOutputText(
                            type="output_text", text=item["output"], annotations=[],
                        )],
                    )
                    return ModelResponse([message], Usage(requests=1), None)
            call = ResponseFunctionToolCall(
                type="function_call", name="lookup", call_id="call_demo",
                arguments='{"topic": "Pincer"}',
            )
            return ModelResponse([call], Usage(requests=1), None)

    async def stream_response(self, *args, **kwargs):
        raise NotImplementedError("This demo uses the non-streaming runner")
        yield


def recovery_profile(*, interrupt: bool = False) -> RecoveryProfile:
    agent = Agent(name="breakpoint demo", model=FakeModel(interrupt=interrupt), tools=[lookup])
    config = RunConfig(trace_include_sensitive_data=False)
    return RecoveryProfile("pincer-breakpoint-demo-v1", agent, config)


async def _run_phase(
    phase: str, directory: Path, profile: RecoveryProfile, *, streamed: bool = False,
) -> None:
    checkpoint_path = directory / "checkpoint.sqlite3"
    trace_name = "paused.jsonl" if phase == "pause" else f"resumed-{uuid4().hex}.jsonl"
    agent, config = profile.agent, profile.run_config
    processor = OpenAIAgentsTraceAdapter(directory / trace_name)
    set_trace_processors([processor])
    try:
        print(f"Trace: {processor.path}", flush=True)
        with trace(f"Tool breakpoint {phase}"):
            if phase == "pause":
                if streamed:
                    result = Runner.run_streamed(
                        agent, "Describe Pincer", max_turns=3, run_config=config,
                    )
                    async for _ in result.stream_events():
                        pass
                else:
                    result = await Runner.run(agent, "Describe Pincer", max_turns=3, run_config=config)
                breakpoint = save_breakpoint(
                    checkpoint_path, result.to_state(), configuration_id=profile.configuration_id,
                    trace_adapter=processor,
                )
            else:
                continue_run = recover_checkpoint if phase == "recover" else resume_breakpoint
                result = await continue_run(
                    agent, checkpoint_path, run_config=config,
                    configuration_id=profile.configuration_id, trace_adapter=processor,
                )
    finally:
        set_trace_processors([])
        processor.shutdown()

    if processor.write_errors:
        raise RuntimeError(f"Trace recording failed ({processor.write_errors} write errors)")
    if phase == "pause":
        print(f"Checkpoint: {checkpoint_path}")
        print(TraceView(iter_events(processor.path)).listing(breakpoint=breakpoint))
    elif result.interruptions:
        print(f"Paused for tool approval. Inspect {checkpoint_path} before continuing.")
    else:
        print(result.final_output)


async def run(
    phase: str, directory: Path, *, local_url: str | None = None, model: str = QWEN_MODEL,
) -> None:
    if local_url is None:
        await _run_phase(phase, directory, recovery_profile(interrupt=phase == "interrupt"))
        return

    async with local_chat_model(local_url, model=model) as chat_model:
        agent = Agent(
            name="local breakpoint demo", model=chat_model, tools=[lookup],
            instructions="Call lookup with topic Pincer once, then summarize its result.",
            model_settings=ModelSettings(tool_choice="lookup", max_tokens=128, temperature=0),
        )
        profile = RecoveryProfile(
            f"pincer-local-breakpoint-v1:{local_url.rstrip('/')}:{model}",
            agent,
            RunConfig(trace_include_sensitive_data=False),
        )
        await _run_phase(phase, directory, profile, streamed=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("pause", "resume", "interrupt", "recover"))
    parser.add_argument("directory", type=Path, help="local directory for the trace and checkpoint")
    parser.add_argument("--local-url", help="llama.cpp API root, including /v1")
    parser.add_argument("--model", help=f"llama.cpp alias (default: {QWEN_MODEL})")
    args = parser.parse_args()
    if args.local_url is not None and args.phase == "interrupt":
        parser.error("The interrupt phase uses the offline demo model.")
    if args.model is not None and args.local_url is None:
        parser.error("--model requires --local-url.")
    try:
        asyncio.run(run(
            args.phase, args.directory, local_url=args.local_url, model=args.model or QWEN_MODEL,
        ))
    except (OpenAIError, OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        parser.exit(1, f"tool breakpoint: {exc}\n")


if __name__ == "__main__":
    main()
