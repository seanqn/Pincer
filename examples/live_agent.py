"""Stream a prompt against llama.cpp or run the hosted OpenAI tool demo."""
import argparse
import asyncio
import os
from uuid import uuid4

from agents import Agent, ModelSettings, Runner, RunConfig, function_tool, set_default_openai_client, set_trace_processors
from openai import AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent
from pincer import OpenAIAgentsTraceAdapter
from pincer.local import QWEN_MODEL, local_chat_model


@function_tool
def lookup_project() -> str:
    """Return a brief description of Pincer."""
    return "Pincer records agent execution events for local inspection."


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="Provider model ID or llama.cpp alias")
    parser.add_argument("--local-url", help="llama.cpp API root, including /v1")
    parser.add_argument("--prompt", default="What is Pincer?", help="User message")
    args = parser.parse_args()
    if args.local_url is None:
        if not args.model:
            parser.error("--model is required for the hosted OpenAI demo.")
        key = os.environ.get("PINCER_OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not key:
            parser.error("Set OPENAI_API_KEY or PINCER_OPENAI_API_KEY.")
    processor = OpenAIAgentsTraceAdapter(f"traces/live-{uuid4().hex}.jsonl")
    set_trace_processors([processor])
    config = RunConfig(trace_include_sensitive_data=False)
    try:
        if args.local_url is not None:
            print(f"Trace: {processor.path}", flush=True)
            async with local_chat_model(args.local_url, model=args.model or QWEN_MODEL) as model:
                agent = Agent(
                    name="Pincer local demo", model=model,
                    model_settings=ModelSettings(max_tokens=256, temperature=0),
                )
                result = Runner.run_streamed(agent, args.prompt, max_turns=1, run_config=config)
                async for event in result.stream_events():
                    if event.type == "raw_response_event" and isinstance(
                        event.data, ResponseTextDeltaEvent
                    ):
                        print(event.data.delta, end="", flush=True)
                print()
        else:
            async with AsyncOpenAI(api_key=key, max_retries=0, timeout=30.0) as client:
                set_default_openai_client(client, use_for_tracing=False)
                agent = Agent(
                    name="Pincer demo", model=args.model,
                    instructions="Call lookup_project once, then summarize its result in one sentence.",
                    tools=[lookup_project], model_settings=ModelSettings(max_tokens=256),
                )
                result = await Runner.run(agent, args.prompt, max_turns=3, run_config=config)
                print(result.final_output)
    finally:
        set_trace_processors([])
        processor.shutdown()
        print(f"Trace: {processor.path}; recording errors: {processor.write_errors}")
    if processor.write_errors:
        raise RuntimeError("Trace recording failed")


if __name__ == "__main__":
    asyncio.run(main())
