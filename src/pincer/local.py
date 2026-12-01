"""Connect an Agents SDK model to a locally hosted Chat Completions API."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from agents import OpenAIChatCompletionsModel
from openai import AsyncOpenAI, DefaultAsyncHttpxClient, omit

QWEN_MODEL = "qwen2.5-0.5b-instruct"


@asynccontextmanager
async def local_chat_model(
    base_url: str, *, model: str = QWEN_MODEL,
) -> AsyncIterator[OpenAIChatCompletionsModel]:
    """Use the given API root (including /v1) for the lifetime of an agent run."""
    async with AsyncOpenAI(
        base_url=base_url,
        api_key="local",
        default_headers={
            "Authorization": "Bearer local",
            "OpenAI-Organization": omit,
            "OpenAI-Project": omit,
        },
        http_client=DefaultAsyncHttpxClient(trust_env=False, follow_redirects=False),
        max_retries=0,
        timeout=30.0,
    ) as client:
        yield OpenAIChatCompletionsModel(model=model, openai_client=client)
