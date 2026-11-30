import asyncio
import json

import httpx2
from agents import Agent, RunConfig, Runner, set_trace_processors

from pincer import OpenAIAgentsTraceAdapter
from pincer import local
from pincer.trace import iter_events


def test_local_model_stream_uses_chat_completions_and_existing_trace(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "hosted-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "hosted-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "hosted-project")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer custom-hosted-key")
    requests = []

    def respond(request):
        requests.append(request)
        chunks = [
            ({"role": "assistant", "content": "ready"}, None),
            ({}, "stop"),
        ]
        events = [
            "data: " + json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": local.QWEN_MODEL,
                "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
            })
            for delta, reason in chunks
        ]
        body = "\n\n".join([*events, "data: [DONE]", ""])
        return httpx2.Response(200, text=body, headers={"Content-Type": "text/event-stream"})

    def client(**kwargs):
        assert kwargs == {"trust_env": False, "follow_redirects": False}
        return httpx2.AsyncClient(transport=httpx2.MockTransport(respond), **kwargs)

    monkeypatch.setattr(local, "DefaultAsyncHttpxClient", client)
    trace_path = tmp_path / "local.jsonl"
    processor = OpenAIAgentsTraceAdapter(trace_path)

    async def run():
        async with local.local_chat_model("http://127.0.0.1:8090/v1") as model:
            result = Runner.run_streamed(
                Agent(name="local test", model=model),
                "Reply with ready",
                run_config=RunConfig(trace_include_sensitive_data=False),
            )
            async for _ in result.stream_events():
                pass
            return result.final_output

    set_trace_processors([processor])
    try:
        assert asyncio.run(run()) == "ready"
    finally:
        set_trace_processors([])
        processor.shutdown()

    request, = requests
    assert str(request.url) == "http://127.0.0.1:8090/v1/chat/completions"
    assert request.headers["Authorization"] == "Bearer local"
    assert "OpenAI-Organization" not in request.headers
    assert "OpenAI-Project" not in request.headers
    assert json.loads(request.content)["stream"] is True
    model_events = [event for event in iter_events(trace_path) if event["kind"] == "model"]
    assert [event["event"] for event in model_events] == ["span.started", "span.ended"]
    assert all(event["details"]["model"] == local.QWEN_MODEL for event in model_events)
    assert "ready" not in trace_path.read_text()
    assert processor.write_errors == 0
