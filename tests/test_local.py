import asyncio
import json

import httpx2
import pytest
from agents import Agent, RunConfig, Runner, set_trace_processors

from examples.tool_breakpoint import run as run_breakpoint
from pincer import OpenAIAgentsTraceAdapter
from pincer import local
from pincer.cli import main
from pincer.runner import read_breakpoint
from pincer.trace import iter_events


@pytest.fixture
def local_requests(monkeypatch, request):
    monkeypatch.setenv("OPENAI_API_KEY", "hosted-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_ORG_ID", "hosted-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "hosted-project")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "Authorization: Bearer custom-hosted-key")
    requests = []

    chunks = getattr(request, "param", [
        ({"role": "assistant", "content": "rea"}, None),
        ({"content": "dy"}, None),
        ({}, "stop"),
    ])

    def respond(request):
        requests.append(request)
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
    return requests


def test_local_model_stream_uses_chat_completions_and_existing_trace(tmp_path, local_requests):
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

    request, = local_requests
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


@pytest.mark.parametrize("omit_prompt", [False, True])
def test_local_trace_command_records_and_displays_conversation(
    tmp_path, local_requests, capsys, omit_prompt,
):
    path = tmp_path / "local.jsonl"
    prompt = "Reply with ready"
    args = ["trace", "local", "--prompt", prompt, "--output", str(path), "-v"]
    if omit_prompt:
        args.append("--no-store-prompt")
    main(args)
    live = capsys.readouterr()
    records = list(iter_events(path))
    assert [json.loads(line) for line in live.out.splitlines()] == records
    assert 'Reply: "ready"' in live.err
    assert json.loads(local_requests[0].content)["messages"][-1]["content"] == prompt
    assert len({record["trace_id"] for record in records}) == 1
    deltas = [record for record in records if record["event"] == "model.output.delta"]
    assert [record["details"]["content"] for record in deltas] == ["rea", "dy"]
    assert [record["details"]["sequence"] for record in deltas] == [1, 2]
    assert all(record["details"]["output_kind"] == "text" for record in deltas)
    assert len({record["details"]["turn_id"] for record in deltas}) == 1
    assert deltas[0]["details"]["first_output_seconds"] >= 0
    assert deltas[1]["details"]["first_output_seconds"] is None
    model_start, = [
        record for record in records
        if record["kind"] == "model" and record["event"] == "span.started"
    ]
    assert {record["span_id"] for record in deltas} == {model_start["span_id"]}
    assert deltas[-1]["sequence"] < records[-2]["sequence"]
    messages = [record["details"] for record in records if record["event"] == "conversation.message"]
    expected = [{"turn": 1, "role": "assistant", "content": "ready"}]
    if not omit_prompt:
        expected.insert(0, {"turn": 1, "role": "user", "content": prompt})
        assert records[1]["event"] == "conversation.message"
    else:
        assert prompt not in path.read_text()
    assert messages == expected
    assert records[-2]["details"] == expected[-1]
    assert records[-1]["event"] == "trace.ended"

    main(["trace", "view", str(path), "-v"])
    assert capsys.readouterr().out == live.out
    main(["debug", str(path), "--list"])
    listing = capsys.readouterr().out
    assert 'Turn 1 | assistant: "ready"' in listing
    assert (prompt in listing) != omit_prompt
    assert "Model output chunks: 2" in listing
    assert "INCOMPLETE:" not in listing


@pytest.mark.parametrize("local_requests", [[
    ({"role": "assistant", "content": None}, None),
    ({"tool_calls": [{
        "index": 0,
        "id": "call_lookup",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{"},
    }]}, None),
    ({"tool_calls": [{"index": 0, "function": {"arguments": '"topic": "P'}}]}, None),
    ({"tool_calls": [{"index": 0, "function": {"arguments": 'incer"}'}}]}, None),
    ({}, "tool_calls"),
]], indirect=True, ids=["fragmented-lookup"])
def test_local_breakpoint_saves_streamed_tool_approval(tmp_path, local_requests, capsys):
    asyncio.run(run_breakpoint("pause", tmp_path, local_url="http://127.0.0.1:8090/v1"))

    request, = local_requests
    body = json.loads(request.content)
    assert body["stream"] is True
    assert body["tool_choice"] == {"type": "function", "function": {"name": "lookup"}}
    checkpoint = read_breakpoint(tmp_path / "checkpoint.sqlite3")
    assert checkpoint.name == "lookup"
    assert checkpoint.call_id == "call_lookup"
    assert json.loads(checkpoint.arguments) == {"topic": "Pincer"}
    output = capsys.readouterr().out
    assert "Tool breakpoint: Paused before dispatch" in output
    assert "Invoked local tool" not in output
