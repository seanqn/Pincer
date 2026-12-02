# Pincer

A Python foundation for recording and inspecting OpenAI Agents SDK traces locally.
Pincer includes a tracing adapter, JSON Lines storage, a terminal viewer, and a
read-only step debugger. The offline demo can approve a saved tool call or recover
from its committed result in a new process.

## Set up in VS Code

Python 3.10+ and Python Debugger extensions required; this foundation was tested on 3.12.

```bash
python -m venv .venv
```

Activate the environment:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.venv\Scripts\Activate.ps1`

Then install the project and test dependencies:

```bash
python -m pip install -e ".[dev]"
python -m pytest
```

Use **Python: Select Interpreter** to select `.venv` if VS Code does not select it
automatically. The included debugger configuration runs the offline example.
`openai-agents` is pinned to the version tested against the public processor API;
transitive dependencies are not locked yet.

## Try it without billing or a key

```bash
python examples/offline_trace.py
pincer traces/offline-<printed-id>.jsonl
```

Use the actual path printed by the example. Each run creates a new file. The demo
emits synthetic model/tool spans through the **real SDK tracing callbacks**,
including a marked tool failure. It does not call a model or run a
real agent. The viewer reads the file only and never contacts a provider.

## Inspect steps in the debugger

Use the same printed file path from the offline example:

```bash
pincer debug traces/offline-<printed-id>.jsonl
```

The debugger loads a saved JSONL file once. Each model request or tool invocation
is one step, pairing its start/end events by trace and span IDs. Steps are numbered
in first-observation order and shown under their parent agent. Concurrent spans
can overlap; the list is not a claim that execution was sequential.

```text
Commands: list | select <step> | details | next | previous | help | quit

pincer(debug)> select 2
Selected: Step 02 - "lookup"
...
Checkpoint assessment:
  Completed boundary: yes (start and end recorded)
  Checkpoint candidate: yes (boundary only)
  Resumable state saved: no
```

`list` shows all steps; `select 3` inspects the offline demo's deliberate failure.
`next` and `previous` navigate saved records only. `details` shows the selected
step's IDs, timing, input/output when recorded, error, and latest usage snapshot.
Start/end usage is not added together. Missing usage is unknown, not zero.
Use `help` to list commands and `quit`, Ctrl-D (EOF), or Ctrl-C to leave.

For a noninteractive overview:

```bash
pincer debug traces/offline-<printed-id>.jsonl --list
```

The original `pincer TRACE` event viewer is still available. Both commands share
the same saved-event reader. `python -m pincer.cli debug TRACE` is also supported.

A **checkpoint candidate** is only a model/tool span with both endpoints and an
end status of `ended_without_reported_error`. It does not prove success, save
resumable state, or establish that repeating an operation is safe. Failed and
incomplete steps are not marked as candidates. Missing trace/agent endpoints are
also flagged, even when individual steps have both endpoints. Malformed records
and ambiguous duplicate span events produce a line-numbered error.

The demo always has two candidate boundaries followed by one error-marked tool
step. Its enclosing agent and trace still end: displaying an error does not mean
the debugger stopped execution. Default traces omit inputs, outputs, and error
text; the debugger cannot recover that content. It neither executes steps nor
contacts a model, writes checkpoints, retries work, or enforces spending limits.

## Follow a live trace

To try follow mode offline, start the synthetic demo with a delay:

```bash
python examples/offline_trace.py --live 3
```

The demo creates the file, prints the exact debugger command, and waits for
Enter. Run that command in a second terminal, then press Enter in the first
terminal. The simulated model response and each tool span stay open for three
seconds. Use `--live` by itself for two seconds per span.

Once the recording file exists, attach from a separate terminal:

```bash
pincer debug TRACE --follow
```

The debugger loads the history, then shows model and tool updates as events
arrive. Open spans keep their step numbers when they end. Use the same navigation
commands while the trace grows, and use `quit` or Ctrl-C to detach.

Follow watches one file for appends and keeps waiting after a trace ends.
`--checkpoint PATH` also shows changes to committed checkpoints and continuation
attempts. Open the trace listed for an attempt to see its spans.

## Pause and resume a tool call offline

```bash
python examples/tool_breakpoint.py pause traces/breakpoint-demo
pincer debug traces/breakpoint-demo/paused.jsonl --checkpoint traces/breakpoint-demo/checkpoint.sqlite3 --list
python examples/tool_breakpoint.py resume traces/breakpoint-demo
```

The fake model requests `lookup`, and the SDK pauses before invoking the local
function. The debugger shows the tool name, call ID, arguments, and dispatch
status. The SDK can emit a tool span during its approval check.

The approval checkpoint commits the model response and pending call together.
`resume` records the approval and claims dispatch before invoking the tool.
Use a new directory for each demo run.

## Recover from a saved tool result

Run these commands from the repository root. The `interrupt` command exits with
an error after committing the tool result. The debugger then shows checkpoint 2
with **Continue from saved result**.

```bash
python examples/tool_breakpoint.py pause traces/recovery-demo
python examples/tool_breakpoint.py interrupt traces/recovery-demo
pincer debug traces/recovery-demo/paused.jsonl --checkpoint traces/recovery-demo/checkpoint.sqlite3 --list
python -m pincer.cli recover traces/recovery-demo/checkpoint.sqlite3 --agent examples.tool_breakpoint:recovery_profile --checkpoint 2
```

`pincer recover DB --agent MODULE:FACTORY` selects the current checkpoint by
default. Add `--approve` to authorize a pending dispatch. A committed tool
result resumes model execution with the saved output. A claimed dispatch
without a committed result is shown as **Outcome unconfirmed** and blocks
continuation. While the next call is still awaiting approval, selecting the
preceding saved result reruns the model turn and supersedes that pending call.
Each continuation records an attempt and starts a new trace.

The factory returns a `RecoveryProfile` with the agent, run configuration, and
the configuration ID passed to `save_breakpoint`. Use a versioned ID and rebuild
the same agent and tool configuration. The prototype covers one pending local
function call at a time, with approval required for each configured tool and
run context stored as a JSON-serializable mapping when supplied.
Checkpoint databases can contain full model inputs and tool arguments. Use
trusted checkpoints and factories, and keep the database and its `.lock` file
in place while a worker is running.

Python integrations can call `save_breakpoint`, `resume_breakpoint`, and
`recover_checkpoint` from `pincer.runner`. Pass the active
`OpenAIAgentsTraceAdapter` as `trace_adapter` and save the initial breakpoint
inside the trace scope to link checkpoints to debugger steps.

## Attach to your agent

```python
from agents import set_trace_processors
from pincer import OpenAIAgentsTraceAdapter

processor = OpenAIAgentsTraceAdapter("traces/my-run.jsonl")
set_trace_processors([processor])
try:
    # Run your existing Agent with Runner.run(...) / Runner.run_sync(...).
    # Ensure async runs have finished before shutting down the processor.
    ...
finally:
    processor.shutdown()

assert processor.write_errors == 0
```

Registration is explicit and process-wide. `set_trace_processors` replaces other
processors, including the SDK's default OpenAI trace exporter. Importing Pincer
alone changes nothing. Use `add_trace_processor` instead only if you deliberately
want to retain existing exporters, including any remote export behavior.
Keep SDK tracing enabled: disabling it also prevents Pincer from receiving events.

The public SDK interfaces are documented at
[Tracing](https://openai.github.io/openai-agents-python/tracing/) and
[TracingProcessor](https://openai.github.io/openai-agents-python/ref/tracing/processor_interface/).

## Run Qwen locally with llama.cpp

Install [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) and download
[Qwen2.5-0.5B-Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF).
Use `qwen2.5-0.5b-instruct-q4_k_m.gguf` or substitute the `q4_0` file. Start a
CPU-only server on loopback. The model's Jinja chat template handles function
calls and the alias stays the same whichever quantization you select.

```bash
llama-server -m qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8090 --alias qwen2.5-0.5b-instruct \
  --jinja -t 2 -c 1024 -np 1 -ngl 0 --seed 42
```

Submit a prompt, view trace events as they arrive, and save the run in one
terminal. The local mode uses `/v1/chat/completions` with a placeholder key.
Pass `--model` if you gave the server a different alias.

```bash
pincer trace local --local-url http://127.0.0.1:8090/v1 \
  --prompt 'Reply with only the word ready.'
```

The command prints the trace path and final reply. The saved trace includes the
user message and assistant reply as `conversation.message` records, linked by
trace ID and turn number. Use `--no-store-prompt` to omit the user message.
The assistant reply is still saved and may repeat text from the prompt.

The default display shows one compact line per event. Add `-v` for full stored
JSONL records on stdout, including conversation text. The trace path and final
reply go to stderr in this mode. Replace `TRACE` below with the printed path.

```bash
pincer trace view TRACE -v
pincer debug TRACE
```

For an existing Python agent, use `pincer.local.local_chat_model` as an async
context manager and pass its model to `Agent(model=...)`. Keep the run and
stream consumption inside that context. For an instrumented run writing to a
file, use `pincer trace view TRACE --follow` to display events or
`pincer debug TRACE --follow` to inspect steps interactively.

To test live workflow approval and durable continuation, start with a fresh
directory and run the breakpoint demo against the same server.

```bash
python examples/tool_breakpoint.py pause traces/local-breakpoint --local-url http://127.0.0.1:8090/v1
pincer debug traces/local-breakpoint/paused.jsonl --checkpoint traces/local-breakpoint/checkpoint.sqlite3 --list
python examples/tool_breakpoint.py resume traces/local-breakpoint --local-url http://127.0.0.1:8090/v1
```

The first request streams a structured `lookup` call. Pincer saves it before
dispatch. `resume` approves the saved call, commits its result, and starts
the next model turn in a new trace. Use the same endpoint, alias, GGUF, and
chat template throughout a run.

For a controlled outage, stop your test server after `pause` has printed the
committed checkpoint, then run `resume`. The local tool result is committed
before the request fails. Restart the server with the same settings and run
`recover` to continue from that result.

```bash
python examples/tool_breakpoint.py recover traces/local-breakpoint --local-url http://127.0.0.1:8090/v1
```

Recovery starts a fresh model turn from the saved tool result. It does not
resume a partially generated token stream. If inference fails before the first
checkpoint is committed, start a new run in a fresh directory.

## Optional hosted API smoke test

The hosted mode accepts `PINCER_OPENAI_API_KEY` first, then `OPENAI_API_KEY`. The former
can be used with a supported cloud secret binding. `.env` files are ignored by Git
but are not automatically loaded.

```bash
python examples/live_agent.py --model YOUR_MODEL_ID
```

Select a model available to your project supporting Responses API function tools
and the output-token limit. The example asks the agent to call a harmless local
lookup tool. It limits execution to three model turns, requests at most 256 output
tokens per call, disables client retries, and sets a 30-second request timeout.
These are usage controls, not a dollar spending cap. Inspect the saved trace to
confirm the model actually called the tool. Model behavior is not guaranteed.
No live API request is part of the default tests.

## Trace contract (schema version 1)

Each line is an event with an ID, file-local sequence, UTC observation timestamp,
trace/span/parent IDs, normalized kind, original SDK type, status, details, and
SDK span timestamps when available. `function` maps to `tool`; `generation` and
`response` map to `model`; other SDK span types retain their names. Usage is
included when exposed by the SDK; absent usage does not mean zero usage.

- `trace.started` / `trace.ended` delimit an observed trace, not business success.
- `span.started` records entry; `span.ended` reports an SDK error if supplied.
- `conversation.message` records a trace-scoped user or assistant message.
  Its `details` include `role`, `content`, and a one-based `turn` shared by
  the prompt and reply. Span and parent IDs are null.
- `ended_without_reported_error` does not prove the operation succeeded.
- A missing start or end appears as **INCOMPLETE**. This observation gap leaves
  the execution state unknown unless the runner reports it separately.
- Tool errors handled by the framework may appear inside otherwise completed runs.
  Pincer relies on SDK error reporting and cannot infer failures hidden in outputs.

By default, SDK span payloads, trace names/metadata, and error text are omitted.
The local trace command records conversation messages separately as described above.
Tool/agent names, model names, IDs, timestamps, and usage remain; keep secrets out
of these labels. `capture_content=True` explicitly records SDK payloads and error
details without automatic redaction. Only enable it with data you can store locally.
SDK settings can also suppress payloads before Pincer receives them.

Files are created exclusively, and each event is written under a thread lock.
There is no multi-process shared-file support, fsync durability guarantee, rotation,
or retention policy. Partial or corrupt lines produce a line-numbered viewer error.
Recording errors are logged without payloads and counted in `write_errors`. Each
saved record carries the cumulative count so far and uses the next consecutive
sequence number. Check the adapter's final count for failures after the last saved
record. Earlier schema-v1 files may omit the count.
Callbacks write synchronously, appropriate for this small foundation rather than
high-throughput production use. A trace is not a recoverable checkpoint.
