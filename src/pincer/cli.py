"""Inspect saved traces or explicitly continue a saved run."""
import argparse
import json
import sys
from pathlib import Path

from .trace import iter_events


def render(path: str | Path) -> str:
    lines = []
    starts = set()
    ends = set()
    write_errors = 0
    for event in iter_events(path):
        key = (event["trace_id"], event["span_id"])
        if event["event"].startswith(("trace.", "span.")):
            if event["event"].endswith("started"):
                starts.add(key)
            else:
                ends.add(key)
        write_errors = max(write_errors, event.get("write_errors", 0))
        details = event["details"]
        label = details.get("name", details.get("model", details.get("role", event["kind"])))
        # JSON escaping prevents payloads/names injecting terminal controls.
        lines.append(
            f'{event["sequence"]:04d} {event["event"]:13} '
            f'{json.dumps(label, ensure_ascii=True)} '
            f'{json.dumps(event["status"], ensure_ascii=True)[1:-1]} '
            f'trace={json.dumps(event["trace_id"])} '
            f'span={json.dumps(event["span_id"])}'
        )
        if event["error"]:
            lines.append("     error: " + json.dumps(event["error"], ensure_ascii=True))
        if "usage" in event["details"]:
            lines.append("     usage: " + json.dumps(event["details"]["usage"]))
    if write_errors:
        lines.append(f"Recording errors reported by adapter: {write_errors}")
    incomplete = len(starts ^ ends)
    if incomplete:
        lines.append(f"INCOMPLETE: {incomplete} trace/span lifecycle(s) have an observation gap.")
    return "\n".join(lines) if lines else "Empty trace: no events recorded."


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "trace":
        from .trace_cli import main as trace_main
        return trace_main(argv[1:])
    if argv and argv[0] == "debug":
        from .debugger import main as debug_main
        return debug_main(argv[1:])
    if argv and argv[0] == "recover":
        from .recovery_cli import main as recover_main
        return recover_main(argv[1:])
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="See pincer trace --help, pincer debug --help and pincer recover --help."
    )
    parser.add_argument("trace", type=Path)
    args = parser.parse_args(argv)
    try:
        print(render(args.trace))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"pincer: {exc}\n")


if __name__ == "__main__":
    main()
