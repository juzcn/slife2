"""The rebuild trace: one JSONL event per rebuild, for research.

**Research data, kept apart from the record.**  The trace lives under the home's
`runtime/` (a checkout's `.gitignore` already keeps that out of the tree), never
in `turns.db`: deleting a conversation's store must not delete the observations
made about it, and the trace's schema is free to change without touching a
schema the delivered system owns.

**One record per rebuild call, written only when `context.yaml` sets
`trace.enabled: true`** — off in the shipped file, so an installed home writes
nothing until somebody asks.  A line carries what the rebuild had and what it
did — the conversation and its prompt window, the decision's `keep`/`recall`,
the ranked candidates with their similarity and rerank scores, each turn's
estimated cost, the budget arithmetic, the recall's kept/over-budget ids, the
screen's outcome, the final selection, and the rendered estimate.  That is
enough to answer what happened in a live turn and enough to replay the
mechanical policy offline (`slife2.lab.replay`) without asking a model or the
embedder again.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from slife2.libs.store.db import safe_agent_name

#: The event shape this build writes.  A reader refuses a line it does not know.
TRACE_VERSION = 1


def event_key(event: Mapping[str, Any]) -> str:
    """The stable name a label refers to one recorded event by.

    New events carry their own `id`; an event written before ids existed is
    named by its database and timestamp, the two fields it always carried.
    """
    found = event.get("id")
    if isinstance(found, str) and found:
        return found
    return f"{event.get('database') or ''}@{event.get('at') or ''}"


def trace_file(root: Path, agent: str, subagent: str = "") -> Path:
    """One conversation's trace file under *root*."""
    name = safe_agent_name(agent)
    if subagent:
        name = f"{name}__{safe_agent_name(subagent)}"
    return root / f"{name}.jsonl"


def write_event(
    root: Path, agent: str, subagent: str, event: Mapping[str, Any]
) -> Path:
    """Append one event to the conversation's trace file."""
    path = trace_file(root, agent, subagent)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return path


def trace_files(path: Path) -> list[Path]:
    """The trace file(s) *path* names: itself, or every `*.jsonl` under a directory.

    A path that does not exist names no file: a home that never enabled tracing
    has no trace directory, and replay reads that as no recorded events rather
    than failing to open the directory as a file.
    """
    if path.is_dir():
        return sorted(path.glob("*.jsonl"))
    if path.is_file():
        return [path]
    return []


def read_events(path: Path) -> list[dict[str, Any]]:
    """Every event in *path*'s trace file(s), in file order.

    A line that is not a JSON object, or carries another version, is refused
    rather than skipped: a silently dropped observation would skew a metric
    without saying so.
    """
    events: list[dict[str, Any]] = []
    for file in trace_files(path):
        with file.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"{file}:{number}: not JSON: {exc}") from exc
                if not isinstance(event, dict):
                    raise ValueError(f"{file}:{number}: not a JSON object")
                if event.get("v") != TRACE_VERSION:
                    raise ValueError(
                        f"{file}:{number}: trace version {event.get('v')!r}, "
                        f"this build reads {TRACE_VERSION}"
                    )
                events.append(event)
    return events
