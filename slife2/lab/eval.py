"""The eval lane: scripted cases through the real turn pipeline, per policy.

**What it measures.**  A case file (`slife2.lab.cases`) names tasks, optional
conversation histories, success checks and relevant turns.  This module runs the
whole suite under each named `messages.live_context` policy from the home's
`context.yaml`, through the real agent server, the real context plugin and the
real tool hub — so the decision model's keep/recall, the recall funnel, the
screen, the live selector's compaction and the tools are the ones production
runs.  Each condition runs that definition's whole dual-granularity contract —
its rebuild arithmetic and its `compact_at` compaction threshold — and the
report's provenance records the kind and settings and every surface's selected
policy.  Only the two external edges may be
substituted: an injectable embedding model, decision/screen seams and the
agent's model backend are for tests; the CLI opens the configured model and
embeddings server exactly as a live turn does.

**Three metrics, one row per run.**

* *success* — the case's `expect` check over the final answer; a run that
  raised is an error row and counts as not successful, with its error named;
* *context recall* — the fraction of the case's `relevant` turns that are in
  the context the last turn ended on (absent when a case declares no relevant
  turns);
* *cost* — the turn loop's measured token usage, model iterations, measured
  context size, rebuild count and wall time.

**Recording is part of the run.**  Every agent model call goes through
`RecordingBackend`, which writes one JSONL record per call (request messages,
tool names, the reply's text, tool calls, usage and elapsed time) under the
run directory.  The context plugin's rebuild trace is enabled for the run too
under a run-specific path, so the same run can be fed to `slife2.lab.replay`
later; for single-turn cases with `relevant` turns, a labels file is written
beside the trace for that replay.

**Paired, like replay.**  Policies are compared over the same `(case, repeat)`
runs: success by exact McNemar, context recall and token cost by a paired
bootstrap interval and a sign-flip permutation test (`slife2.lab.analysis`).

Run it as `python -m slife2.lab.eval --home <data> --cases <cases.yaml>
[--policy NAME ...] [--repeat N] [--out FILE]`.  Live runs need the machine's
servers; `main` brings them up with the launcher unless `--no-start` is given.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import sys
import time
import uuid
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, cast

from fastmcp import Client

from slife2 import __version__
from slife2.helpers import timeouts as _T
from slife2.helpers.clock import now
from slife2.libs.host import config as host_config
from slife2.libs.host import paths
from slife2.libs.host.config import API_SERVER_NAMES, Config
from slife2.libs.host.context_config import (
    CONTEXT_CONFIG_NAME,
    ContextConfigError,
    TraceSettings,
    load_context_config,
)
from slife2.libs.live_context.contract import MessagesPolicy
from slife2.libs.live_context.registry import kind_runtime
from slife2.libs.model.base import LLMBackend, Stream
from slife2.libs.store.db import TurnStore, database_path
from slife2.libs.store.index import MAX_PAGE
from slife2.libs.turn.messages import Message, StreamChatResult, ToolSpec
from slife2.plugins.agent.server import build_server as build_agent
from slife2.plugins.context.server import build_server as build_context
from slife2.plugins.toolhub.server import build_server as build_hub

from . import analysis
from .cases import Case, CaseError, evaluate_expectation, load_cases
from .trace import event_key, read_events, trace_file

REPORT_VERSION = 1

_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "cache_read", "cache_creation")


class RecordingBackend:
    """An :class:`~slife2.libs.model.base.LLMBackend` that records every call.

    Wraps the backend the real turn pipeline uses and appends one JSONL record
    per `stream` call: the request messages, the tool names, the complete
    reply's text, tool calls and usage, and the elapsed milliseconds.  A call
    that fails records its error instead of losing the attempt.  `path=None`
    keeps the records in `calls` only, which is what a unit test wants.
    """

    def __init__(self, inner: LLMBackend, *, path: Path | None = None) -> None:
        self.inner = inner
        self.path = path
        self.calls: list[dict[str, Any]] = []
        self.name = str(getattr(inner, "name", "recording"))

    def _write(self, record: Mapping[str, Any]) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
            )

    def stream(self, messages: list[Message], tools: list[ToolSpec]) -> Stream:
        sequence = len(self.calls) + 1
        started = time.monotonic()
        record: dict[str, Any] = {
            "seq": sequence,
            "at": now(),
            "model": self.name,
            "messages": [message.to_wire() for message in messages],
            "tools": [tool.name for tool in tools],
        }
        self.calls.append(record)
        try:
            raw = self.inner.stream(messages, tools)
        except Exception as exc:  # noqa: BLE001 — a recorded failed call
            record["error"] = str(exc)
            record["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
            self._write(record)
            raise

        async def result() -> StreamChatResult:
            try:
                outcome = await raw.result
            except Exception as exc:  # noqa: BLE001 — a recorded failed call
                record["error"] = str(exc)
                record["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
                self._write(record)
                raise
            record["reply"] = {
                "text": outcome.text,
                "thinking_chars": len(outcome.thinking or ""),
                "tool_calls": [call.to_wire() for call in outcome.tool_calls],
                "usage": outcome.usage.to_wire(),
                "stop_reason": outcome.stop_reason,
            }
            record["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
            self._write(record)
            return outcome

        async def chunks() -> AsyncIterator[Any]:
            async for chunk in raw.chunks:
                yield chunk

        return Stream(chunks=chunks(), result=result())


def _zero_usage() -> dict[str, int]:
    return dict.fromkeys(_USAGE_KEYS, 0) | {"total_tokens": 0}


def _sum_usage(usages: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    totals = _zero_usage()
    for usage in usages:
        for key in _USAGE_KEYS:
            totals[key] += int(usage.get(key) or 0)
    totals["total_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
    return totals


def _read_turns(store: TurnStore) -> list[Any]:
    records: list[Any] = []
    offset = 0
    while True:
        page, total = store.turns(limit=MAX_PAGE, offset=offset)
        records.extend(page)
        offset += len(page)
        if not page or offset >= total:
            break
    return records


async def _run_case(
    agent_client: Client,
    ctx_client: Client,
    case: Case,
    *,
    agent: str,
    trace_dir: Path,
    policy: MessagesPolicy,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one case in a fresh conversation named *agent*.

    Returns the result row and the trace events the case wrote, so the caller
    can write relevance labels for replay.
    """
    started = time.monotonic()
    history_ids: list[int] = []
    for exchange in case.history:
        stored = await ctx_client.call_tool(
            "remember",
            {"agent": agent, "messages": exchange.messages()},
        )
        payload = (
            stored.data if isinstance(getattr(stored, "data", None), Mapping) else {}
        )
        turn_id = int(payload.get("turn_id") or 0)
        if turn_id <= 0:
            raise RuntimeError("remember answered without a turn id")
        history_ids.append(turn_id)
    runtime = kind_runtime(policy)
    if case.history:
        store = TurnStore(database_path(agent))
        wanted = [history_ids[index - 1] for index in case.initial_context()]
        records, _missing = store.fetch_turns(wanted)
        counts = {
            record.turn_id: record.messages for record in records if not record.body_unreadable
        }
        state = runtime.initial_state(wanted, counts)
        store.set_context(runtime.encode_state(state))
    answers: list[str] = []
    usages: list[dict[str, Any]] = []
    iterations = 0
    stop_reason = ""
    model = ""
    for prompt in case.turns:
        result = await agent_client.call_tool(
            "send_message",
            {"agent": agent, "prompt": prompt, "watched": False},
        )
        payload = (
            result.data if isinstance(getattr(result, "data", None), Mapping) else {}
        )
        answers.append(str(payload.get("text") or ""))
        usage = payload.get("usage")
        if isinstance(usage, Mapping):
            usages.append(dict(usage))
        iterations += int(payload.get("iterations") or 0)
        stop_reason = str(payload.get("stop_reason") or "")
        model = str(payload.get("model") or "")
    answer = answers[-1] if answers else ""
    success, failed = evaluate_expectation(case.expect, answer)
    store = TurnStore(database_path(agent))
    stored_context = store.context()
    final_context: list[int] = []
    if stored_context is not None:
        try:
            final_context = runtime.state_turns(runtime.decode_state(stored_context))
        except ValueError:
            final_context = []
    records = _read_turns(store)
    history_set = set(history_ids)
    task_records = [record for record in records if record.turn_id not in history_set]
    max_context = max(
        (int(record.context_tokens) for record in task_records), default=0
    )
    events = read_events(trace_file(trace_dir, agent))
    estimated = max(
        (int((event.get("rendered") or {}).get("tokens") or 0) for event in events),
        default=0,
    )
    relevant_ids = (
        [history_ids[index - 1] for index in case.relevant] if case.relevant else []
    )
    context_recall = (
        len(set(relevant_ids) & set(final_context)) / len(relevant_ids)
        if relevant_ids
        else None
    )
    row = {
        "case": case.id,
        "policy": "",
        "repeat": 0,
        "agent": agent,
        "status": "ok",
        "success": success,
        "failed_checks": failed,
        "answer": answer,
        "turns": len(case.turns),
        "iterations": iterations,
        "model": model,
        "stop_reason": stop_reason,
        "usage": _sum_usage(usages),
        "context_recall": (
            round(context_recall, 4) if context_recall is not None else None
        ),
        "relevant": relevant_ids,
        "final_context": final_context,
        "rebuilds": len(events),
        "estimated_context_tokens": estimated,
        "max_context_tokens": max_context,
        "wall_seconds": round(time.monotonic() - started, 3),
    }
    return row, events


def _aggregate(
    rows: Sequence[Mapping[str, Any]],
    policy: Mapping[str, Any],
    *,
    confidence: float,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    runs = len(rows)
    errors = sum(1 for row in rows if row.get("status") != "ok")
    completed = [row for row in rows if row.get("status") == "ok"]
    successes = sum(1 for row in rows if row.get("success"))
    recalls = [
        float(row["context_recall"])
        for row in completed
        if row.get("context_recall") is not None
    ]
    totals = [
        float((row.get("usage") or {}).get("total_tokens") or 0) for row in completed
    ]
    prompt = [
        float((row.get("usage") or {}).get("prompt_tokens") or 0) for row in completed
    ]
    completion = [
        float((row.get("usage") or {}).get("completion_tokens") or 0)
        for row in completed
    ]
    walls = [float(row.get("wall_seconds") or 0.0) for row in completed]
    intervals: dict[str, list[float]] = {}
    success_ci = analysis.bootstrap_interval(
        [1.0 if row.get("success") else 0.0 for row in rows],
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    if success_ci is not None:
        intervals["success_rate"] = success_ci
    recall_ci = analysis.bootstrap_interval(
        recalls, confidence=confidence, resamples=resamples, seed=seed
    )
    if recall_ci is not None:
        intervals["context_recall"] = recall_ci
    tokens_ci = analysis.bootstrap_interval(
        totals, confidence=confidence, resamples=resamples, seed=seed
    )
    if tokens_ci is not None:
        intervals["total_tokens_mean"] = tokens_ci
    wall_ci = analysis.bootstrap_interval(
        walls, confidence=confidence, resamples=resamples, seed=seed
    )
    if wall_ci is not None:
        intervals["wall_seconds_mean"] = wall_ci
    return {
        "policy": policy["name"],
        "kind": policy["kind"],
        "runs": runs,
        "errors": errors,
        "successes": successes,
        "success_rate": round(successes / runs, 4) if runs else 0.0,
        "recall_runs": len(recalls),
        "context_recall": round(analysis.mean(recalls), 4) if recalls else None,
        "tokens_total": {
            "prompt_tokens": int(sum(prompt)),
            "completion_tokens": int(sum(completion)),
            "total_tokens": int(sum(totals)),
        },
        "tokens_mean": {
            "prompt_tokens": round(analysis.mean(prompt), 1) if prompt else 0.0,
            "completion_tokens": (
                round(analysis.mean(completion), 1) if completion else 0.0
            ),
            "total_tokens": round(analysis.mean(totals), 1) if totals else 0.0,
        },
        "iterations_mean": (
            round(
                analysis.mean([float(row.get("iterations") or 0) for row in completed]),
                2,
            )
            if completed
            else 0.0
        ),
        "rebuilds_mean": (
            round(
                analysis.mean([float(row.get("rebuilds") or 0) for row in completed]), 2
            )
            if completed
            else 0.0
        ),
        "max_context_tokens": max(
            (int(row.get("max_context_tokens") or 0) for row in completed),
            default=0,
        ),
        "estimated_context_tokens_mean": (
            round(
                analysis.mean(
                    [
                        float(row.get("estimated_context_tokens") or 0)
                        for row in completed
                    ]
                ),
                1,
            )
            if completed
            else 0.0
        ),
        "wall_seconds_mean": (round(analysis.mean(walls), 3) if walls else 0.0),
        "intervals": intervals,
    }


def _pair(
    rows_by_policy: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    names = list(rows_by_policy)
    found: list[dict[str, Any]] = []
    for left_index in range(len(names)):
        left_name = names[left_index]
        left = {(row["case"], row["repeat"]): row for row in rows_by_policy[left_name]}
        for right_index in range(left_index + 1, len(names)):
            right_name = names[right_index]
            right = {
                (row["case"], row["repeat"]): row for row in rows_by_policy[right_name]
            }
            keys = [key for key in left if key in right]
            if not keys:
                continue
            a = [left[key] for key in keys]
            b = [right[key] for key in keys]
            entry: dict[str, Any] = {
                "a": left_name,
                "b": right_name,
                "runs": len(keys),
                "success": analysis.paired_binary(
                    [bool(row.get("success")) for row in a],
                    [bool(row.get("success")) for row in b],
                ),
            }
            both_ok = [
                (first, second)
                for first, second in zip(a, b, strict=True)
                if first.get("status") == "ok" and second.get("status") == "ok"
            ]
            if both_ok:
                entry["total_tokens"] = analysis.paired_continuous(
                    [
                        float((first.get("usage") or {}).get("total_tokens") or 0)
                        for first, _ in both_ok
                    ],
                    [
                        float((second.get("usage") or {}).get("total_tokens") or 0)
                        for _, second in both_ok
                    ],
                )
            recalled = [
                (first, second)
                for first, second in zip(a, b, strict=True)
                if first.get("context_recall") is not None
                and second.get("context_recall") is not None
            ]
            if recalled:
                entry["context_recall"] = analysis.paired_continuous(
                    [float(first["context_recall"]) for first, _ in recalled],
                    [float(second["context_recall"]) for _, second in recalled],
                )
            found.append(entry)
    return found


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    return value


def _write_summary_csv(aggregates: Sequence[Mapping[str, Any]], path: Path) -> None:
    columns = (
        "policy",
        "kind",
        "runs",
        "errors",
        "successes",
        "success_rate",
        "success_rate_ci_low",
        "success_rate_ci_high",
        "recall_runs",
        "context_recall",
        "context_recall_ci_low",
        "context_recall_ci_high",
        "tokens_total_prompt",
        "tokens_total_completion",
        "tokens_total",
        "tokens_mean_prompt",
        "tokens_mean_completion",
        "tokens_mean_total",
        "total_tokens_mean_ci_low",
        "total_tokens_mean_ci_high",
        "iterations_mean",
        "rebuilds_mean",
        "max_context_tokens",
        "estimated_context_tokens_mean",
        "wall_seconds_mean",
        "wall_seconds_mean_ci_low",
        "wall_seconds_mean_ci_high",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in aggregates:
            intervals = row.get("intervals") or {}
            total = row.get("tokens_total") or {}
            mean = row.get("tokens_mean") or {}
            flat = {
                **row,
                "success_rate_ci_low": intervals.get("success_rate", [None, None])[0],
                "success_rate_ci_high": intervals.get("success_rate", [None, None])[1],
                "context_recall_ci_low": intervals.get("context_recall", [None, None])[
                    0
                ],
                "context_recall_ci_high": intervals.get("context_recall", [None, None])[
                    1
                ],
                "tokens_total_prompt": total.get("prompt_tokens"),
                "tokens_total_completion": total.get("completion_tokens"),
                "tokens_total": total.get("total_tokens"),
                "tokens_mean_prompt": mean.get("prompt_tokens"),
                "tokens_mean_completion": mean.get("completion_tokens"),
                "tokens_mean_total": mean.get("total_tokens"),
                "total_tokens_mean_ci_low": intervals.get(
                    "total_tokens_mean", [None, None]
                )[0],
                "total_tokens_mean_ci_high": intervals.get(
                    "total_tokens_mean", [None, None]
                )[1],
                "wall_seconds_mean_ci_low": intervals.get(
                    "wall_seconds_mean", [None, None]
                )[0],
                "wall_seconds_mean_ci_high": intervals.get(
                    "wall_seconds_mean", [None, None]
                )[1],
            }
            writer.writerow([_cell(flat.get(column)) for column in columns])


def _write_rows_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    columns = (
        "case",
        "policy",
        "repeat",
        "agent",
        "status",
        "success",
        "failed_checks",
        "answer",
        "turns",
        "iterations",
        "model",
        "stop_reason",
        "prompt_tokens",
        "completion_tokens",
        "cache_read",
        "cache_creation",
        "total_tokens",
        "context_recall",
        "relevant",
        "final_context",
        "rebuilds",
        "estimated_context_tokens",
        "max_context_tokens",
        "wall_seconds",
        "error",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            usage = row.get("usage") or {}
            flat = {
                **row,
                **{key: usage.get(key) for key in (*_USAGE_KEYS, "total_tokens")},
            }
            writer.writerow([_cell(flat.get(column)) for column in columns])


async def _open_live_backend(
    config: Config, *, recording: Path
) -> tuple[RecordingBackend, Any]:
    """Open the configured default model as a recording backend."""
    from slife2.clients.model import open_backend

    name, provider, settings = config.resolve()
    url = config.server(provider.api).url
    client, backend = await open_backend(
        url,
        settings.model,
        provider=name,
        name=f"{name}/{settings.model}",
        server_name=API_SERVER_NAMES[provider.api],
    )
    return RecordingBackend(backend, path=recording), client


async def _settle_hub(client: Client, *, timeout: float | None = None) -> None:
    """Wait until every source the hub requires is ready.

    The in-process hub asks its sources asynchronously; a test's in-memory
    plugins and the machine's daemons alike need a moment before the model's
    tool list is complete.  Asking `servers` is also what starts the attempts.
    """
    budget = _T.timeouts.work.hub if timeout is None else timeout
    deadline = time.monotonic() + budget
    while time.monotonic() < deadline:
        answer = await client.call_tool("servers", {})
        rows = answer.data.get("servers") if isinstance(answer.data, dict) else []
        waiting = [
            row
            for row in rows or []
            if row.get("required") and row.get("state") != "ready"
        ]
        if not waiting:
            return
        await asyncio.sleep(_T.timeouts.pacing.probe_poll)
    raise RuntimeError("a required hub source did not become ready")


async def _run_condition(
    cond_config: Config,
    policy_name: str,
    cases: Sequence[Case],
    *,
    trace_dir: Path,
    recording_path: Path,
    agent_prefix: str,
    run_tag: str,
    repeat: int,
    embedder: Any,
    ask: Any,
    screen: Any,
    backend: Any,
    hub_transports: Mapping[str, Any] | None,
    policy_index: int,
    labels: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    close_backend: Any = None
    if backend is None:
        recorded, close_backend = await _open_live_backend(
            cond_config, recording=recording_path
        )
        live_backend: LLMBackend = recorded
    elif isinstance(backend, RecordingBackend):
        live_backend = backend
    else:
        live_backend = RecordingBackend(backend, path=recording_path)
    rows: list[dict[str, Any]] = []
    holder: dict[str, Any] = {}
    transports: dict[str, Any] = dict(hub_transports or {})
    transports["agent"] = lambda _settings: holder["agent"]
    ctx_client = Client(
        build_context(cond_config, embedder=embedder, ask=ask, screen=screen)
    )
    hub_client = Client(
        build_hub(cond_config, transports=transports, embedder=embedder)
    )
    agent_server = build_agent(
        cond_config,
        backend=live_backend,
        context_client=ctx_client,
        hub_client=hub_client,
    )
    holder["agent"] = agent_server
    try:
        async with ctx_client, hub_client:
            await _settle_hub(hub_client)
            async with Client(agent_server) as agent_client:
                for case_index, case in enumerate(cases, start=1):
                    for repeat_index in range(1, repeat + 1):
                        agent = (
                            f"{agent_prefix}-{run_tag}-{policy_index}-"
                            f"{case_index}-{repeat_index}"
                        )
                        try:
                            row, events = await _run_case(
                                agent_client,
                                ctx_client,
                                case,
                                agent=agent,
                                trace_dir=trace_dir,
                                policy=cond_config.messages_policy,
                            )
                        except Exception as exc:  # noqa: BLE001 — one failed run is a row
                            row = {
                                "case": case.id,
                                "policy": policy_name,
                                "repeat": repeat_index,
                                "agent": agent,
                                "status": "error",
                                "success": False,
                                "failed_checks": [],
                                "answer": "",
                                "turns": len(case.turns),
                                "iterations": 0,
                                "model": "",
                                "stop_reason": "",
                                "usage": _zero_usage(),
                                "context_recall": None,
                                "relevant": [],
                                "final_context": [],
                                "rebuilds": 0,
                                "estimated_context_tokens": 0,
                                "max_context_tokens": 0,
                                "wall_seconds": 0.0,
                                "error": str(exc),
                            }
                            events = []
                        row["policy"] = policy_name
                        row["repeat"] = repeat_index
                        rows.append(row)
                        if (
                            events
                            and case.relevant
                            and len(case.turns) == 1
                            and row.get("status") == "ok"
                        ):
                            relevant = list(row.get("relevant") or [])
                            for event in events:
                                labels.append(
                                    {
                                        "event": event_key(event),
                                        "relevant": relevant,
                                    }
                                )
    finally:
        if close_backend is not None:
            from slife2.libs.plugin.protocol import close_server

            await close_server(close_backend)
    return rows


async def run(
    home_dir: Path,
    cases: Sequence[Case] | Path,
    *,
    policies: Sequence[str] | None = None,
    repeat: int = 1,
    agent_prefix: str = "eval",
    config: Config | None = None,
    embedder: Any = None,
    ask: Any = None,
    screen: Any = None,
    backend: Any = None,
    hub_transports: Mapping[str, Any] | None = None,
    out: Path | None = None,
    csv_out: Path | None = None,
    rows_out: Path | None = None,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Run *cases* through the real turn pipeline under each named policy.

    Writes the JSON matrix report to *out* (default `runtime/eval-matrix.json`),
    and optional summary/row CSV files.  The run directory
    `runtime/eval-runs/<tag>/` keeps the backend recordings and the labels
    file; the context trace is written under `runtime/eval-trace/<tag>/`.
    """
    home_dir = Path(home_dir)
    cases_path: Path | None = None
    if isinstance(cases, (str, Path)):
        cases_path = Path(cases)
        suite = load_cases(cases_path)
    else:
        suite = tuple(cases)
    if not suite:
        raise ValueError("the case suite is empty")
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError(f"repeat {repeat!r} is not a positive integer")
    if not 0 < confidence < 1:
        raise ValueError(
            f"confidence {confidence!r} is not a fraction (0 < confidence < 1)"
        )
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError(f"resamples {resamples!r} is not a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed {seed!r} is not an integer")
    prefix = "".join(
        character if character.isalnum() or character in "-_." else "-"
        for character in agent_prefix
    ).strip("-.")
    if not prefix:
        raise ValueError(f"agent prefix {agent_prefix!r} is empty")
    if config is None:
        config = host_config.load(home_dir / "slife2.yaml")
    loaded = config.context_config
    if loaded.path is None:
        loaded = load_context_config(home_dir / CONTEXT_CONFIG_NAME)
    names = list(policies) if policies else list(loaded.eval.policies)
    resolved = {name: loaded.messages_named(name) for name in names}
    run_tag = uuid.uuid4().hex[:8]
    trace_dir = home_dir / "runtime" / "eval-trace" / run_tag
    run_dir = home_dir / "runtime" / "eval-runs" / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    labels: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    recordings: dict[str, str] = {}
    with paths.in_home(home_dir):
        for policy_index, name in enumerate(names, start=1):
            recording_path = run_dir / f"recording-{policy_index}.jsonl"
            recordings[name] = str(recording_path)
            cond_config = replace(
                config,
                context_config=replace(
                    loaded.selecting("messages.live_context", name),
                    trace=TraceSettings(enabled=True, path=str(trace_dir)),
                ),
            )
            rows.extend(
                await _run_condition(
                    cond_config,
                    name,
                    suite,
                    trace_dir=trace_dir,
                    recording_path=recording_path,
                    agent_prefix=prefix,
                    run_tag=run_tag,
                    repeat=repeat,
                    embedder=embedder,
                    ask=ask,
                    screen=screen,
                    backend=backend,
                    hub_transports=hub_transports,
                    policy_index=policy_index,
                    labels=labels,
                )
            )
    labels_path: Path | None = None
    if labels:
        labels_path = run_dir / "labels.jsonl"
        labels_path.write_text(
            "".join(
                json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n"
                for item in labels
            ),
            encoding="utf-8",
        )
    by_policy: dict[str, list[dict[str, Any]]] = {
        name: [row for row in rows if row["policy"] == name] for name in names
    }
    policy_meta = {
        name: {
            "name": name,
            "kind": policy.kind,
            "settings": asdict(cast(Any, policy.settings)),
        }
        for name, policy in resolved.items()
    }
    aggregates = [
        _aggregate(
            by_policy[name],
            policy_meta[name],
            confidence=confidence,
            resamples=resamples,
            seed=seed,
        )
        for name in names
    ]
    report: dict[str, Any] = {
        "version": REPORT_VERSION,
        "kind": "eval",
        "generated_at": now(),
        "home": str(home_dir),
        "provenance": {
            "slife2_version": __version__,
            "report_version": REPORT_VERSION,
            "cases_file": str(cases_path) if cases_path is not None else "",
            "cases_digest": _digest(cases_path) if cases_path is not None else "",
            "policies": {
                name: {
                    "kind": policy.kind,
                    "settings": asdict(cast(Any, policy.settings)),
                }
                for name, policy in resolved.items()
            },
            "surfaces": {
                path: {
                    "policy": policy.name,
                    "kind": policy.kind,
                    "settings": asdict(cast(Any, policy.settings)),
                }
                for path, policy in loaded.selected_policies().items()
            },
            "trace_dir": str(trace_dir),
            "run_dir": str(run_dir),
            "recordings": recordings,
            "labels": str(labels_path) if labels_path is not None else "",
        },
        "statistics": {
            "confidence": confidence,
            "resamples": resamples,
            "seed": seed,
            "repeat": repeat,
        },
        "aggregates": aggregates,
        "comparisons": _pair(by_policy),
        "rows": rows,
    }
    report_path = (
        Path(out) if out is not None else home_dir / "runtime" / "eval-matrix.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report["report_path"] = str(report_path)
    exports: dict[str, str] = {}
    if csv_out is not None:
        _write_summary_csv(aggregates, Path(csv_out))
        exports["csv"] = str(csv_out)
    if rows_out is not None:
        _write_rows_csv(rows, Path(rows_out))
        exports["rows"] = str(rows_out)
    if exports:
        report["exports"] = exports
    return report


def _print_report(report: Mapping[str, Any]) -> None:
    print(
        f"cases={len({row['case'] for row in report.get('rows') or []})} "
        f"runs={len(report.get('rows') or [])}"
    )
    for row in report.get("aggregates") or []:
        recall = row.get("context_recall")
        print(
            f"policy={row.get('policy')} runs={row.get('runs')} "
            f"errors={row.get('errors')} success={row.get('successes')}/"
            f"{row.get('runs')} ({row.get('success_rate')}) "
            f"recall={recall} "
            f"tokens_mean={row.get('tokens_mean', {}).get('total_tokens')} "
            f"wall_mean={row.get('wall_seconds_mean')}"
        )
    print(f"report: {report.get('report_path')}")


def _ensure_stack(config: Config, config_path: Path) -> list[str]:
    """Bring up what is missing quietly; answer the failed servers' names."""
    from slife2.libs.host.launcher import ensure_all

    failed: list[str] = []
    for outcome in ensure_all(config, config_path=config_path):
        if not outcome.ok:
            failed.append(f"{outcome.spec.name}: {outcome.status.value}")
    return failed


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m slife2.lab.eval",
        description="Run evaluation cases through the real turn pipeline per policy.",
    )
    parser.add_argument("--home", default=None, help="the home to evaluate in")
    parser.add_argument("--cases", required=True, help="the YAML case file")
    parser.add_argument(
        "--policy",
        action="append",
        dest="policies",
        default=None,
        help="a live_context policy name; repeat to compare "
        "(default: context.yaml's eval.policies)",
    )
    parser.add_argument(
        "--repeat", type=int, default=1, help="runs per case per policy (default: 1)"
    )
    parser.add_argument(
        "--agent-prefix", default="eval", help="prefix for the evaluation agents"
    )
    parser.add_argument("--out", default=None, help="where the JSON report goes")
    parser.add_argument("--csv", default=None, help="write the summary CSV here")
    parser.add_argument("--rows", default=None, help="write the per-run CSV here")
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no-start",
        action="store_true",
        help="do not bring up the machine's servers before running",
    )
    args = parser.parse_args(argv)
    home_dir = Path(args.home) if args.home else paths.home()
    try:
        config = host_config.load(home_dir / "slife2.yaml")
        suite = load_cases(Path(args.cases))
        if not args.no_start:
            failed = _ensure_stack(config, home_dir / "slife2.yaml")
            if failed:
                print("error: could not start: " + "; ".join(failed), file=sys.stderr)
                return 2
        report = asyncio.run(
            run(
                home_dir,
                suite,
                policies=args.policies,
                repeat=args.repeat,
                agent_prefix=args.agent_prefix,
                config=config,
                out=Path(args.out) if args.out else None,
                csv_out=Path(args.csv) if args.csv else None,
                rows_out=Path(args.rows) if args.rows else None,
                confidence=args.confidence,
                resamples=args.resamples,
                seed=args.seed,
            )
        )
    except (
        CaseError,
        ContextConfigError,
        host_config.ConfigError,
        RuntimeError,
        ValueError,
        OSError,
    ) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_report(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
