"""Offline replay of recorded rebuilds, and the metrics an experiment reads.

**What this answers.**  A trace event (`slife2.lab.trace`) recorded one live
rebuild: the decision, the candidate pool with its similarity and rerank scores,
each turn's estimated cost, the budget arithmetic and the selection it produced.
Replaying that event through a policy — the recorded one, another registered
policy, or the same policy under a different ceiling — answers a counterfactual
without calling a model or an embedder: *with the same decision and the same
candidates, what would this policy have selected, how large would the context
have been, and would it have fit?*

**What it does not re-decide.**  The decision model's `keep`/`recall` and the
recall screen's answer are inputs, not recomputed: the replay isolates the
mechanical policy (cost, budget, fit, render).  A policy that re-screens would
need the model, and that is a live experiment, not this one.  The screen's
recorded outcome is reported beside the replay so a reader can see when the
pre-screen selection the replay measures was narrowed in life.

**The data, in three layers.**

* *Decisions* — how the live conversation chose: keep-all, keep-list, clear,
  recall asked, headroom gone, candidates found, screen run and reduced.
* *Corpus* — every stored turn's estimated size and its composition (user,
  assistant text, thinking, tool arguments, tool results), measured from the
  turn store the event names.  This is where a representation policy's headroom
  comes from.
* *Policies* — per policy and ceiling: replayed events, would-overflow count
  and rate, estimated-token distribution, turns included, recall candidates
  added and left over budget, headroom-gone count, and how often the replay
  reproduced the recorded pre-screen selection.

Run it as `python -m slife2.lab.replay --home <checkout> [options]`; a JSON
report is written (`eval.out` in `context.yaml`, or `runtime/eval-report.json`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from slife2.helpers.clock import now
from slife2.libs.host import paths
from slife2.libs.host.context_config import (
    CONTEXT_CONFIG_NAME,
    ContextConfigError,
    load_context_config,
)
from slife2.libs.store.db import TurnStore
from slife2.libs.store.index import MAX_PAGE
from slife2.libs.turn import context as decisions
from slife2.libs.turn.policy import ContextPolicy
from slife2.libs.turn.tokens import (
    estimate_message_tokens,
    estimate_text_tokens,
    estimate_turn_tokens,
)

from .trace import read_events, trace_files

REPORT_VERSION = 1


def _percentile(values: Sequence[int | float], fraction: float) -> int:
    """The nearest-rank percentile of *values*; `0` for no values."""
    if not values:
        return 0
    ordered = sorted(values)
    rank = max(1, math.ceil(fraction * len(ordered)))
    return int(ordered[min(rank, len(ordered)) - 1])


def stats(values: Sequence[int | float]) -> dict[str, Any]:
    """Count, mean, p50, p90 and max of *values*, for one report row."""
    if not values:
        return {"n": 0, "mean": 0.0, "p50": 0, "p90": 0, "max": 0}
    numbers = [float(value) for value in values]
    return {
        "n": len(numbers),
        "mean": round(sum(numbers) / len(numbers), 1),
        "p50": _percentile(numbers, 0.50),
        "p90": _percentile(numbers, 0.90),
        "max": max(numbers),
    }


@dataclass(frozen=True)
class Replayed:
    """One event replayed through one policy and ceiling."""

    policy: str
    ceiling: float
    base_cost: int
    budget: int
    headroom: str
    kept: list[int]
    over_budget: list[int]
    target: list[int]
    rendered_tokens: int
    prompt_window: int
    matches_recorded: bool
    recorded_tokens: int

    @property
    def fits_window(self) -> bool:
        return self.rendered_tokens <= self.prompt_window

    @property
    def overflow_tokens(self) -> int:
        return max(0, self.rendered_tokens - self.prompt_window)

    @property
    def utilization(self) -> float:
        return (
            self.rendered_tokens / self.prompt_window if self.prompt_window > 0 else 0.0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy,
            "ceiling": self.ceiling,
            "base_cost": self.base_cost,
            "budget": self.budget,
            "headroom": self.headroom,
            "kept": self.kept,
            "over_budget": self.over_budget,
            "target": self.target,
            "rendered_tokens": self.rendered_tokens,
            "prompt_window": self.prompt_window,
            "fits_window": self.fits_window,
            "overflow_tokens": self.overflow_tokens,
            "utilization": round(self.utilization, 4),
            "matches_recorded": self.matches_recorded,
            "recorded_tokens": self.recorded_tokens,
        }


def replay_event(
    event: Mapping[str, Any],
    store: TurnStore,
    policy: ContextPolicy,
    *,
    ceiling: float | None = None,
) -> Replayed:
    """Put one recorded event through *policy* under *ceiling*.

    `ceiling` overrides the policy definition's own ceiling when given; absent,
    the policy's `settings.ceiling` is what its definition wrote.  The decision
    and the candidate order are the event's; the policy's cost, budget, fit and
    render are recomputed from the stored rows — the same rows the live rebuild
    rendered, so a policy change is the only difference.

    Raises:
        ValueError: If a turn the event names is missing from *store*, or the
            rendered list has an unexpected shape.
    """
    base = [int(turn_id) for turn_id in event.get("base") or []]
    recall = event.get("recall")
    order = [int(turn_id) for turn_id in (recall or {}).get("order") or []]
    question = bool((recall or {}).get("question"))
    wanted = list(dict.fromkeys([*base, *order]))
    records, missing = store.fetch_turns(wanted) if wanted else ([], [])
    if missing:
        raise ValueError(f"turn(s) {missing} are not in the turn store")
    by_id = {int(record.turn_id): record for record in records}
    costs = {turn_id: policy.turn_cost(by_id[turn_id].messages) for turn_id in wanted}
    base_cost = sum(costs.get(turn_id, 0) for turn_id in base)
    prompt_window = int(event.get("prompt_window") or 0)
    ceiling_now = float(ceiling if ceiling is not None else policy.settings.ceiling)

    kept: list[int] = []
    over_budget: list[int] = []
    headroom = ""
    budget = 0
    if recall is not None:
        budget = policy.recall_budget(
            prompt_window=prompt_window, base_cost=base_cost, ceiling=ceiling_now
        )
        if order and budget <= 0:
            headroom = "none"
        elif order:
            kept = policy.fit(order, costs, budget, question=question)
            kept_set = set(kept)
            over_budget = [turn_id for turn_id in order if turn_id not in kept_set]

    target = decisions.union(base, kept)
    rows = [by_id[turn_id].to_wire() for turn_id in target if turn_id in by_id]
    if len(rows) != len(target):
        raise ValueError(
            f"turn(s) {set(target) - set(by_id)} are not in the turn store"
        )
    rendered = policy.render(rows, head=None)
    tokens = (
        estimate_turn_tokens(rendered)
        + int(event.get("head_tokens") or 0)
        + int(event.get("carried_tokens") or 0)
    )
    recorded = event.get("pre_screen")
    return Replayed(
        policy=policy.name,
        ceiling=ceiling_now,
        base_cost=base_cost,
        budget=budget,
        headroom=headroom,
        kept=kept,
        over_budget=over_budget,
        target=target,
        rendered_tokens=tokens,
        prompt_window=prompt_window,
        matches_recorded=(
            isinstance(recorded, list)
            and [int(turn_id) for turn_id in recorded] == target
        ),
        recorded_tokens=int((event.get("rendered") or {}).get("tokens") or 0),
    )


def aggregate(outcomes: Sequence[Replayed | dict[str, Any]]) -> dict[str, Any]:
    """One policy-and-ceiling row from its per-event outcomes (or failures)."""
    replayed = [item for item in outcomes if isinstance(item, Replayed)]
    failed = [item for item in outcomes if isinstance(item, dict)]
    windows = [item for item in replayed if item.prompt_window > 0]
    overflows = [item for item in replayed if not item.fits_window]
    return {
        "events": len(outcomes),
        "replayed": len(replayed),
        "unreplayable": len(failed),
        "overflow": len(overflows),
        "overflow_rate": round(len(overflows) / len(windows), 4) if windows else 0.0,
        "tokens": stats([item.rendered_tokens for item in replayed]),
        "utilization_mean": (
            round(sum(item.utilization for item in replayed) / len(replayed), 4)
            if replayed
            else 0.0
        ),
        "turns": stats([len(item.target) for item in replayed]),
        "recalled": stats([len(item.kept) for item in replayed]),
        "over_budget_turns": sum(len(item.over_budget) for item in replayed),
        "over_budget_events": sum(1 for item in replayed if item.over_budget),
        "headroom_none": sum(1 for item in replayed if item.headroom == "none"),
        "matches_recorded": sum(1 for item in replayed if item.matches_recorded),
        "matches_recorded_rate": (
            round(
                sum(1 for item in replayed if item.matches_recorded) / len(replayed), 4
            )
            if replayed
            else 0.0
        ),
        "failures": [item.get("error", "") for item in failed],
    }


def decision_summary(events: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How the live conversation chose, over every traced rebuild."""
    counts: Counter[str] = Counter()
    for event in events:
        decision = event.get("decision") or {}
        keep = decision.get("keep")
        if keep is None:
            counts["keep_all"] += 1
        else:
            counts["keep_listed"] += 1
            if not keep:
                counts["cleared"] += 1
        recall_choice = decision.get("recall")
        if recall_choice is not None:
            counts["recall_asked"] += 1
        stage = event.get("recall")
        if stage is not None:
            status = str(stage.get("status") or "")
            counts[f"recall_status_{status or 'unknown'}"] += 1
            if stage.get("kept"):
                counts["recall_found"] += 1
            screen = stage.get("screen")
            if screen:
                counts["screen_ran"] += 1
                offered = {int(t) for t in screen.get("offered") or []}
                chosen = screen.get("kept")
                if chosen is not None and {int(t) for t in chosen} != offered:
                    counts["screen_reduced"] += 1
        if event.get("changed"):
            counts["changed"] += 1
    return {"events": len(events), **dict(sorted(counts.items()))}


def _composition(messages: Sequence[Mapping[str, Any]]) -> Counter[str]:
    """Estimated tokens by part of the turn: what a compact rendering could drop."""
    parts: Counter[str] = Counter()
    for message in messages:
        role = str(message.get("role") or "")
        if role == "assistant":
            full = estimate_message_tokens(message)
            thinking = estimate_text_tokens(str(message.get("thinking") or ""))
            content = estimate_message_tokens({"content": message.get("content")})
            parts["assistant"] += content
            parts["thinking"] += thinking
            parts["tool_args"] += max(0, full - thinking - content)
        elif role == "user":
            parts["user"] += estimate_message_tokens(
                {"content": message.get("content")}
            )
        elif role == "tool":
            parts["tool_results"] += estimate_message_tokens(
                {"content": message.get("content")}
            )
        elif role == "system":
            parts["system"] += estimate_message_tokens(
                {"content": message.get("content")}
            )
        else:
            parts["other"] += estimate_message_tokens(message)
    return parts


def corpus_summary(
    store: TurnStore,
    policy: ContextPolicy,
    *,
    prompt_window: int = 0,
) -> dict[str, Any]:
    """Every stored turn's estimated size and composition.

    The corpus is the turn log itself — the only thing the system has measured
    about real work — and its largest turns are the ones the deadlock is made
    of.  `turns_over_window` names the turns whose whole-row estimate exceeds
    the prompt window the trace recorded for this conversation.
    """
    records = []
    offset = 0
    while True:
        page, total = store.turns(limit=MAX_PAGE, offset=offset)
        records.extend(page)
        offset += len(page)
        if not page or offset >= total:
            break
    costs: list[int] = []
    measured: list[int] = []
    over_window: list[int] = []
    unreadable = 0
    parts: Counter[str] = Counter()
    for record in records:
        if record.body_unreadable:
            unreadable += 1
            continue
        cost = policy.turn_cost(record.messages)
        costs.append(cost)
        measured.append(record.context_tokens)
        if prompt_window > 0 and cost > prompt_window:
            over_window.append(record.turn_id)
        parts.update(_composition(record.messages))
    total = sum(parts.values()) or 1
    return {
        "turns": len(records),
        "unreadable": unreadable,
        "turn_tokens": stats(costs),
        "turns_over_window": over_window,
        "turns_over_window_count": len(over_window),
        "measured_context_tokens": stats(measured),
        "composition": {
            key: {"tokens": value, "share": round(value / total, 4)}
            for key, value in sorted(parts.items())
        },
    }


def _stores(events: Sequence[Mapping[str, Any]]) -> dict[str, TurnStore | None]:
    """Open each distinct turn store once; a missing file is `None`."""
    found: dict[str, TurnStore | None] = {}
    for event in events:
        path = str(event.get("database") or "")
        if path not in found:
            file = Path(path)
            found[path] = TurnStore(file) if path and file.is_file() else None
    return found


def _policy_rows(
    events: Sequence[Mapping[str, Any]],
    stores: Mapping[str, TurnStore | None],
    policy: ContextPolicy,
    ceiling: float | None,
) -> dict[str, Any]:
    outcomes: list[Replayed | dict[str, Any]] = []
    for index, event in enumerate(events):
        store = stores.get(str(event.get("database") or ""))
        if store is None:
            outcomes.append({"index": index, "error": "the turn store is missing"})
            continue
        try:
            outcomes.append(replay_event(event, store, policy, ceiling=ceiling))
        except Exception as exc:  # noqa: BLE001 — a bad row is a report line
            outcomes.append({"index": index, "error": str(exc)})
    row = aggregate(outcomes)
    row["policy"] = policy.name
    row["ceiling"] = "policy" if ceiling is None else ceiling
    return row


def _corpus(
    events: Sequence[Mapping[str, Any]],
    stores: Mapping[str, TurnStore | None],
    policy: ContextPolicy,
) -> dict[str, Any]:
    windows: dict[str, int] = {}
    for event in events:
        database = str(event.get("database") or "")
        windows[database] = int(event.get("prompt_window") or 0)
    summary: dict[str, Any] = {}
    for database, window in sorted(windows.items()):
        store = stores.get(database)
        if store is None:
            continue
        summary[database] = corpus_summary(store, policy, prompt_window=window)
    return summary


def run(
    home_dir: Path,
    *,
    trace: Path | None = None,
    policies: Sequence[str] | None = None,
    ceilings: Sequence[float] | None = None,
    out: Path | None = None,
    corpus: bool = True,
) -> dict[str, Any]:
    """Replay *home_dir*'s trace through the selected policies and write a report.

    *home_dir*'s `context.yaml` is the source: its `policies:` are what
    `--policy` (or `eval.policies`) names, its `trace.path` is where the trace
    is read from unless `trace` names another, and `eval.out` is the default
    report path.  A named policy the file does not define is refused, naming
    the definitions it has.
    """
    home_dir = Path(home_dir)
    loaded = load_context_config(home_dir / CONTEXT_CONFIG_NAME)
    trace_path = Path(trace) if trace is not None else loaded.trace_root(home_dir)
    files = trace_files(trace_path)
    events = read_events(trace_path) if files else []
    names = list(policies) if policies else list(loaded.eval.policies)
    ceilings_list = (
        list(ceilings) if ceilings is not None else list(loaded.eval.ceiling_sweep)
    )
    resolved = {name: loaded.policy_named(name) for name in names}
    stores = _stores(events)
    rows = []
    for name in names:
        policy = resolved[name]
        if ceilings_list:
            for ceiling in ceilings_list:
                rows.append(_policy_rows(events, stores, policy, ceiling))
        else:
            rows.append(_policy_rows(events, stores, policy, None))
    report: dict[str, Any] = {
        "version": REPORT_VERSION,
        "generated_at": now(),
        "home": str(home_dir),
        "trace_files": [str(file) for file in files],
        "events": len(events),
        "decisions": decision_summary(events),
        "corpus": (
            _corpus(events, stores, resolved[names[0]]) if corpus and names else {}
        ),
        "policies": rows,
    }
    report_path = Path(out) if out is not None else loaded.eval_out(home_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report["report_path"] = str(report_path)
    return report


def _print_report(report: Mapping[str, Any]) -> None:
    decisions_row = report.get("decisions") or {}
    print(
        f"events={report.get('events', 0)} "
        f"decisions={json.dumps(decisions_row, ensure_ascii=False)}"
    )
    for row in report.get("policies") or []:
        print(
            f"policy={row.get('policy')} ceiling={row.get('ceiling')} "
            f"replayed={row.get('replayed')}/{row.get('events')} "
            f"overflow={row.get('overflow')} ({row.get('overflow_rate')}) "
            f"tokens_mean={row.get('tokens', {}).get('mean')} "
            f"tokens_p90={row.get('tokens', {}).get('p90')} "
            f"matches_recorded={row.get('matches_recorded_rate')}"
        )
    print(f"report: {report.get('report_path')}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m slife2.lab.replay",
        description="Replay recorded context rebuilds under candidate policies.",
    )
    parser.add_argument("--home", default=None, help="the home the trace belongs to")
    parser.add_argument("--trace", default=None, help="a trace file or directory")
    parser.add_argument(
        "--policy",
        action="append",
        dest="policies",
        default=None,
        help="a policy name; repeat to compare (default: context.yaml's eval.policies)",
    )
    parser.add_argument(
        "--ceiling",
        action="append",
        type=float,
        dest="ceilings",
        default=None,
        help="a ceiling fraction to sweep; repeat for several",
    )
    parser.add_argument("--out", default=None, help="where the JSON report goes")
    parser.add_argument(
        "--no-corpus",
        action="store_true",
        help="skip the turn-store corpus summary",
    )
    args = parser.parse_args(argv)
    home_dir = Path(args.home) if args.home else paths.home()
    try:
        report = run(
            home_dir,
            trace=Path(args.trace) if args.trace else None,
            policies=args.policies,
            ceilings=args.ceilings,
            out=Path(args.out) if args.out else None,
            corpus=not args.no_corpus,
        )
    except (ContextConfigError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_report(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
