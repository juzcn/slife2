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
mechanical policy's rebuild half (cost, budget, fit, render) and the recorded
score floors (`min_similarity`, `rerank_min_score`).  A policy that re-screens
would need the model, and that is a live experiment, not this one.  Retrieval
itself — the hybrid pool and its order — depends on the query, the store and
the embedder; `keyword_weight` and `recall_page_limit` therefore come from the
recorded event, and a definition that changes them is flagged in its row rather
than silently reported as replayed.  The compaction half's `compact_at` is not
replayed either: a trace event records a rebuild, so a definition that changes
the threshold is recorded in provenance and left to the live run.  The screen's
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
  added and left over budget, headroom-gone count, how often the replay
  reproduced the recorded pre-screen selection, bootstrap intervals, and — when
  a labels file names the relevant turns — context recall, precision and hit
  rate.  Paired comparisons across the policy matrix carry a bootstrap interval
  and a permutation or McNemar p-value over the same events.

Run it as `python -m slife2.lab.replay --home <checkout> [options]`; a JSON
report is written (`eval.out` in `context.yaml`, or `runtime/eval-report.json`).
`--labels` adds the relevance-labeled recall figures, `--csv` and `--outcomes`
export the policy table and per-event outcomes as CSV for figures and further
statistics.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

from slife2 import __version__
from slife2.helpers.clock import now
from slife2.libs.host import paths
from slife2.libs.host.context_config import (
    CONTEXT_CONFIG_NAME,
    ContextConfigError,
    load_context_config,
)
from slife2.libs.live_context.contract import MessagesPolicy
from slife2.libs.live_context.kinds.dual_granularity import decisions
from slife2.libs.store.db import TurnStore
from slife2.libs.store.index import MAX_PAGE
from slife2.libs.turn.tokens import (
    estimate_message_tokens,
    estimate_text_tokens,
    estimate_turn_tokens,
)

from . import analysis
from .labels import LabelError, labels_by_event, load_labels
from .trace import TRACE_VERSION, event_key, read_events, trace_files

REPORT_VERSION = 2

#: Policy parameters the replay recomputes from a recorded event.  Anything
#: outside this list shaped the live retrieval and is reported as inherited.
REPLAYED_SETTINGS: tuple[str, ...] = (
    "ceiling",
    "min_similarity",
    "rerank_min_score",
)
INHERITED_SETTINGS: tuple[str, ...] = ("keyword_weight", "recall_page_limit")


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


def _settings_dict(policy: MessagesPolicy) -> dict[str, Any]:
    return asdict(cast(Any, policy.settings))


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
    inherited: tuple[str, ...] = ()
    mismatches: tuple[str, ...] = ()
    relevant: tuple[int, ...] = ()
    pool_missing: bool = False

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

    @property
    def context_recall(self) -> float | None:
        """Fraction of labeled relevant turns the replayed target holds."""
        if not self.relevant:
            return None
        wanted = set(self.relevant)
        return len(wanted & set(self.target)) / len(wanted)

    @property
    def context_precision(self) -> float | None:
        """Fraction of the replayed target that is labeled relevant."""
        if not self.relevant:
            return None
        wanted = set(self.relevant)
        return len(wanted & set(self.target)) / len(self.target) if self.target else 0.0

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


def _funnel_ids(recall: Mapping[str, Any]) -> list[int]:
    """Every turn id the recorded recall funnel named, in first-seen order."""
    found: list[int] = []
    for pair in recall.get("ranked") or []:
        found.append(int(pair[0]))
    for turn_id in recall.get("gated") or []:
        found.append(int(turn_id))
    for pair in recall.get("reranked") or []:
        found.append(int(pair[0]))
    for turn_id in recall.get("order") or []:
        found.append(int(turn_id))
    for turn_id in recall.get("kept") or []:
        found.append(int(turn_id))
    return list(dict.fromkeys(found))


def _replayed_order(recall: Mapping[str, Any], policy: MessagesPolicy) -> list[int]:
    """The candidate order *policy*'s floors leave from the recorded funnel.

    The store's fused ranking is gated by the policy's `min_similarity`, with a
    measured candidate exempt when it has no cosine; a reranker that scored the
    pool is then filtered by the policy's `rerank_min_score` in its own order,
    and a recall with no reranker scores (a period recall, or a failed/absent
    cross-encoder) keeps the fused order, exactly as `_recall_into` does live.
    """
    ranked = [
        (int(pair[0]), None if pair[1] is None else float(pair[1]))
        for pair in recall.get("ranked") or []
    ]
    gated = [
        turn_id for turn_id, _ in decisions.gate(ranked, policy.settings.min_similarity)
    ]
    reranked = [(int(pair[0]), float(pair[1])) for pair in recall.get("reranked") or []]
    if not reranked:
        return gated
    order: list[int] = []
    seen: set[int] = set()
    for turn_id, score in reranked:
        if score >= policy.settings.rerank_min_score and turn_id not in seen:
            seen.add(turn_id)
            order.append(turn_id)
    return order


def replay_event(
    event: Mapping[str, Any],
    store: TurnStore,
    policy: MessagesPolicy,
    *,
    ceiling: float | None = None,
    relevant: Sequence[int] = (),
) -> Replayed:
    """Put one recorded event through *policy* under *ceiling*.

    `ceiling` overrides the policy definition's own ceiling when given; absent,
    the policy's `settings.ceiling` is what its definition wrote.  The decision
    and the retrieval pool are the event's; the policy's cost, budget, score
    floors, fit and render are recomputed from the stored rows — the same rows
    the live rebuild rendered, so a policy change is the only difference.

    Raises:
        ValueError: If a turn the event names is missing from *store*, or the
            rendered list has an unexpected shape.
    """
    base = [int(turn_id) for turn_id in event.get("base") or []]
    recall = event.get("recall")
    recorded_order = [int(turn_id) for turn_id in (recall or {}).get("order") or []]
    question = bool((recall or {}).get("question"))
    funnel = _funnel_ids(recall) if recall is not None else []
    wanted = list(dict.fromkeys([*base, *recorded_order, *funnel]))
    records, missing = store.fetch_turns(wanted) if wanted else ([], [])
    if missing:
        raise ValueError(f"turn(s) {missing} are not in the turn store")
    by_id = {int(record.turn_id): record for record in records}
    unreadable = [turn_id for turn_id in wanted if by_id[turn_id].body_unreadable]
    if unreadable:
        raise ValueError(f"turn(s) {unreadable} have an unreadable body")
    costs = {turn_id: policy.turn_cost(by_id[turn_id].messages) for turn_id in wanted}
    base_cost = sum(costs.get(turn_id, 0) for turn_id in base)
    prompt_window = int(event.get("prompt_window") or 0)
    ceiling_now = float(ceiling if ceiling is not None else policy.settings.ceiling)

    kept: list[int] = []
    over_budget: list[int] = []
    headroom = ""
    budget = 0
    inherited: tuple[str, ...] = ()
    mismatches: tuple[str, ...] = ()
    pool_missing = False
    if recall is not None:
        budget = policy.recall_budget(
            prompt_window=prompt_window, base_cost=base_cost, ceiling=ceiling_now
        )
        # The live recall checks its headroom before it retrieves anything, so
        # a non-positive budget is `no_headroom` whether or not a pool was
        # recorded, and it never reports candidates as over budget when it did
        # not run.  The reverse is not symmetric: an event recorded under
        # `no_headroom` has no retrieval pool to counterfactually fit, so a
        # replay under a larger ceiling can only say the pool is missing and
        # cannot count as matching the recorded selection.
        if budget <= 0:
            headroom = "none"
        elif str(recall.get("status") or "") == "no_headroom":
            pool_missing = True
        else:
            order = _replayed_order(recall, policy)
            if order:
                kept = policy.fit(order, costs, budget, question=question)
                kept_set = set(kept)
                over_budget = [turn_id for turn_id in order if turn_id not in kept_set]
        recorded_settings = event.get("settings") or {}
        inherited = INHERITED_SETTINGS
        own = _settings_dict(policy)
        mismatches = tuple(
            name
            for name in INHERITED_SETTINGS
            if name in recorded_settings and recorded_settings[name] != own.get(name)
        )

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
            not pool_missing
            and isinstance(recorded, list)
            and [int(turn_id) for turn_id in recorded] == target
        ),
        recorded_tokens=int((event.get("rendered") or {}).get("tokens") or 0),
        inherited=inherited,
        mismatches=mismatches,
        relevant=tuple(int(turn_id) for turn_id in relevant),
        pool_missing=pool_missing,
    )


def aggregate(
    outcomes: Sequence[Replayed | dict[str, Any]],
    *,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """One policy-and-ceiling row from its per-event outcomes (or failures)."""
    replayed = [item for item in outcomes if isinstance(item, Replayed)]
    failed = [item for item in outcomes if isinstance(item, dict)]
    windows = [item for item in replayed if item.prompt_window > 0]
    overflows = [item for item in windows if not item.fits_window]
    labeled = [item for item in replayed if item.relevant]
    row: dict[str, Any] = {
        "events": len(outcomes),
        "replayed": len(replayed),
        "unreplayable": len(failed),
        "overflow": len(overflows),
        "overflow_rate": round(len(overflows) / len(windows), 4) if windows else 0.0,
        "tokens": stats([item.rendered_tokens for item in replayed]),
        "utilization_mean": (
            round(sum(item.utilization for item in windows) / len(windows), 4)
            if windows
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
        "pool_missing": sum(1 for item in replayed if item.pool_missing),
        "replayed_settings": list(REPLAYED_SETTINGS),
        "inherited_settings": sorted(
            {name for item in replayed for name in item.inherited}
        ),
        "inherited_differences": sorted(
            {name for item in replayed for name in item.mismatches}
        ),
    }
    intervals: dict[str, list[float]] = {}
    overflow_ci = analysis.bootstrap_interval(
        [0.0 if item.fits_window else 1.0 for item in windows],
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    if overflow_ci is not None:
        intervals["overflow_rate"] = overflow_ci
    tokens_ci = analysis.bootstrap_interval(
        [float(item.rendered_tokens) for item in replayed],
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    if tokens_ci is not None:
        intervals["tokens_mean"] = tokens_ci
    utilization_ci = analysis.bootstrap_interval(
        [item.utilization for item in windows],
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    if utilization_ci is not None:
        intervals["utilization_mean"] = utilization_ci
    row["intervals"] = intervals
    if labeled:
        recalls = [item.context_recall or 0.0 for item in labeled]
        hits = sum(len(set(item.relevant) & set(item.target)) for item in labeled)
        relevant_total = sum(len(set(item.relevant)) for item in labeled)
        selected_total = sum(len(item.target) for item in labeled)
        row.update(
            {
                "labeled_events": len(labeled),
                "context_recall": round(hits / relevant_total, 4)
                if relevant_total
                else 0.0,
                "context_precision": round(hits / selected_total, 4)
                if selected_total
                else 0.0,
                "hit_rate": round(
                    sum(1 for value in recalls if value > 0) / len(labeled), 4
                ),
            }
        )
        recall_ci = analysis.bootstrap_interval(
            recalls, confidence=confidence, resamples=resamples, seed=seed
        )
        if recall_ci is not None:
            intervals["context_recall"] = recall_ci
    return row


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


def recall_summary(
    events: Sequence[Mapping[str, Any]],
    labels: Mapping[str, tuple[int, ...]],
) -> dict[str, Any]:
    """Retrieval and selection quality against relevance labels.

    The funnel's ranked stages are scored against `relevant - base`: the turns
    the recall had to supply that the decision's keep-list did not already hold.
    Events where every relevant turn was already kept do not exercise retrieval
    and are left out of the stage means; a stage whose events are zero reports
    `events: 0`.  Selection figures are over every labeled event: `pre_screen`
    is the decision's keep plus the recall's recorded `kept`, `final` is the
    context after the screen.
    """
    matched, unmatched = labels_by_event(list(events), labels)
    stages: dict[str, list[tuple[Sequence[int], Sequence[int]]]] = {
        "fused": [],
        "gated": [],
        "reranked": [],
        "selected": [],
    }
    pre_hits = 0
    final_hits = 0
    relevant_total = 0
    final_total = 0
    for index, event in enumerate(events):
        relevant = matched.get(index)
        if relevant is None:
            continue
        base = {int(turn_id) for turn_id in event.get("base") or []}
        recall = event.get("recall")
        kept = (
            [int(turn_id) for turn_id in (recall or {}).get("kept") or []]
            if recall is not None
            else []
        )
        pre = base | set(kept)
        final = {int(turn_id) for turn_id in event.get("final") or []}
        pre_hits += len(set(relevant) & pre)
        final_hits += len(set(relevant) & final)
        relevant_total += len(set(relevant))
        final_total += len(final)
        if recall is None:
            continue
        status = str(recall.get("status") or "")
        if status in ("no_headroom", "empty_query"):
            continue
        wanted = [turn_id for turn_id in relevant if turn_id not in base]
        if not wanted:
            continue
        ranked = [int(pair[0]) for pair in recall.get("ranked") or []]
        gated = [int(turn_id) for turn_id in recall.get("gated") or []]
        reranked = [int(pair[0]) for pair in recall.get("reranked") or []]
        order = [int(turn_id) for turn_id in recall.get("order") or []]
        stages["fused"].append((ranked, wanted))
        stages["gated"].append((gated, wanted))
        if reranked:
            stages["reranked"].append((reranked, wanted))
        stages["selected"].append((order, wanted))
    return {
        "labels": len(labels),
        "matched": len(matched),
        "unmatched": unmatched,
        "events": len(matched),
        "stages": {
            name: analysis.aggregate_ranking(
                [order for order, _ in observations],
                [wanted for _, wanted in observations],
            )
            for name, observations in stages.items()
        },
        "selection": {
            "events": len(matched),
            "pre_screen_recall": round(pre_hits / relevant_total, 4)
            if relevant_total
            else 0.0,
            "final_recall": round(final_hits / relevant_total, 4)
            if relevant_total
            else 0.0,
            "final_precision": round(final_hits / final_total, 4)
            if final_total
            else 0.0,
        },
    }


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
    policy: MessagesPolicy,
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
    policy: MessagesPolicy,
    ceiling: float | None,
    labels: Mapping[int, tuple[int, ...]],
    *,
    confidence: float,
    resamples: int,
    seed: int,
) -> tuple[dict[str, Any], list[Replayed | dict[str, Any]]]:
    outcomes: list[Replayed | dict[str, Any]] = []
    for index, event in enumerate(events):
        store = stores.get(str(event.get("database") or ""))
        if store is None:
            outcomes.append({"index": index, "error": "the turn store is missing"})
            continue
        try:
            outcomes.append(
                replay_event(
                    event,
                    store,
                    policy,
                    ceiling=ceiling,
                    relevant=labels.get(index, ()),
                )
            )
        except Exception as exc:  # noqa: BLE001 — a bad row is a report line
            outcomes.append({"index": index, "error": str(exc)})
    row = aggregate(
        outcomes,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )
    row["policy"] = policy.name
    row["kind"] = policy.kind
    row["ceiling"] = "policy" if ceiling is None else ceiling
    return row, outcomes


def _pairs(
    left: list[Replayed | dict[str, Any]],
    right: list[Replayed | dict[str, Any]],
) -> list[tuple[Replayed, Replayed]]:
    return [
        (first, second)
        for first, second in zip(left, right, strict=True)
        if isinstance(first, Replayed) and isinstance(second, Replayed)
    ]


def comparisons(
    rows: Sequence[tuple[dict[str, Any], list[Replayed | dict[str, Any]]]],
    *,
    confidence: float,
    resamples: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Paired tests between every two policy-and-ceiling rows.

    Each row replayed the same events; pairing by event index removes the
    between-event variance.  `tokens` and `context_recall` use a bootstrap
    interval and a sign-flip permutation p-value; `overflow` uses exact McNemar
    on the events whose window is known.
    """
    found: list[dict[str, Any]] = []
    for left_index in range(len(rows)):
        left_row, left_outcomes = rows[left_index]
        for right_index in range(left_index + 1, len(rows)):
            right_row, right_outcomes = rows[right_index]
            paired = _pairs(left_outcomes, right_outcomes)
            if not paired:
                continue
            a_tokens = [float(first.rendered_tokens) for first, _ in paired]
            b_tokens = [float(second.rendered_tokens) for _, second in paired]
            entry: dict[str, Any] = {
                "a": {
                    "policy": left_row["policy"],
                    "ceiling": left_row["ceiling"],
                },
                "b": {
                    "policy": right_row["policy"],
                    "ceiling": right_row["ceiling"],
                },
                "events": len(paired),
                "tokens": analysis.paired_continuous(
                    a_tokens,
                    b_tokens,
                    confidence=confidence,
                    resamples=resamples,
                    seed=seed,
                ),
            }
            windowed = [
                (first, second)
                for first, second in paired
                if first.prompt_window > 0 and second.prompt_window > 0
            ]
            if windowed:
                entry["overflow"] = analysis.paired_binary(
                    [not first.fits_window for first, _ in windowed],
                    [not second.fits_window for _, second in windowed],
                )
            labeled = [
                (first, second)
                for first, second in paired
                if first.relevant and second.relevant
            ]
            if labeled:
                entry["context_recall"] = analysis.paired_continuous(
                    [first.context_recall or 0.0 for first, _ in labeled],
                    [second.context_recall or 0.0 for _, second in labeled],
                    confidence=confidence,
                    resamples=resamples,
                    seed=seed,
                )
            found.append(entry)
    return found


def _corpus(
    events: Sequence[Mapping[str, Any]],
    stores: Mapping[str, TurnStore | None],
    policy: MessagesPolicy,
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


def _digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def _cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(str(item) for item in value)
    return value


def _write_summary_csv(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    columns = (
        "policy",
        "kind",
        "ceiling",
        "events",
        "replayed",
        "unreplayable",
        "overflow",
        "overflow_rate",
        "overflow_rate_ci_low",
        "overflow_rate_ci_high",
        "tokens_mean",
        "tokens_p50",
        "tokens_p90",
        "tokens_max",
        "tokens_mean_ci_low",
        "tokens_mean_ci_high",
        "utilization_mean",
        "utilization_mean_ci_low",
        "utilization_mean_ci_high",
        "turns_mean",
        "recalled_mean",
        "over_budget_turns",
        "over_budget_events",
        "headroom_none",
        "matches_recorded",
        "matches_recorded_rate",
        "labeled_events",
        "context_recall",
        "context_precision",
        "hit_rate",
        "context_recall_ci_low",
        "context_recall_ci_high",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            intervals = row.get("intervals") or {}
            flat = {
                **row,
                "tokens_mean": (row.get("tokens") or {}).get("mean"),
                "tokens_p50": (row.get("tokens") or {}).get("p50"),
                "tokens_p90": (row.get("tokens") or {}).get("p90"),
                "tokens_max": (row.get("tokens") or {}).get("max"),
                "turns_mean": (row.get("turns") or {}).get("mean"),
                "recalled_mean": (row.get("recalled") or {}).get("mean"),
                "overflow_rate_ci_low": intervals.get("overflow_rate", [None, None])[0],
                "overflow_rate_ci_high": intervals.get("overflow_rate", [None, None])[
                    1
                ],
                "tokens_mean_ci_low": intervals.get("tokens_mean", [None, None])[0],
                "tokens_mean_ci_high": intervals.get("tokens_mean", [None, None])[1],
                "utilization_mean_ci_low": intervals.get(
                    "utilization_mean", [None, None]
                )[0],
                "utilization_mean_ci_high": intervals.get(
                    "utilization_mean", [None, None]
                )[1],
                "context_recall_ci_low": intervals.get("context_recall", [None, None])[
                    0
                ],
                "context_recall_ci_high": intervals.get("context_recall", [None, None])[
                    1
                ],
            }
            writer.writerow([_cell(flat.get(column)) for column in columns])


def _write_outcomes_csv(
    rows: Sequence[tuple[dict[str, Any], list[Replayed | dict[str, Any]]]],
    events: Sequence[Mapping[str, Any]],
    labels: Mapping[int, tuple[int, ...]],
    path: Path,
) -> None:
    columns = (
        "policy",
        "ceiling",
        "event_index",
        "event_id",
        "agent",
        "database",
        "prompt_window",
        "headroom",
        "budget",
        "base_cost",
        "rendered_tokens",
        "kept",
        "target",
        "overflow_tokens",
        "utilization",
        "matches_recorded",
        "pool_missing",
        "context_recall",
        "error",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(columns)
        for row, outcomes in rows:
            for index, outcome in enumerate(outcomes):
                event = events[index] if index < len(events) else {}
                base = {
                    "policy": row.get("policy"),
                    "ceiling": row.get("ceiling"),
                    "event_index": index,
                    "event_id": event_key(event) if event else "",
                    "agent": event.get("agent") if event else "",
                    "database": event.get("database") if event else "",
                }
                if isinstance(outcome, Replayed):
                    values = {
                        **base,
                        "prompt_window": outcome.prompt_window,
                        "headroom": outcome.headroom,
                        "budget": outcome.budget,
                        "base_cost": outcome.base_cost,
                        "rendered_tokens": outcome.rendered_tokens,
                        "kept": outcome.kept,
                        "target": outcome.target,
                        "overflow_tokens": outcome.overflow_tokens,
                        "utilization": round(outcome.utilization, 4),
                        "matches_recorded": outcome.matches_recorded,
                        "pool_missing": outcome.pool_missing,
                        "context_recall": (
                            round(outcome.context_recall, 4)
                            if outcome.context_recall is not None
                            else None
                        ),
                        "error": "",
                    }
                else:
                    values = {
                        **base,
                        "error": outcome.get("error", ""),
                    }
                writer.writerow([_cell(values.get(column)) for column in columns])


def run(
    home_dir: Path,
    *,
    trace: Path | None = None,
    policies: Sequence[str] | None = None,
    ceilings: Sequence[float] | None = None,
    out: Path | None = None,
    corpus: bool = True,
    labels: Path | None = None,
    confidence: float = 0.95,
    resamples: int = 1000,
    seed: int = 0,
    csv_out: Path | None = None,
    outcomes: Path | None = None,
) -> dict[str, Any]:
    """Replay *home_dir*'s trace through the selected policies and write a report.

    *home_dir*'s `context.yaml` is the source: its `messages.live_context` policies are what
    `--policy` (or `eval.policies`) names, its `trace.path` is where the trace
    is read from unless `trace` names another, and `eval.out` is the default
    report path.  A named policy the file does not define is refused, naming
    the definitions it has.

    *labels* is an optional JSONL relevance file (`slife2.lab.labels`) whose
    event keys are matched by `slife2.lab.trace.event_key`.  `csv_out` and
    `outcomes` write the per-policy summary and per-event CSV tables.
    """
    home_dir = Path(home_dir)
    loaded = load_context_config(home_dir / CONTEXT_CONFIG_NAME)
    if trace is not None:
        trace_path = Path(trace)
        if not trace_path.exists():
            raise ValueError(f"no trace at {trace_path}")
    else:
        trace_path = loaded.trace_root(home_dir)
    files = trace_files(trace_path)
    events = read_events(trace_path) if files else []
    names = list(policies) if policies else list(loaded.eval.policies)
    ceilings_list = (
        list(ceilings) if ceilings is not None else list(loaded.eval.ceiling_sweep)
    )
    for ceiling in ceilings_list:
        if (
            isinstance(ceiling, bool)
            or not isinstance(ceiling, (int, float))
            or not 0 < ceiling <= 1
        ):
            raise ValueError(
                f"ceiling {ceiling!r} is not a window fraction (0 < ceiling <= 1)"
            )
    if not 0 < confidence < 1:
        raise ValueError(
            f"confidence {confidence!r} is not a fraction (0 < confidence < 1)"
        )
    if isinstance(resamples, bool) or not isinstance(resamples, int) or resamples < 1:
        raise ValueError(f"resamples {resamples!r} is not a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed {seed!r} is not an integer")
    label_map = load_labels(Path(labels)) if labels is not None else None
    matched_labels, _ = (
        labels_by_event(events, label_map) if label_map is not None else ({}, [])
    )
    resolved = {name: loaded.messages_named(name) for name in names}
    stores = _stores(events)
    rows: list[dict[str, Any]] = []
    row_outcomes: list[tuple[dict[str, Any], list[Replayed | dict[str, Any]]]] = []
    for name in names:
        policy = resolved[name]
        swing: list[float | None] = (
            [float(ceiling) for ceiling in ceilings_list] if ceilings_list else [None]
        )
        for ceiling in swing:
            row, per_event = _policy_rows(
                events,
                stores,
                policy,
                ceiling,
                matched_labels,
                confidence=confidence,
                resamples=resamples,
                seed=seed,
            )
            rows.append(row)
            row_outcomes.append((row, per_event))
    report: dict[str, Any] = {
        "version": REPORT_VERSION,
        "generated_at": now(),
        "home": str(home_dir),
        "provenance": {
            "slife2_version": __version__,
            "trace_version": TRACE_VERSION,
            "report_version": REPORT_VERSION,
            "context_config": str(loaded.path) if loaded.path is not None else "",
            "policies": {
                name: {
                    "kind": policy.kind,
                    "settings": _settings_dict(policy),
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
            "trace_digests": {str(file): _digest(file) for file in files},
            "labels": str(labels) if labels is not None else "",
        },
        "statistics": {
            "confidence": confidence,
            "resamples": resamples,
            "seed": seed,
        },
        "trace_files": [str(file) for file in files],
        "events": len(events),
        "decisions": decision_summary(events),
        "corpus": (
            _corpus(events, stores, resolved[names[0]]) if corpus and names else {}
        ),
        "policies": rows,
        "comparisons": comparisons(
            row_outcomes,
            confidence=confidence,
            resamples=resamples,
            seed=seed,
        ),
    }
    if label_map is not None:
        report["labels"] = {
            "path": str(labels),
            "entries": len(label_map),
            "matched": len(matched_labels),
        }
        report["recall"] = recall_summary(events, label_map)
    report_path = Path(out) if out is not None else loaded.eval_out(home_dir)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report["report_path"] = str(report_path)
    exports: dict[str, str] = {}
    if csv_out is not None:
        _write_summary_csv(rows, Path(csv_out))
        exports["csv"] = str(csv_out)
    if outcomes is not None:
        _write_outcomes_csv(row_outcomes, events, matched_labels, Path(outcomes))
        exports["outcomes"] = str(outcomes)
    if exports:
        report["exports"] = exports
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
    recall = report.get("recall")
    if isinstance(recall, Mapping):
        selection = recall.get("selection") or {}
        print(
            f"recall labels={recall.get('matched')}/{recall.get('labels')} "
            f"pre_screen={selection.get('pre_screen_recall')} "
            f"final={selection.get('final_recall')}"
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
        help="a live_context policy name; repeat to compare "
        "(default: context.yaml's eval.policies)",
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
    parser.add_argument(
        "--labels",
        default=None,
        help="JSONL relevance labels for the recalled turns",
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="write the per-policy summary table as CSV",
    )
    parser.add_argument(
        "--outcomes",
        default=None,
        help="write per-event outcomes as CSV",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="bootstrap interval confidence (default: 0.95)",
    )
    parser.add_argument(
        "--resamples",
        type=int,
        default=1000,
        help="bootstrap resamples (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="resampling seed recorded in the report (default: 0)",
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
            labels=Path(args.labels) if args.labels else None,
            confidence=args.confidence,
            resamples=args.resamples,
            seed=args.seed,
            csv_out=Path(args.csv) if args.csv else None,
            outcomes=Path(args.outcomes) if args.outcomes else None,
        )
    except (ContextConfigError, LabelError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    _print_report(report)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
