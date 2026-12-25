"""Relevance labels: what a recall should have returned, for an event.

**A labeled evaluation needs a ground truth nobody can derive from the trace.**
The trace records what the retriever ranked and what the policy selected, not
which turns actually answered the current work.  A researcher writes that down
in a JSONL file beside the trace — one line per rebuild event, naming the
turns that should be in the rebuilt context — and `slife2.lab.replay` scores
the funnel and every replayed policy against it.

**Refused rather than skipped.**  A malformed line, a duplicate event, or a
relevance list that is not positive turn ids is an error with the file, line
and field named: a silently dropped label changes the denominator of a paper's
recall figure.  A label for an event no trace file contains is not refused
here — it may belong to another trace in a multi-home experiment — but the
report names every unmatched key so it cannot vanish unnoticed.

The line shape is:

    {"event": "<event id or database@at>", "relevant": [12, 17]}

`relevant` is the set of turn ids that should be in the rebuilt context for
that event.  It is deduplicated; order is not meaningful.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .trace import event_key

#: The keys one label line may carry; anything else is refused.
_LABEL_KEYS = ("event", "relevant")


class LabelError(ValueError):
    """A labels file is missing, unreadable, or says something refused."""


def load_labels(path: Path) -> dict[str, tuple[int, ...]]:
    """Read one JSONL labels file into `{event_key: relevant turn ids}`.

    Raises:
        LabelError: If the file is missing, a line is not a JSON object with
            exactly the label keys, the same event is labeled twice, or
            `relevant` is not a non-empty list of positive integer turn ids.
    """
    if not path.is_file():
        raise LabelError(f"no labels file at {path}")
    labels: dict[str, tuple[int, ...]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise LabelError(f"cannot read {path}: {exc}") from exc
    for number, line in enumerate(lines, start=1):
        text = line.strip()
        if not text:
            continue
        try:
            item = json.loads(text)
        except ValueError as exc:
            raise LabelError(f"{path}:{number}: not JSON: {exc}") from exc
        if not isinstance(item, dict):
            raise LabelError(f"{path}:{number}: not a JSON object")
        unknown = sorted(set(item) - set(_LABEL_KEYS))
        if unknown:
            raise LabelError(
                f"{path}:{number}: unknown key(s) {', '.join(unknown)}; "
                f"a label has {', '.join(_LABEL_KEYS)}"
            )
        key = item.get("event")
        if not isinstance(key, str) or not key:
            raise LabelError(f"{path}:{number}: event must be a non-empty string")
        if key in labels:
            raise LabelError(f"{path}:{number}: event {key!r} is labeled twice")
        raw = item.get("relevant")
        if not isinstance(raw, list) or not raw:
            raise LabelError(
                f"{path}:{number}: relevant must be a non-empty list of turn ids"
            )
        ids: list[int] = []
        for value in raw:
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise LabelError(
                    f"{path}:{number}: relevant contains {value!r}, not a turn id"
                )
            if value not in ids:
                ids.append(value)
        labels[key] = tuple(ids)
    return labels


def labels_by_event(
    events: Sequence[Mapping[str, Any]], labels: Mapping[str, tuple[int, ...]]
) -> tuple[dict[int, tuple[int, ...]], list[str]]:
    """Match labels to event positions.

    Answers `(index -> relevant ids, unmatched label keys)`.  An event with no
    label is simply absent from the first mapping.
    """
    matched: dict[int, tuple[int, ...]] = {}
    seen: set[str] = set()
    for index, event in enumerate(events):
        key = event_key(event)
        found = labels.get(key)
        if found is not None:
            matched[index] = found
            seen.add(key)
    unmatched = sorted(set(labels) - seen)
    return matched, unmatched
