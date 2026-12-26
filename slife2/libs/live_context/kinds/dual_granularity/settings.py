"""The `dual_granularity` kind's settings: what one of its definitions may write.

Each kind owns its own settings class and the fields its `context.yaml`
definition takes; shared code reads only the attributes in
`slife2.libs.live_context.contract.MessagesSettings`.
"""

from __future__ import annotations

from dataclasses import dataclass

from slife2.libs.host.section import Field, bound, read_int, read_number


@dataclass(frozen=True)
class DualGranularitySettings:
    """The `dual_granularity` kind's settings: the parameters its definition carries.

    The six knobs a `dual_granularity` definition in `context.yaml` writes
    under its policy name — the rebuild's and the compaction's together.  They
    are the definition's, not the home's: two definitions of the same kind with
    different settings are two policies the surface may select between and the
    replay may compare.  `keyword_weight` is also what `turn_search` fuses on,
    so the model's own search and the rebuild's recall read one weight.
    """

    #: The fraction of the model's **prompt budget** (`prompt_window` — the
    #: window minus the completion request) a recall may top the kept turns up
    #: to.  The kept turns are the conversation's in-hand context and are never
    #: cut; the recall spends what they leave below the ceiling, and nothing at
    #: all when they already reach it.
    ceiling: float = 0.8
    #: How many candidates **each leg of the rebuild's recall** retrieves.  The
    #: fused pool is their union — twice this for one question, more for
    #: several — and the store does not cut it; the two floors and the token
    #: budget decide membership.  The store's page bound (`MAX_PAGE`, 200) caps
    #: each leg.  `turn_search` has a page of its own and reads none of this.
    recall_page_limit: int = 80
    #: The similarity a *measured* candidate must reach to be recalled.  **A
    #: filter, not an ordering**: a candidate below it is dropped whether or not
    #: the rest of the ranking would have selected it.  The keyword leg is
    #: exempt: it has no similarity to measure, and an exact match is a stronger
    #: signal than a cosine neighbourhood.
    #:
    #: **A cosine floor belongs to the embedding model, not to the design.**
    #: bge-m3 scores unrelated same-domain text near 0.5 on the project's own
    #: turn log, so 0.45 gates nothing and 0.52 is above that noise floor.
    min_similarity: float = 0.52
    #: Weighted RRF's weight on the keyword leg; the meaning leg is always 1.0.
    #: Start equal and lower it only against a labelled set — a weight is a
    #: belief about the corpus until it is measured.  `0` leaves the leg out.
    #: Read by the rebuild's recall and `turn_search`; the *order* the rebuild
    #: runs on is the reranker's when one is configured, so there it only
    #: shapes the pool the ranker sees.
    keyword_weight: float = 1.0
    #: The cross-encoder score a candidate must reach to stay in the selection,
    #: in 0–1.  **A filter, not an ordering**: what the ranker returned below it
    #: is dropped; its order is used only by the token budget.  `0.0` keeps
    #: whatever the reranker returned (it still reorders, and the order only
    #: matters where the token budget cuts); the shipped `0.3` keeps the turns a
    #: recall needs (0.37–1.0 on this project's log) and drops the incidental
    #: tail (0.00–0.24).  The scale belongs to the reranker, so calibrate it like
    #: `min_similarity` rather than copying a number from another model.  Every
    #: candidate in the fused recall pool (each leg's `recall_page_limit`, 80 by
    #: default) is reranked, so a hit RRF put low is still judged.
    rerank_min_score: float = 0.3
    #: The fraction of the **prompt budget** (`prompt_window` — the window minus
    #: the completion request) at which a turn compacts its own live view, or
    #: **0 for a manual-only `_context_compact`**.  The compaction half's
    #: threshold, so it belongs with the rest of the policy: the conversation
    #: snapshots it when it starts and hands that figure to the policy on every
    #: due check (the policy definition's value is where the snapshot comes
    #: from).
    compact_at: float = 0.9


#: The fields a `dual_granularity` definition may write.
FIELDS: tuple[Field, ...] = (
    Field(
        "ceiling",
        read_number,
        check=bound(
            lambda fraction: 0 < fraction <= 1,
            "{value} is not a window fraction (0 < ceiling <= 1)",
        ),
    ),
    Field(
        "recall_page_limit",
        read_int,
        check=bound(lambda page: page >= 1, "{value} recalls nothing"),
    ),
    # **A cosine is a similarity in [0, 1]**, so `min_similarity: 2` is a gate
    # nothing can pass — and it would recall nothing from the meaning leg
    # *silently*, since a keyword hit is exempt and the turn would simply run
    # on less context than the operator asked for.
    Field(
        "min_similarity",
        read_number,
        check=bound(
            lambda score: 0 <= score <= 1,
            "{value} is not a similarity (0-1)",
        ),
    ),
    Field(
        "keyword_weight",
        read_number,
        check=bound(lambda weight: weight >= 0, "{value} is negative"),
    ),
    Field(
        "rerank_min_score",
        read_number,
        check=bound(
            lambda score: 0 <= score <= 1,
            "{value} is not a score (0-1)",
        ),
    ),
    Field(
        "compact_at",
        read_number,
        check=bound(
            lambda fraction: 0 <= fraction <= 1,
            "{value} is not a window fraction (0 <= compact_at <= 1)",
        ),
    ),
)
