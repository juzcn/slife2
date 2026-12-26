"""The `message_granularity` kind's settings: what one of its definitions may write.

The six knobs shared by every kind (`slife2.libs.live_context.contract.MessagesSettings`)
plus the message-granularity ones: the preview caps that bound one row, the
output reservation of a decision call, and the smallest preview an oversized
turn's page may shrink to before it splits at message boundaries.
"""

from __future__ import annotations

from dataclasses import dataclass

from slife2.libs.host.section import Field, bound, read_int, read_number


@dataclass(frozen=True)
class MessageGranularitySettings:
    """The `message_granularity` kind's settings.

    Shared with the dual kind:

    * `ceiling` — the fraction of the prompt budget the live context may take.
    * `recall_page_limit` — how many candidates each leg of a recall retrieves.
    * `min_similarity` — the similarity floor a measured candidate must reach.
    * `keyword_weight` — the keyword leg's weight in the fused ranking.
    * `rerank_min_score` — the cross-encoder floor.
    * `compact_at` — the fraction at which the running turn's view is trimmed
      automatically (0 disables the automatic pass).

    This kind's own:

    * `preview_chars` — how much of one message a document row shows (head and
      tail with the omitted count), so a row's size is fixed and the document
      grows with message count rather than content size.
    * `header_chars` — how much of the agent's system prompt the document
      header shows; the header is repeated on every page and is fixed.
    * `decision_output` — tokens reserved for the decision model's answer (the
      keep-list) out of the page budget.
    * `min_preview_chars` — the smallest a preview is shrunk to before an
      oversized single turn is split at message boundaries.
    """

    ceiling: float = 0.8
    recall_page_limit: int = 80
    min_similarity: float = 0.52
    keyword_weight: float = 1.0
    rerank_min_score: float = 0.3
    compact_at: float = 0.9
    preview_chars: int = 600
    header_chars: int = 800
    decision_output: int = 1024
    min_preview_chars: int = 80


#: The fields a `message_granularity` definition may write.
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
    Field(
        "preview_chars",
        read_int,
        check=bound(lambda chars: chars >= 1, "{value} shows no preview"),
    ),
    Field(
        "header_chars",
        read_int,
        check=bound(lambda chars: chars >= 0, "{value} is negative"),
    ),
    Field(
        "decision_output",
        read_int,
        check=bound(lambda tokens: tokens >= 0, "{value} is negative"),
    ),
    Field(
        "min_preview_chars",
        read_int,
        check=bound(lambda chars: chars >= 1, "{value} shows no preview"),
    ),
)
