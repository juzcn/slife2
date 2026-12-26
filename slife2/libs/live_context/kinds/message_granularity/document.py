"""The in-memory message document a decision call decides over.

**Rows, previews and pages — never a file and never the agent's own message
array.**  One row per message carries its address (`turn_id.index` for a saved
turn, `cur.index` for the running turn), its role and kind, its estimated
token count, and a bounded preview (head and tail with the omitted count), so
a row's size is fixed and the document grows with message count, not content
size.  The header repeats the agent's system prompt (preview-capped and fixed),
the budget/usage figure, the current work and a one-line index of every in-hand
turn.

**Paging packs whole turns under the decision input budget**: the prompt window
minus the instruction, the reserved output and the header.  A single turn over
that budget first shrinks its previews down to `min_preview_chars`, then splits
at message boundaries.  Every page repeats the header; only the page holding
the running turn asks the recall condition.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from slife2.libs.turn.messages import Message
from slife2.libs.turn.tokens import estimate_message_tokens, estimate_text_tokens

#: The prefix a message of the turn running carries in its address.
CURRENT_PREFIX = "cur."

#: The row marker the document renders before its JSON lines.
ROWS_MARKER = "MESSAGE ROWS (one JSON object per line; keep ids exactly as written):"


def turn_address(turn_id: int, index: int) -> str:
    """The address of a saved turn's message at *index*: `{turn_id}.{index}`."""
    return f"{int(turn_id)}.{int(index)}"


def current_address(index: int) -> str:
    """The address of the running turn's message at *index*: `cur.{index}`."""
    return f"{CURRENT_PREFIX}{int(index)}"


def message_text(message: Mapping[str, Any]) -> str:
    """The text a row's preview is drawn from.

    A user's or tool result's content, an assistant message's prose, its tool
    calls, and — when it wrote no prose — its thinking.  A list content keeps
    its text parts and names each non-text part.
    """
    content = message.get("content")
    parts: list[str] = []
    if isinstance(content, str):
        if content:
            parts.append(content)
    elif isinstance(content, list):
        texts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text" and isinstance(part.get("text"), str):
                if part["text"]:
                    texts.append(part["text"])
            else:
                texts.append(f"[{part.get('type') or 'attachment'}]")
        if texts:
            parts.append(" ".join(texts))
    calls = message.get("tool_calls")
    if isinstance(calls, list):
        for call in calls:
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            function = function if isinstance(function, dict) else {}
            name = str(function.get("name") or "")
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                arguments = "" if arguments is None else str(arguments)
            parts.append(f"call {name}({arguments})")
    thinking = message.get("thinking")
    if isinstance(thinking, str) and thinking.strip() and not parts:
        parts.append(thinking)
    return "\n".join(parts)


def message_kind(message: Mapping[str, Any]) -> str:
    """The row's kind: user / assistant / tool_call / thinking / result."""
    role = str(message.get("role") or "")
    if role == "user":
        return "user"
    if role == "tool":
        return "result"
    if role == "assistant":
        calls = message.get("tool_calls")
        if isinstance(calls, list) and calls:
            return "tool_call"
        thinking = message.get("thinking")
        content = message.get("content")
        has_text = isinstance(content, str) and bool(content.strip())
        if isinstance(thinking, str) and thinking.strip() and not has_text:
            return "thinking"
        return "assistant"
    return role or "other"


@dataclass(frozen=True)
class Row:
    """One message as a decision document row.

    `turn` is the saved turn id as a string, or `"cur"` for the running turn;
    `index` is the message's position in that turn (for the running turn, its
    position from the opening).  `fixed` marks a row the harness keeps whatever
    the decision names (the running turn's opening and frontier).
    """

    id: str
    turn: str
    index: int
    role: str
    kind: str
    tokens: int
    text: str
    message: Mapping[str, Any]
    fixed: bool = False


def row_of(
    mid: str,
    message: Mapping[str, Any],
    *,
    fixed: bool = False,
) -> Row:
    """One row from an address and a record/wire message."""
    turn, _, index = mid.rpartition(".")
    try:
        position = int(index)
    except ValueError:
        position = 0
    return Row(
        id=mid,
        turn=turn,
        index=position,
        role=str(message.get("role") or ""),
        kind=message_kind(message),
        tokens=estimate_message_tokens(message),
        text=message_text(message),
        message=message,
        fixed=fixed,
    )


def rows_for_turn(turn_id: int, messages: Sequence[Mapping[str, Any]]) -> list[Row]:
    """Rows for one saved turn's stored messages, addressed `T.N`."""
    return [
        row_of(turn_address(turn_id, index), message)
        for index, message in enumerate(messages)
    ]


def _opening_of(messages: Sequence[Message]) -> int | None:
    from slife2.libs.live_context.contract import opening_index

    return opening_index(messages)


def view_messages(
    messages: Sequence[Message], hidden: Collection[str]
) -> list[Message]:
    """The messages the model is sent: the live list minus the hidden ids.

    **No annotation.**  Unlike the dual kind's view, a message-granularity
    view writes no `[MESSAGE:{"id": …}]` note into anything: the agent never
    sees a message id.  The ids are the harness's, on `Message.mid` (a saved
    turn's `{turn_id}.{index}`) or counted from the running turn's opening
    (`cur.{index}`); hiding one message does not renumber the ones around it.
    """
    hidden_ids = set(hidden)
    at = _opening_of(messages)
    out: list[Message] = []
    for index, message in enumerate(messages):
        mid = message.mid or (
            f"{CURRENT_PREFIX}{index - at}"
            if at is not None and index >= at
            else ""
        )
        if mid and mid in hidden_ids:
            continue
        out.append(message)
    return out


def rows_of_view(messages: Sequence[Message]) -> list[Row]:
    """Rows for a live view's messages; the system prompt is never a row.

    A historical message carries its `mid`; a message of the turn running is
    `cur.{index}` counted from the opening.  The running turn's opening and
    its frontier (the last message of the view) are fixed rows.
    """
    at = _opening_of(messages)
    last = -1
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].role != "system":
            last = index
            break
    opening_id = (
        f"{CURRENT_PREFIX}0"
        if at is not None and at < len(messages)
        else ""
    )
    rows: list[Row] = []
    for index, message in enumerate(messages):
        if message.role == "system":
            continue
        mid = message.mid or (
            f"{CURRENT_PREFIX}{index - at}"
            if at is not None and index >= at
            else ""
        )
        if not mid:
            continue
        record = message.to_record()
        fixed = mid == opening_id or index == last
        rows.append(row_of(mid, record, fixed=fixed))
    return rows


def rows_from_wire(
    messages: Sequence[Mapping[str, Any]], *, carried: int | None = None
) -> list[Row]:
    """Rows for the live list as the agent server sends it over the RPC.

    A historical message carries `_mid`; the carried tail (the running turn's
    messages, from its opening on) has none and is addressed `cur.N`.  When
    *carried* is given it is the tail's length (from the end); otherwise the
    opening is the last user message.  The system prompt is never a row.
    """
    at: int | None
    if carried is not None and carried > 0:
        at = len(messages) - carried
    else:
        at = None
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].get("role") == "user":
                at = index
                break
    last = -1
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") != "system":
            last = index
            break
    rows: list[Row] = []
    for index, message in enumerate(messages):
        if message.get("role") == "system":
            continue
        mid = message.get("_mid") or message.get("mid")
        if not mid:
            if at is None or index < at:
                continue
            mid = f"{CURRENT_PREFIX}{index - at}"
        fixed = mid == f"{CURRENT_PREFIX}0" or index == last
        rows.append(row_of(str(mid), message, fixed=fixed))
    return rows


def fixed_rows(rows: Sequence[Row]) -> set[str]:
    """The ids of the fixed rows: the running turn's opening and frontier."""
    return {row.id for row in rows if row.fixed}


def exchange_members(rows: Sequence[Row]) -> list[list[str]]:
    """Each tool exchange's member ids: the assistant message and its results.

    One exchange is an assistant message with tool calls plus every tool result
    answering one of its calls, within the same turn; the rows are in time
    order, so the results follow their call.
    """
    groups: list[list[str]] = []
    for index, row in enumerate(rows):
        if row.role != "assistant":
            continue
        calls = row.message.get("tool_calls")
        if not isinstance(calls, list) or not calls:
            continue
        call_ids = {
            str(call.get("id"))
            for call in calls
            if isinstance(call, dict) and call.get("id") is not None
        }
        group = [row.id]
        for other in rows[index + 1 :]:
            if other.turn != row.turn or other.role == "assistant":
                break
            if other.role == "tool" and str(other.message.get("tool_call_id")) in call_ids:
                group.append(other.id)
        groups.append(group)
    return groups


def preview(text: str, cap: int) -> str:
    """A bounded head+tail preview with the omitted count.

    Under the cap the whole text; over it the head and tail split evenly and a
    bracketed sentence says how many characters were omitted between them.
    """
    if cap <= 0:
        return ""
    if len(text) <= cap:
        return text
    head = cap // 2
    tail = cap - head
    omitted = len(text) - head - tail
    if tail <= 0:
        return f"{text[:head]} …[{omitted} chars omitted]"
    return f"{text[:head]} …[{omitted} chars omitted]… {text[-tail:]}"


def render_row(row: Row, preview_chars: int) -> str:
    """One row as a JSON line of the document."""
    import json

    payload: dict[str, Any] = {
        "id": row.id,
        "role": row.role,
        "kind": row.kind,
        "tokens": row.tokens,
        "preview": preview(row.text, preview_chars),
    }
    if row.fixed:
        payload["fixed"] = True
    return json.dumps(payload, ensure_ascii=False)


def render_document(header: str, rows: Sequence[Row], preview_chars: int) -> str:
    """The user message's text: the header, then one JSON line per row."""
    lines = [header.rstrip(), "", ROWS_MARKER]
    lines.extend(render_row(row, preview_chars) for row in rows)
    return "\n".join(lines)


def header_text(
    *,
    head: Mapping[str, Any] | None,
    rows: Sequence[Row],
    header_chars: int,
    budget_line: str,
    usage: str,
) -> str:
    """The per-page header: system prompt, budget/usage, current work, in-hand index.

    **Fixed and repeated on every page.**  The system prompt is preview-capped
    by `header_chars`; the current-work line names the running turn's opening
    and frontier so a later page still knows what the work is; the in-hand
    index is one line per turn with its message count and estimated tokens.
    """
    lines: list[str] = []
    lines.append("FIXED SYSTEM PROMPT (the conversation's own prompt, preview only):")
    system_text = message_text(head) if head is not None else ""
    lines.append(preview(system_text, header_chars) if system_text else "(none)")
    lines.append("")
    lines.append(f"CONTEXT: last measured call {usage or 'not measured'}. {budget_line}")
    running = [row for row in rows if row.turn == CURRENT_PREFIX.rstrip(".")]
    if running:
        opening = next((row for row in running if row.index == 0), running[0])
        frontier = running[-1]
        lines.append(
            "CURRENT WORK: the running turn is not saved yet (rows `cur.N`, "
            f"fixed opening {opening.id} and fixed frontier {frontier.id}): "
            f"opening: {preview(opening.text, 160)!r}; "
            f"frontier: {preview(frontier.text, 160)!r}."
        )
    else:
        lines.append("CURRENT WORK: no running turn is in this document.")
    by_turn: dict[str, list[Row]] = {}
    for row in rows:
        by_turn.setdefault(row.turn, []).append(row)
    index_parts: list[str] = []
    for turn, trows in by_turn.items():
        label = "running cur" if turn == "cur" else f"turn {turn}"
        tokens = sum(row.tokens for row in trows)
        index_parts.append(f"{label}: {len(trows)} msg / ~{tokens} tok")
    lines.append("IN-HAND TURNS: " + ("; ".join(index_parts) if index_parts else "none"))
    return "\n".join(lines)


@dataclass(frozen=True)
class Page:
    """One decision call's rows and the document text built for it."""

    rows: list[Row]
    document: str
    preview_chars: int
    #: Whether this page asks the recall condition (the page holding the
    #: running turn — or the last page when no running turn is in hand).
    recall: bool


def pack_pages(
    rows: Sequence[Row],
    *,
    header: str,
    page_budget: int,
    preview_chars: int,
    min_preview_chars: int,
    ask_recall: bool = True,
) -> list[Page]:
    """Pack whole turns into pages under *page_budget* tokens.

    **Whole turns first.**  Rows are grouped by their turn (`cur` is one
    group); a group joins the current page when the rendered header and lines
    fit.  **A group over the budget shrinks before it splits**: its previews
    are reduced from `preview_chars` down to `min_preview_chars` (halving until
    it fits), and only then is it split at message boundaries into pages that
    each fit.  A single message that still does not fit at the smallest preview
    is given a page of its own: a preview cap can only shrink so far.

    The first page holding a running-turn row is marked `recall` (when
    *ask_recall*); with no running row, the last page asks.
    """
    groups: list[list[Row]] = []
    for row in rows:
        if groups and groups[-1][0].turn == row.turn:
            groups[-1].append(row)
        else:
            groups.append([row])

    base = estimate_text_tokens(header) + estimate_text_tokens(ROWS_MARKER) + 4
    available = max(page_budget - base, 1)
    cap = max(1, preview_chars)
    floor = max(1, min(min_preview_chars, cap))

    def line_cost(group: Sequence[Row], use_cap: int) -> int:
        return sum(
            estimate_text_tokens(render_row(row, use_cap)) + 1 for row in group
        )

    def emit(group: list[Row], use_cap: int) -> Page:
        document = render_document(header, group, use_cap)
        return Page(
            rows=list(group),
            document=document,
            preview_chars=use_cap,
            recall=False,
        )

    pages: list[Page] = []
    current: list[Row] = []
    current_cost = 0

    def flush() -> None:
        nonlocal current, current_cost
        if current:
            pages.append(emit(current, cap))
            current = []
            current_cost = 0

    for group in groups:
        cost = line_cost(group, cap)
        if cost <= available:
            if current and current_cost + cost > available:
                flush()
            current.extend(group)
            current_cost += cost
            continue
        flush()
        # The group alone is over budget: shrink its previews, then split.
        shrunk = _shrunk_cap(group, available, cap, floor, line_cost)
        if shrunk is not None:
            pages.append(emit(group, shrunk))
            continue
        chunk: list[Row] = []
        chunk_cost = 0
        for row in group:
            row_cost = line_cost([row], floor)
            if chunk and chunk_cost + row_cost > available:
                pages.append(emit(chunk, floor))
                chunk = []
                chunk_cost = 0
            chunk.append(row)
            chunk_cost += row_cost
        if chunk:
            pages.append(emit(chunk, floor))
    flush()

    if not pages:
        pages.append(emit([], cap))
    if ask_recall:
        marked = False
        for index, page in enumerate(pages):
            if any(row.turn == "cur" for row in page.rows):
                pages[index] = Page(
                    rows=page.rows,
                    document=page.document,
                    preview_chars=page.preview_chars,
                    recall=True,
                )
                marked = True
                break
        if not marked:
            last = pages[-1]
            pages[-1] = Page(
                rows=last.rows,
                document=last.document,
                preview_chars=last.preview_chars,
                recall=True,
            )
    return pages


def _shrunk_cap(
    group: Sequence[Row],
    available: int,
    cap: int,
    floor: int,
    line_cost: Any,
) -> int | None:
    """The largest halved preview cap at which *group* fits, or None."""
    probe = cap
    while probe > floor:
        probe = max(floor, probe // 2)
        if line_cost(group, probe) <= available:
            return probe
    return None
