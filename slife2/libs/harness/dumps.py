"""The truncation of a tool result that does not fit, and the address of its file.

**What this is for.**  A tool can return more text than a conversation can
carry, and that text is then carried by *every* request the conversation makes
afterwards.  Nothing here decides whether an output is the right length — that
is the tool designer's business — so the whole of it is kept (a `dump`, in the
cabinet) and what the conversation gets is a **window** of it, fitted to
`messages.tool_result.bytes` by the selected policy, and an address: the
`[DUMP:…]` marker names the call, the file's size and its path, and the model
reads the rest with `dump_read` or finds a part of it with `dump_grep`.

Two fits live here, one per `messages.tool_result` kind: `window` keeps the
largest prefix of the output (`keep_head_dump`), and `head_tail` keeps the
largest prefix and suffix, omitting the middle (`keep_head_tail_dump`).  Both
carry the same address and the same whole file.

**The bound is bytes, not tokens.**  This is a size cap on one result, not a
token accounting of the conversation; the recall's `ceiling` is the token guard.
Bytes need no vocabulary and cost one expression to measure, and a UTF-8 byte
tracks text volume across scripts better than a character does.

**Why a fixed window and not a selection.**  Choosing the *interesting* lines
is what a model call used to do here.  It was expensive — every shortened
result paid a second model call carrying the result and the conversation — and
it was unreliable in the way that matters: its input could itself be the whole
output, so the step meant to protect the context could overflow it.  A
truncation is a fixed rule with a fixed cost, and the model can undo it by
reading the file.  The window is also what tells a model what kind of output it
is: text, JSON, a log, or bytes that are not text at all.  A model that sees
the latter has no reason to read on, and if it does, the readers are bounded.

**The address is the tool call id**, which both sides already carry: the
conversation's own tool message holds it and the cabinet's dump is keyed by it.
Nothing has to be invented or kept in step.

Every turn with a cabinet gets the dump — the agent's own and an agent task's
alike, because a task stands in for the conversation that started it and its
cabinet is that conversation's.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable

from slife2.libs.store.index import storable
from slife2.libs.turn.messages import ToolCall

#: How the harness fits one tool result into a conversation: the call it came
#: from and the text the tool answered with.  **A callback rather than a
#: method**, for the reason `approve` and `deliver` are: the loop does not know
#: which cabinet holds the dump.  A loop with no callback passes the result
#: through unchanged, which is its answer to "nobody said otherwise".
Compress = Callable[[ToolCall, str], Awaitable[str]]

#: The harness's own annotation.  **A name in capitals is the harness's**, by
#: the convention SDD §5.5 states and `[TURN:{…}]` wears — nothing reads the
#: case, and what the capitals are for is a reader telling an annotation from
#: something somebody said.  Nothing goes inside the brackets but the payload,
#: because the payload is the part a model copies out.
MARKER = "[DUMP:"
MARKER_END = "]"


def text_size(text: str) -> int:
    """`text`'s size as the model receives it, in UTF-8 bytes.

    `backslashreplace` is the same rule `as_tool_text` applies: a lone surrogate
    cannot be encoded at all, and it travels as the `\\uXXXX` escape it would
    have been.  The measure and the message therefore count the same bytes.
    """
    return len(text.encode("utf-8", "backslashreplace"))


#: The sentence that names the readers, shared by both fits.
_READ_BACK = (
    "The whole output is saved at the file path in the marker; read it with "
    "`dump_read` (mode line or char) or find text with `dump_grep`."
)


def _marker(call: str, size: int, where: str) -> str:
    """The `[DUMP:{"call": …, "bytes": …, "file": …}]` address of one output."""
    return (
        f"{MARKER}"
        f"{json.dumps({'call': call, 'bytes': size, 'file': where}, ensure_ascii=False, separators=(',', ':'))}"
        f"{MARKER_END}"
    )


def window(*, call: str, text: str, where: str, size: int, budget: int) -> str:
    """The head of one output, with the path of the whole.

    The marker is `[DUMP:{"call": …, "bytes": …, "file": …}]` and the sentence
    after it says how much was cut and which tools read the rest.  The path is
    the file the cabinet wrote, **relative to the agent's data directory** (the
    working directory its own tools run in), so a marker stays true when the
    home is moved, and a reader can open it or pass it to another tool.
    **The whole answer is measured against the budget and the head is what
    gives way**: the marker and the sentence are the address, and an answer
    whose marker was clipped is a conversation that has given up the bound
    *and* broken the address while looking like success.  A budget too small to
    hold the address is therefore a failure, not a shorter window.

    **Nothing in the marker is counted.**  `bytes` is the size of the file the
    cabinet wrote, read with one `stat`; a character count would be O(1) but is
    not needed to read the file, and a line count would mean scanning the whole
    output — work the marker does not need.  So the marker carries no counts:
    the head length says where this window stops, and `dump_read` answers how
    many lines and characters there are when a model asks to read them.
    """
    # **The head is measured in the units the file holds.**  The cabinet writes
    # `storable(body)`, and a surrogate pair is two code units in the raw string
    # but one character in the file — so slicing before the normalization made
    # the announced "first N characters" name a different offset than
    # `dump_read(mode="char")` uses, and an odd cut could leave half a pair.
    text = storable(text)
    total_chars = len(text)
    head = _marker(call, size, where)

    def render(shown: int) -> str:
        said = (
            f" Too large for the conversation: the first {shown} characters of "
            f"the output text follow. {_READ_BACK}"
        )
        body = text[:shown]
        return f"{head}{said}" + (f"\n\n{body}" if body else "")

    if text_size(render(0)) > budget:
        raise ValueError(
            f"a `messages.tool_result.bytes` window of {budget} cannot hold the "
            f"window's own address ({text_size(render(0))} bytes), so the "
            f"output could not be read back — raise it"
        )
    # A byte budget bounds the character count too (every character is at least
    # one byte), so `budget` is a safe upper bound for the search; every probe
    # is a slice of the head, never the whole output.
    low, high = 0, min(total_chars, budget)
    while low < high:
        middle = (low + high + 1) // 2
        if text_size(render(middle)) <= budget:
            low = middle
        else:
            high = middle - 1
    return render(low)


def head_tail(*, call: str, text: str, where: str, size: int, budget: int) -> str:
    """The head and the tail of one output, with the path of the whole.

    The same window as `window`, split between the two ends: the largest prefix
    and the largest suffix whose UTF-8 bytes fit, each in half of what the
    address leaves, with a bracketed line in the middle saying how many
    characters were omitted.  The head and the tail are the output's own words
    — exact slices, nothing rewritten — and the sentence names both lengths, so
    the tail's character offset is `total - tail`.  The tail is capped at the
    characters the head left, so the two slices never overlap.  The whole
    output is the dump the marker names, as for the head-only fit.

    **Why the address is measured at its widest.**  The sentence states three
    counts whose decimal digits vary with the lengths kept; sizing the address
    at `0/0/total` could undercount when `head` and `tail` both gain a digit.
    So the overhead is measured with every count at `total_chars`'s digit
    width, an upper bound on any answer's address, and the remaining bytes are
    split evenly.  The answer then fits the budget by construction: two slices
    of at most half the room each, plus an address no wider than measured.
    """
    # The same file-units rule `window` states: the announced offsets are the
    # ones `dump_read(mode="char")` and `dump_read(mode="line")` use.
    text = storable(text)
    total_chars = len(text)
    head = _marker(call, size, where)

    def render(head_chars: int, tail_chars: int) -> str:
        omitted = total_chars - head_chars - tail_chars
        said = (
            f" Too large for the conversation: the first {head_chars} "
            f"characters and the last {tail_chars} characters of the output "
            f"text follow, with {omitted} characters omitted in the middle. "
            f"{_READ_BACK}"
        )
        tail = text[total_chars - tail_chars :] if tail_chars else ""
        return (
            f"{head}{said}\n\n"
            f"{text[:head_chars]}\n"
            f"[... {omitted} characters omitted ...]\n"
            f"{tail}"
        )

    # The widest decimal any of the three counts can take: each is at most
    # `total_chars`, so no answer's address exceeds this frame.
    widest = 10 ** len(str(total_chars)) - 1
    frame = (
        f"{head}"
        f" Too large for the conversation: the first {widest} characters and "
        f"the last {widest} characters of the output text follow, with "
        f"{widest} characters omitted in the middle. {_READ_BACK}\n\n\n"
        f"[... {widest} characters omitted ...]\n"
    )
    room = budget - text_size(frame)
    if room < 0:
        raise ValueError(
            f"a `messages.tool_result.bytes` window of {budget} cannot hold the "
            f"window's own address ({text_size(frame)} bytes), so the output "
            f"could not be read back — raise it"
        )
    share = room // 2

    def longest(*, from_end: bool, chars: int) -> int:
        # Every character is at least one UTF-8 byte, so `share` is a safe
        # character bound and every probe slices at most `share` characters of
        # the end being fitted — never the whole output.  *chars* caps the
        # slice further so the two ends can never overlap.
        low, high = 0, min(chars, share)
        while low < high:
            middle = (low + high + 1) // 2
            piece = text[total_chars - middle :] if from_end else text[:middle]
            if text_size(piece) <= share:
                low = middle
            else:
                high = middle - 1
        return low

    head_chars = longest(from_end=False, chars=total_chars)
    tail_chars = longest(from_end=True, chars=total_chars - head_chars)
    return render(head_chars, tail_chars)
