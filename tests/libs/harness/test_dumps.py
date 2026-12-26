"""The head of a tool result that does not fit, and the address of its file.

Everything here is a pure function, which is the point of the split — the
cabinet writes the file, both servers call this, and what is under test is
what a conversation carries in place of the whole output.  The bound is a UTF-8
byte count, not a token count: the context rebuild is where tokens are spent.
"""

from __future__ import annotations

import json
import re

import pytest

from slife2.libs.harness import dumps
from slife2.libs.turn.policy import DEFAULT_TOOL_RESULT_BYTES

#: The window the shipped config states.
WINDOW = DEFAULT_TOOL_RESULT_BYTES

#: The smallest budget the config allows, so the address and a readable head
#: both have to fit inside it.
BUDGET = 2_048

#: The path the cabinet answers with: relative to the agent's data directory.
WHERE = "agents/jack/cabinet/dumps/call_0123456789abcdef0123456789abcdef.md"


def body(lines: int = 3000) -> str:
    return "\n".join(
        f"line {number} of a tool output" for number in range(1, lines + 1)
    )


def marker(answer: str) -> dict:
    """The marker's payload, as a model reads it."""
    started = answer.index(dumps.MARKER) + len(dumps.MARKER)
    ended = answer.index(dumps.MARKER_END, started)
    return json.loads(answer[started:ended])


def test_a_window_names_the_call_the_size_and_the_path() -> None:
    """The marker is the address, and it carries the file path the agent opens.

    **No counts.**  The size is the file's, read by the cabinet without looking
    at the text; a character or line count would be work the reader can do if
    and when it is asked for.
    """
    text = body()

    answer = dumps.window(
        call="call_abc", text=text, where=WHERE, size=len(text) + 1, budget=WINDOW
    )

    payload = marker(answer)
    assert payload == {"call": "call_abc", "bytes": len(text) + 1, "file": WHERE}
    assert "dump_read" in answer and "dump_grep" in answer
    assert str(len(text) + 1) in answer, "the file's size is shown"


def test_the_head_is_the_outputs_own_words_from_the_start() -> None:
    """Nothing is rewritten: the head is a prefix of what the tool returned."""
    text = body()

    answer = dumps.window(
        call="c", text=text, where=WHERE, size=len(text) + 1, budget=WINDOW
    )
    head = answer.split("\n\n", 1)[1]

    assert text.startswith(head)
    assert head, "a head is what tells a model what kind of output this is"


def test_the_sentence_says_exactly_how_much_was_shown() -> None:
    """The head length is the character offset the next read continues from."""
    text = body()

    answer = dumps.window(
        call="c", text=text, where=WHERE, size=len(text) + 1, budget=WINDOW
    )
    head = answer.split("\n\n", 1)[1]

    assert f"the first {len(head)} characters of the output text follow" in answer


def test_a_window_never_exceeds_its_budget() -> None:
    """**The property the arrangement rests on**, address and sentence included."""
    text = body()
    for budget in (BUDGET, 4000, 16_000):
        answer = dumps.window(
            call="call_abc", text=text, where=WHERE, size=len(text) + 1, budget=budget
        )

        assert dumps.text_size(answer) <= budget, budget


def test_the_address_gives_way_last() -> None:
    """**A state that cannot be read back must fail, not look like success.**

    The marker names the file the rest is in; a window cut before the end of the
    marker is a conversation that has given up the bound and broken the address.
    """
    for budget in (1, 5, 15, 50):
        with pytest.raises(ValueError, match="address"):
            dumps.window(
                call="call_abc123", text=body(), where=WHERE, size=1, budget=budget
            )


def test_a_single_line_longer_than_the_window_still_gets_a_head() -> None:
    """The head is a character prefix, so a file with no useful lines is still
    identified — and char mode can read the rest from where it stopped."""
    text = "x" * 60_000

    answer = dumps.window(
        call="c", text=text, where=WHERE, size=len(text) + 1, budget=BUDGET
    )

    head = answer.split("\n\n", 1)[1]
    assert head == "x" * len(head)
    assert len(head) > 0
    assert dumps.text_size(answer) <= BUDGET


def test_a_huge_output_is_not_sliced_in_half_to_find_a_small_head() -> None:
    """**The search starts from the budget, not the output's size.**

    A byte budget bounds the character count too, so the first probe is at most
    `budget` characters; a multi-megabyte output is never copied to find the few
    thousand characters that fit.
    """

    class CountingText(str):
        deepest = 0

        def __getitem__(self, item):
            if isinstance(item, slice) and item.stop is not None:
                type(self).deepest = max(type(self).deepest, item.stop)
            return super().__getitem__(item)

    text = CountingText("x" * 1_000_000)

    answer = dumps.window(
        call="c", text=text, where=WHERE, size=1_000_001, budget=BUDGET
    )

    assert answer
    assert CountingText.deepest <= BUDGET, (
        f"the search sliced {CountingText.deepest} characters of a 1,000,000-"
        f"character output; it should never need more than the budget"
    )


def _head_tail_parts(answer: str) -> tuple[str, str, int]:
    """The kept head, kept tail and omitted count of a `head_tail` answer."""
    body = answer.split("\n\n", 1)[1]
    found = re.search(r"\n\[\.\.\. (\d+) characters omitted \.\.\.\]\n", body)
    assert found is not None, "the middle names how many characters were omitted"
    return body[: found.start()], body[found.end() :], int(found.group(1))


def test_head_tail_keeps_both_ends_and_names_the_gap() -> None:
    """The tail is the output's own end, the head its own start, and the
    sentence names both lengths and the omitted middle."""
    text = body()

    answer = dumps.head_tail(
        call="call_abc", text=text, where=WHERE, size=len(text) + 1, budget=WINDOW
    )

    assert marker(answer) == {"call": "call_abc", "bytes": len(text) + 1, "file": WHERE}
    assert "dump_read" in answer and "dump_grep" in answer
    head, tail, omitted = _head_tail_parts(answer)
    assert head and tail
    assert text.startswith(head), "the head is the output's own first characters"
    assert text.endswith(tail), "the tail is the output's own last characters"
    assert omitted == len(text) - len(head) - len(tail) > 0
    assert (
        f"the first {len(head)} characters and the last {len(tail)} characters "
        f"of the output text follow, with {omitted} characters omitted in the "
        "middle" in answer
    )
    assert f"[... {omitted} characters omitted ...]" in answer


def test_a_head_tail_window_never_exceeds_its_budget() -> None:
    """**The property the arrangement rests on**, address and gap line included."""
    text = body()
    for budget in (BUDGET, 4000, 16_000):
        answer = dumps.head_tail(
            call="call_abc", text=text, where=WHERE, size=len(text) + 1, budget=budget
        )

        assert dumps.text_size(answer) <= budget, budget


def test_a_head_tail_window_counts_utf8_bytes() -> None:
    """A CJK character is three bytes: both ends still stay inside the budget."""
    text = "测试文本一行\n" * 3000

    answer = dumps.head_tail(
        call="c", text=text, where=WHERE, size=len(text) + 1, budget=BUDGET
    )

    head, tail, omitted = _head_tail_parts(answer)
    assert text.startswith(head) and text.endswith(tail)
    assert omitted == len(text) - len(head) - len(tail) > 0
    assert dumps.text_size(answer) <= BUDGET


def test_a_head_tail_window_never_overlaps_even_near_the_budget() -> None:
    """The two ends cannot cover the whole output: a budget smaller than the
    output always leaves an omitted middle, even one byte over the bound."""
    text = "测" * 683  # 2049 UTF-8 bytes: one byte past BUDGET
    assert dumps.text_size(text) == BUDGET + 1

    answer = dumps.head_tail(
        call="c", text=text, where=WHERE, size=len(text) + 1, budget=BUDGET
    )

    head, tail, omitted = _head_tail_parts(answer)
    assert text.startswith(head) and text.endswith(tail)
    assert len(head) + len(tail) < len(text)
    assert omitted == len(text) - len(head) - len(tail) > 0
    assert dumps.text_size(answer) <= BUDGET


def test_a_head_tail_address_gives_way_last() -> None:
    """A budget too small for the address fails instead of breaking it."""
    for budget in (1, 5, 15, 50):
        with pytest.raises(ValueError, match="address"):
            dumps.head_tail(
                call="call_abc123", text=body(), where=WHERE, size=1, budget=budget
            )


def test_a_huge_output_gets_a_head_and_tail_within_the_budget() -> None:
    """A one-line, megabyte output still keeps both ends under a small window."""
    text = "x" * 1_000_000

    answer = dumps.head_tail(
        call="c", text=text, where=WHERE, size=1_000_001, budget=BUDGET
    )

    head, tail, omitted = _head_tail_parts(answer)
    assert head == "x" * len(head) and len(head) > 0
    assert tail == "x" * len(tail) and len(tail) > 0
    assert omitted == len(text) - len(head) - len(tail)
    assert dumps.text_size(answer) <= BUDGET
