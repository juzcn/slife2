"""The words of every line the harness says to the person watching.

A transcript holds three kinds of line — what the person said, what the model
said, and what the *harness* did — and the third is the one nothing in the
conversation itself accounts for: history came back when the window opened, the
decision model kept some turns and went to the log for others, a turn was
cancelled, a peer came online or went away.  This is the one place their words
are written, so a reader who has learned `[restored 3 turns]` meets the same
shape everywhere and a producer cannot quietly invent a fourth spelling.

**The brackets are not here, and that is the point.**  `ChatView.add_note`
applies them, so the shape is a property of the widget rather than a convention
every caller has to remember — a line that skipped them would be a line nobody
could tell was the harness's.  What this module owns is the words *inside* them.

**Who a channel saw arrive is the producer's; how an arrival is spelled is not.**
`⚡ jill online` comes from the peer's name, which only the mesh that saw the card
has — and `⚡ wechat online`, which is the same sentence about a *link* rather
than a peer.  Both go through the two functions below, so a channel cannot
announce itself in a vocabulary of its own: what it supplies is the name.

**And the words are the interface's, so they are the language's.**  Every line
here goes through `t()` (`slife2.libs.harness.i18n`), which is why a Chinese
window reads `[已恢复 3 轮]` where an English one reads `[restored 3 turns]`.
That the two arrival lines are written by *daemons* rather than by the window is
a wrinkle worth knowing: a plugin composes its note in its own process, so
`--lang` — a flag on the window's own command line — does not reach it, and a
daemon follows the OS locale where a window follows the flag (`SDD` §10.4).

**This module is a library's rather than the window's**, because a plugin that
composes one of these lines must not import the terminal package to do it: a
headless daemon has no display, and a plugin depending on the window inverts the
layering.  The window imports it like any other reader.
"""

from __future__ import annotations

import json

from slife2.libs.harness.glyphs import GLYPHS
from slife2.libs.harness.i18n import t

#: The two glyphs every arrival and departure wears, named here because two
#: channels write these lines (`slife2.plugins.a2a.mesh`, `slife2.plugins.wechat.server`) and a glyph
#: spelled twice is a glyph that drifts once.
ARRIVED = "⚡"
GONE = GLYPHS["failed"]
POST = GLYPHS["post"]


def as_turns(count: int) -> str:
    """`3 turns`, or `1 turn` — the phrase the counting notes are written in.

    Shared rather than spelled twice: the restored-history note and the
    decision model's note are the same kind of line, and a reader who has learned
    to read one should not meet `1 turns` in the other.

    **The choice between the two spellings is made here**, in the one place that
    has the count: the table has no plural machinery and neither should it
    (`slife2.libs.harness.i18n`), and a language whose noun does not inflect gives both
    keys the same value.
    """
    return t("turn_one", n=count) if count == 1 else t("turn_many", n=count)


def restored(count: int) -> str:
    """The history a window drew when it opened."""
    return t("restored", turns=as_turns(count))


def unloaded(answer: str) -> str:
    """The trim's answer as a person's line: what left the model's list.

    **The tool answers the model with five lists, one verdict per name**, and
    that object is what its pair carries (`slife2.clients.toolclient`).  A
    person reading a transcript needs the names, not the keys — so the five
    lists become one sentence here, the one place the object is for a reader
    rather than for a model.  The names keep their lists' order and verdict.

    **An answer this does not recognise is shown as it came.**  A partial or
    foreign object is not "nothing moved"; that reading is the failure Appendix
    C names.  Every list is required before anything is said.
    """
    try:
        found = json.loads(answer)
    except (json.JSONDecodeError, TypeError):
        return answer
    if not isinstance(found, dict):
        return answer
    labels = (
        ("unloaded", "trim_unloaded"),
        ("refused", "trim_refused"),
        ("no_load_state", "trim_no_load_state"),
        ("unknown", "trim_unknown"),
        ("not_loaded", "trim_not_loaded"),
    )
    parts: list[str] = []
    for key, label in labels:
        names = found.get(key)
        if not isinstance(names, list):
            return answer
        if names:
            parts.append(t(label, names=", ".join(str(name) for name in names)))
    return "; ".join(parts) if parts else t("trim_nothing")


def interrupted() -> str:
    """A turn the person stopped."""
    return t("interrupted")


def turn_failed(error: str) -> str:
    """A turn that could not go on, and what stopped it.

    The restored transcript's half of the harness's `[TURN-FAILED:…]` message:
    the record stores the marker, and a screen shows the sentence inside it —
    the reason is the harness's own and is quoted rather than restated.
    """
    return t("turn_failed", error=error)


def turn_interrupted(reason: str) -> str:
    """A turn that was cut short before its answer, and why.

    The restored transcript's half of the harness's `[TURN-INTERRUPTED:…]`
    message — the same rule as `turn_failed`: the stored marker is the record,
    and the screen shows its reason in the harness's own line.
    """
    return t("turn_interrupted", reason=reason)


def not_on_the_mesh(reason: str) -> str:
    """The window could not put its agent on the A2A mesh, and why.

    The failure is the *window's* line rather than the mesh's — a mesh that
    refused to admit an agent has no way to say so to that agent's window, and a
    window that waited for one would report a successful join as a silence.

    The reason is the transport's own sentence and is quoted rather than
    restated, so it stays in the language the library wrote it in.
    """
    return f"{GONE} {t('not_on_the_mesh', reason=reason)}"


def degraded(effect: str, reason: str) -> str:
    """A fallback fired: what the person can no longer count on, and why.

    **The words are the interface's**, like every line here: the effect is a
    sentence the caller owns ("scheduled tasks are not firing"), and the reason
    is the cause plus the repair.  It is drawn once per condition
    (`slife2.libs.harness.degrade`), because a persistent degrade is one fact and
    not one line per poll.
    """
    return t("degraded", effect=effect, reason=reason)


def online(name: str) -> str:
    """`⚡ jill online` — a peer, or a channel's link, is up.

    `name` is whatever arrived: a peer's agent name (`slife2.plugins.a2a.mesh`) or the
    channel whose link came up (`slife2.plugins.wechat.server`, which says `wechat`).  One
    sentence for both, because to the person reading a transcript they are the
    same news — something this conversation can now reach.
    """
    return f"{ARRIVED} {t('online', name=name)}"


def offline(name: str) -> str:
    """`✗ jill offline` — and nothing reaches this conversation any more."""
    return f"{GONE} {t('offline', name=name)}"


def post(name: str, post: str) -> str:
    """`⚑ jill takes the post coder`, or `⚑ jill leaves its post`.

    **A peer's role change is news to its peers**, because an approval names a
    post and the roster is how the name becomes an agent.  The post is empty
    when the peer clocked off; the line says that without naming the one it
    left, because the roster no longer does either.
    """
    if post:
        return f"{POST} {t('post_taken', name=name, post=post)}"
    return f"{POST} {t('post_left', name=name)}"
