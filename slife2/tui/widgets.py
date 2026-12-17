"""The widgets the TUI is made of.

The design is a low-chrome dark transcript, borderless messages marked by a
bold amber prefix, tool calls as collapsible bordered panels, and a single dim
status row.  What follows is what is load-bearing about it, because most of
these choices look arbitrary until you change one.

**Nothing the model produces is parsed as markup.**  Every string that came from
a model, a tool or a user goes through `Text(...)`, which does not interpret
`[bold]`-style tags.  Rich's markup would raise on a stray `[` — and model output
is full of them — so the distinction between "our label" and "their text" is
kept by construction rather than by escaping.

**Text is styled in pieces, not by string templates.**  A prefix is a separate
stylable span rather than part of a format string, which is why slife's messages
can carry a coloured `You>` and slife2's can too, without either of them
inventing an escaping scheme.

**Following the tail is decided where a scroll is ASKED FOR**, not from the
offset — see :meth:`ChatView._scroll_to`.  Textual re-clamps `scroll_y` by
itself whenever a size change leaves it past the end, and reading that
correction as intent re-arms following under a reader who is up in the history:
the next streamed token then pulls the page out from under them.

**And it is re-armed when the content's height changes** — see
:meth:`ChatView._size_updated`.  The end of the content is settled a frame after
the text that moved it, so the follow a burst of deltas asks for is aimed at a
height that is already out of date by the time it lands.

**The agent's `name>` is painted only where there is text under it.**  A block
is opened by whatever has something to put in it — the first delta, a resumed
stream after a tool panel, the final answer — so a signature painted
unconditionally leaves a bare `slife2>` row in the transcript for every
iteration that has only reasoning to show.  The message is signed, not the
widget.
"""

from __future__ import annotations

import asyncio
import logging
import sys
from collections.abc import Collection, Sequence
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal, TypeVar

from rich.text import Text
from textual import events
from textual.binding import Binding
from textual.containers import VerticalScroll
from textual.geometry import Size
from textual.message import Message as TextualMessage
from textual.widget import Widget
from textual.widgets import Static, TextArea

from slife2.clients.toolclient import ServerCounts, ToolCounts
from slife2.libs.harness.async_tasks import CHANNEL as ASYNC_TOOL_CHANNEL
from slife2.libs.harness.async_tasks import MARKER_PREFIX as ASYNC_CALL_MARKER
from slife2.libs.harness.i18n import t
from slife2.libs.harness.markers import strip as strip_marker

# Imported, never re-spelled.  The names are `slife2.libs.plugin.vocabulary`'s,
# which is where a writer and a reader meet without the reader loading a server;
# a prefix typed a second time here is a copy that drifts — into printing the raw
# marker at somebody, which is the failure these imports exist to prevent.
# Taking one off is `slife2.libs.harness.markers.strip`, which is the *shape*
# rather than any one name, so a third channel is a line here and nothing at all
# in that module.
from slife2.libs.host.config import LOCAL, LOCAL_AGENT, REMOTE
from slife2.libs.plugin.vocabulary import (
    AGENT_TASK_CHANNEL as ASYNC_TASK_CHANNEL,
)
from slife2.libs.plugin.vocabulary import (
    AGENT_TASK_MARKER as ASYNC_TASK_MARKER,
)
from slife2.libs.plugin.vocabulary import (
    WECHAT_CHANNEL,
    WECHAT_MARKER,
    WINDOW_CHANNEL,
)
from slife2.libs.turn import plan
from slife2.libs.turn.context import context_usage
from slife2.libs.turn.events import ToolCallFinished, ToolCallStarted
from slife2.tui.theme import GLYPHS, PALETTE

logger = logging.getLogger(__name__)

#: Every marker this window knows how to take back off, handed to `strip_marker`
#: together.  A marker that is not in here is one this window does not know
#: about, and an unknown marker is left alone rather than guessed at — which is
#: what makes adding a channel a line in this list.
MARKERS: tuple[str, ...] = (
    WECHAT_MARKER,
    ASYNC_TASK_MARKER,
    ASYNC_CALL_MARKER,
    REMOTE.marker,
    # **The local network's, which is a second envelope and not a second name
    # for the remote one.**  The one the *config* owns (`LOCAL.marker`,
    # `[Subagent:`) is not among the vocabulary's constants, and missing it draws a
    # subagent's handed-over answer with its raw envelope in front of it — the
    # exact failure the imports above exist to prevent: `channel_prefix` already
    # knows this channel and gives it `Subagent(jill)>`.
    LOCAL.marker,
    # And the same network's other speaker: a message the agent sends to one of
    # its subagents wears `[Agent:` (`slife2.libs.host.config.LOCAL_AGENT`).
    # Two markers because the *sender's* kind decides the word; one list
    # because this window strips every envelope it knows.
    LOCAL_AGENT.marker,
    # **The group envelopes are their own pair**, and they are *not* the
    # sender's word: every group message on the remote network wears
    # `[PeerAgentGroup:` and every one on the local network `[SubagentGroup:`,
    # whether the sender is the maker or a sibling.  `LOCAL_AGENT` inherits the
    # local group marker through `dataclasses.replace`, so two entries cover
    # both speakers.
    REMOTE.group_marker,
    LOCAL.group_marker,
)

#: So `_add` can hand back the widget type it was given.
WidgetT = TypeVar("WidgetT", bound=Static)

#: How much of a tool's primary argument the header row shows.  The point of
#: the row is to be readable at a glance, so it is a glance's worth.
PRIMARY_ARG_CHARS = 72

#: How much of an approval request's arguments the row shows, and how many of
#: them.  A glance's worth, as the tool panel's own `PRIMARY_ARG_CHARS` is: the
#: question is "may this run", and a call whose arguments run to a page cannot be
#: answered from a page anyway.
APPROVAL_ARG_CHARS = 120
APPROVAL_ARG_LINES = 6

#: How much reasoning an expanded thinking block shows.  Reasoning runs long —
#: it is the model talking to itself — and past a few hundred characters nobody
#: is reading it, they are skimming for the shape of it.
THINKING_PREVIEW_CHARS = 500


def is_own_channel(channel: str) -> bool:
    """Whether a turn came in on this window's own channel.

    **The one predicate for "these are the person's words", asked by both things
    the screen does with a channel**, because a second answer to that question
    disagrees somewhere nobody can see which is right: the bubble
    (:func:`channel_prefix`) and the marker that comes back off the text
    (:meth:`ChatView.add_user`) are the same claim about the same turn.  Spelled
    as `channel in ("", WINDOW_CHANNEL)` and `channel != WINDOW_CHANNEL`, an
    *absent* channel is the person's own to the prefix and somebody else's to
    the strip — and a row can be absent-channel for real: it is what every turn
    stored before the column existed reads as (`DEFAULT ''`), and what
    `Client.run_turn` sends when its caller names none, so the disagreement eats
    the front of a person's own message the moment it begins with a marker.

    Absent is this window's own, and that is deliberate rather than a default:
    the only rows without a channel are rows this window wrote or ran, so there
    is nobody else the bubble could belong to.
    """
    return channel in ("", WINDOW_CHANNEL)


def _group_bubble(bubble: str, channel: str) -> str:
    """`PeerAgentGroup(alice@builders)> ` from a group channel.

    The channel is ``<group_channel>:<group>:<sender>``.  A group name is
    validated to exclude ``:``, so the first colon after the channel is the
    group's end; the sender is everything after it, colon and all, because a
    member's name is not this parser's to rewrite.
    """
    rest = channel.split(":", 1)[1]
    group, _, sender = rest.partition(":")
    if not sender:
        return f"{bubble}({group})> "
    return f"{bubble}({sender}@{group})> "


def task_bubble(name: str) -> str:
    """What an agent task's words wear: `AsyncTask(name)`.

    **One spelling for two readers**: the window's channel prefix and the watch
    screen's assistant signature both name the task that produced the words.
    A second spelling here would make one task read as two.
    """
    return f"AsyncTask({name})"


def channel_prefix(channel: str) -> str:
    """What a turn's channel is called on screen.

    **One function, and every reader of a channel asks it** — the live prompt and
    the rebuild both go through :meth:`ChatView.add_user`: a prefix decided in
    two places is two answers to "who said this", and the disagreement surfaces
    on the screen, where nobody can tell which one is wrong.  Which channels
    are the person's own is :func:`is_own_channel`, asked here rather than
    spelled again.

    `tui` is this window, so its turns are the person's own and read `You> `.
    An absent channel is read the same way: it is this window's own
    (`is_own_channel`).

    Anything else is a name that already exists in the conversation — the key a
    plugin runs under, or a worker's — and it is shown as itself.  `wechat` keeps
    its own spelling of its bubble rather than the key's (`Wechat> `): a
    conversation that reads the same everywhere is one less thing to relearn,
    and the footnote beside the message still carries the key it really came in
    on.
    """
    if is_own_channel(channel):
        return "You> "
    if channel == WECHAT_CHANNEL:
        return "Wechat> "
    if channel.startswith(f"{ASYNC_TASK_CHANNEL}:"):
        # An agent task's answer, wearing the name of the task that produced it.
        # The name is in the channel because a hand-over carries the channel and
        # the words and nothing else (`slife2.plugins.agent_task.server`), and the bubble
        # is deliberately *not* the key spelled again: `agent-task:research` is
        # an address, and what a person is being told is who answered.
        return f"{task_bubble(channel.split(':', 1)[1])}> "
    if channel.startswith(f"{ASYNC_TOOL_CHANNEL}:"):
        # A background tool call of this conversation's own — the other half of
        # the pair above, and named the same way: the tool is what a person
        # needs, since several calls can be in the background at once
        # (`slife2.libs.harness.async_tasks.channel_for`).
        return f"AsyncTool({channel.split(':', 1)[1]})> "
    if channel.startswith(f"{REMOTE.group_channel}:"):
        # A group on the peer network.  The bubble names the sender *and* the
        # group, because a group turn's channel is the only place either can be
        # recovered: the marker is stripped before drawing, and the words alone
        # do not say who in the group spoke.
        return _group_bubble(REMOTE.group_bubble, channel)
    if channel.startswith(f"{LOCAL.group_channel}:"):
        # A group on the local network.  The sender is `@`-named inside the
        # word the *network* owns: a maker and a sibling both speak here, and
        # the group vocabulary deliberately does not tell them apart
        # (`slife2.libs.host.config.LOCAL.group_bubble`).
        return _group_bubble(LOCAL.group_bubble, channel)
    if channel.startswith(f"{REMOTE.channel}:"):
        # A peer agent.  The name is in the channel because a hand-over carries
        # the channel and the words and nothing else — the marker beside the
        # message is taken back off (it is what a *reply* needs, which nothing a
        # person reads can act on), and the footnote still carries the key it
        # really came in on.
        #
        return f"PeerAgent({channel.split(':', 1)[1]})> "
    if channel.startswith(f"{LOCAL.channel}:"):
        # A subagent speaking — to its maker, or to a sibling.  **The word is
        # the sender's, not the window's**: the same local network has two
        # speakers, and `agent:<name>` below is the other one.  A subagent's
        # conversation can be entered by its maker and by a sibling, and the
        # model has to be able to tell whose instruction it is answering
        # (`slife2.libs.host.config.LOCAL`).
        return f"{LOCAL.bubble}({channel.split(':', 1)[1]})> "
    if channel.startswith(f"{LOCAL_AGENT.channel}:"):
        # The agent that made this subagent, speaking into the subagent's own
        # conversation — drawn on the watch screen, and stored in the turn row
        # so a rebuilt one says the same.  `Agent(name)` rather than
        # `Subagent(name)`: a person watching sees who spoke, and the model
        # that read the message sees the same word in its envelope
        # (`slife2.libs.host.config.LOCAL_AGENT`).
        return f"{LOCAL_AGENT.bubble}({channel.split(':', 1)[1]})> "
    # Every other channel is a name that already exists in the conversation, and
    # it is shown as it is rather than guessed at, since a guess here would be
    # this window inventing a speaker (SDD §9.3).
    return f"{channel}> "


def _timestamp(when: datetime | str | None = None) -> str:
    """`HH:MM`, or a longer form once the day is no longer today; `""` for none.

    Accepts the ISO-8601 string a turn records its own time as, so a restored
    message can carry the moment it was sent rather than the moment the window
    was opened — which is the whole difference between a transcript that reads
    as a conversation and one that reads as a wall of text stamped now.

    **A stored moment that will not parse is no moment, not this one.**  The
    `now` a caller gets for an *absent* moment is the live path's — a message
    that is arriving has no other moment to carry — and a damaged record must
    not fall into it, or yesterday's turns wear the moment the window opened
    (SDD §5.5: a window that stamped everything now "would render every
    restored conversation as one undivided block stamped now").  A string that
    is not a moment answers `""`, which `add_user` draws as no stamp at all.
    """
    if isinstance(when, str):
        try:
            when = datetime.fromisoformat(when)
        except ValueError:
            return ""
    now = datetime.now()
    moment = when or now
    if moment.date() == now.date():
        return moment.strftime("%H:%M")
    if moment.year == now.year:
        return moment.strftime("%m-%d %H:%M")
    return moment.strftime("%Y-%m-%d %H:%M")


def _duration(ms: int) -> str:
    """How long a tool took, in the unit a person reads it in.

    `ms` under a second and seconds above it, because the number that matters
    changes with the magnitude: 800ms is a fact worth having, 12.4s is, and
    12,400ms is the same fact spelled in a way nobody converts in their head.
    """
    if ms < 1000:
        return f"{ms}ms"
    return f"{ms / 1000:.1f}s"


def plain(text: str, style: str = "") -> Text:
    """Model, tool or user text as a renderable it cannot style itself with."""
    return Text(text, style=style)


def content_text(content: object) -> str:
    """A rendered widget's content as the plain string it shows.

    `Static.content` is whatever `update` was handed: a `Text`, a `Content`
    (which is a `Text` too), or a bare string.  Four readers want the same string
    out of it — the three widgets' own `plain_text` and the transcript's, for
    every class it does not know by name — and the fourth copy is the one that
    gets forgotten: a new widget class whose `plain_text` was written by hand is
    the one that quietly stops appearing in what tests read.

    `str(content)` rather than a cast for the last case, because a plain string
    is already the answer and repr-ing a `Text` would put its markup on screen.
    """
    if isinstance(content, Text):
        return content.plain
    return str(content)


async def redirect_printable(widget: Widget, event: events.Key) -> bool:
    """Forward a printable key to the prompt; `True` when it was taken.

    The transcript's widgets are focusable — that is what gives a message Enter
    and Space to unfold its reasoning, and a tool panel the same to open — but a
    click lands focus on one of them, and after that typing has to reach the
    prompt anyway.  Letters and punctuation are what a person types at; the keys
    those widgets were made focusable for are theirs.
    """
    # Space is the one printable key that is *also* a binding, and the widget's
    # own `_on_key` runs before the binding chain is consulted — so taking it
    # here would type a space into the prompt instead of unfolding the reasoning
    # the message was made focusable for.
    if not event.is_printable or event.key == "space":
        return False
    prompt = widget.screen.query_one_optional(HistoryInput)
    if prompt is None or prompt.has_focus:
        return False
    prompt.focus()
    await prompt._on_key(event)
    event.stop()
    return True


def _primary_argument(arguments: dict) -> str:
    """The first non-empty string argument, for the header row.

    A tool call's arguments are the interesting part of it — "read:
    config.yaml" says something, "read" does not — so the first one is shown
    even though which key it is varies by tool.
    """
    for value in arguments.values():
        if isinstance(value, str) and value.strip():
            return value
    return ""


class ChatView(VerticalScroll):
    """The scrolling transcript.

    Streaming means mutating the trailing block on every delta, which is why
    this holds widgets rather than being a `RichLog`: `RichLog` appends whole
    lines, so writing one line per delta would render a separate block per
    token.
    """

    can_focus = True

    def __init__(self, agent: str = "") -> None:
        super().__init__()
        #: Used to sign the assistant's messages, so a conversation reads
        #: `You> ...` / `jack> ...` rather than only marking one side of it.
        self._agent = agent
        self._streaming: AssistantMessage | None = None
        self._streaming_text = ""
        #: The part of the answer already drawn in blocks a note closed
        #: mid-stream.  A note lands between two pieces of a streaming answer,
        #: so the authoritative `finish_assistant` text is written as its suffix
        #: — writing it whole drew the prefix a second time.  **Bounded to the
        #: model call in flight**: the answer is the *last* call's text
        #: (`slife2.libs.turn.loop.TurnResult`), so what an earlier iteration
        #: streamed is not a prefix of it — `add_tool_start` and a note that
        #: marks a new call close an iteration and start this account over.
        self._turn_drawn = ""
        #: What this turn's bill turned out to be, held until there is a block to
        #: print it under.  `set_usage` is called by `TurnFinished`, which arrives
        #: *before* the turn's answer does, so a turn that has streamed no text
        #: yet has nowhere to put the number — see :meth:`set_usage`.
        self._pending_usage = 0
        self._turn_open = False
        #: Tool panels by call id, for a result that is still coming.  **Scoped
        #: to the turn in progress** — :meth:`add_user` clears it as a turn opens
        #: — because a call id is only unique within its turn: keeping every id a
        #: window has ever drawn grows without bound (a day of agent work is
        #: thousands of widget handles) and lets a later turn's result for a
        #: reused id complete the previous turn's panel.
        self._tools: dict[str, ToolCallWidget] = {}
        #: Whether the view is pinned to the bottom.  Cleared when the user
        #: scrolls up, so streaming does not yank the page out from under
        #: someone reading back.
        self._at_tail = True
        #: Whether mounting a widget follows the tail.  On for a live turn;
        #: restore turns it off, mounts the whole history and scrolls exactly
        #: once at the end — a scroll per widget is what makes a rebuild jitter.
        self._autoscroll = True
        #: The widget that opened the live turn being drawn (`add_user`'s
        #: bubble), so a live-mode redraw replaces the history above it without
        #: touching the running turn's streaming block and tool panels.
        self._live_anchor: Widget | None = None
        #: Set when a live turn starts; the next widget `_add` mounts is its
        #: anchor.
        self._awaiting_anchor = False
        #: Where a history redraw mounts its widgets — before the live turn's
        #: anchor, or the end of the transcript when no turn is running.
        self._insert_before: Widget | None = None
        #: The widgets a history redraw mounted — the live view's history — so a
        #: later redraw replaces only them, and classic mode can hide them.
        self._live_widgets: set[Widget] = set()
        #: Widgets mounted while a history redraw is drawing.
        self._recording_live = False
        #: Widgets hidden because they belong to the view not on screen: classic
        #: history while live is showing, live history while classic is.  They
        #: stay mounted, so toggling modes is a visibility swap rather than a
        #: re-read of history the classic view no longer has on the server.
        self._inactive: set[Widget] = set()
        #: The live-view ids (`{turn_id}.{index}`, `cur.{index}`) each message
        #: widget belongs to.
        self._mids: dict[Widget, set[str]] = {}
        #: The ids a compaction has hidden from the model's view.
        self._hidden: set[str] = set()
        #: Assistant blocks streamed since the last tool boundary, waiting for
        #: the call's start event to name the message they belong to.
        self._pending_text: list[Widget] = []

    # --- following the tail --------------------------------------------------

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Repaint at the new offset — and deliberately nothing else.

        This overrides `Widget.watch_scroll_y`, which is what repaints the
        widget at the new offset: dropping the delegation leaves the reader
        scrolling an image that never moved.

        Following is **not** decided here, and that is the whole point of the
        method being this short.  Textual re-clamps `scroll_y` whenever a size
        change leaves it past the end, and that assignment arrives through this
        watcher exactly like a keypress does; the offset is not the reader's
        alone.  The decision is made where the request is made; see
        :meth:`_scroll_to`.
        """
        super().watch_scroll_y(old_value, new_value)

    def _scroll_to(self, x=None, y=None, **kwargs) -> bool:
        """Following is decided here, from the REQUEST — the one place.

        Every scroll Textual can make funnels through this method: the arrow
        keys, PageUp/PageDown, Home/End, the wheel, the scrollbar, and our own
        `scroll_end`.  So one comparison covers every mover, including one added
        later — which is what a per-method override could never promise, since
        each new way to move the view would have to remember to state the
        intent, and the one that forgot would re-arm following under the
        reader.

        `scroll_target_y` is the clamped request — the value the offset will
        land on — so aiming at or past the end means "follow from here" and
        anything else means the reader is reading history.  A move nothing
        requested never reaches this method, which is the point.

        *x* is the horizontal half of the framework signature: this widget
        scrolls one axis, and a request without a *y* says nothing about
        following.
        """
        result = super()._scroll_to(x, y, **kwargs)
        if y is not None:
            self._at_tail = self.scroll_target_y >= self.max_scroll_y
        return result

    def _size_updated(
        self,
        size: Size,
        virtual_size: Size,
        container_size: Size,
        layout: bool = True,
    ) -> bool:
        """The content grew or shrank: follow it, if the reader is at the tail.

        Following is armed by whatever *changes* the content, but the tail is a
        property of the content's *height*, and the height is settled a frame
        later — in the layout pass this method is part of.  A burst of deltas
        that arrives inside one frame therefore asks to follow the height the
        content had a frame ago; every one of those requests lands short, and
        once the layout has moved past them nothing asks again.  The end of the
        answer then sits below the fold until something else scrolls the view.

        Following on the size is what closes that gap, and it is also the
        cheapest place to do it: this is called on every layout pass, so the
        guard is the change itself rather than the call.
        """
        before = self.virtual_size
        resized = super()._size_updated(size, virtual_size, container_size, layout)
        if self.virtual_size != before:
            self.follow_tail()
        return resized

    def follow_tail(self) -> None:
        """Follow new content, unless following is off or the reader has gone
        back to reading.

        Every streamed token and every mounted widget lands here, so the guards
        have to be here too: without the second, each token scrolls back to the
        end and paging up during a turn is impossible; without the first, a
        rebuild scrolls once per widget.
        """
        if self._autoscroll and self._at_tail:
            self.scroll_end(animate=False)

    def jump_to_tail(self) -> None:
        """Return to the tail and follow from there — the reader's own send.

        The re-arm is stated here as well as by the request, and that is not
        redundant: `scroll_end` makes its request a refresh later, and a token
        streamed inside that window would find following still off.  The intent
        is known now, so it is recorded now.
        """
        self._at_tail = True
        self.scroll_end(animate=False)

    async def _on_key(self, event: events.Key) -> None:
        """Redirect printable keys to the prompt — see `redirect_printable`."""
        if not await redirect_printable(self, event):
            await super()._on_key(event)

    def _mount_widget(self, widget: Widget) -> None:
        """Mount at the end, or before the live turn's anchor during a redraw."""
        if self._insert_before is not None:
            self.mount(widget, before=self._insert_before)
        else:
            self.mount(widget)
        if self._recording_live:
            self._live_widgets.add(widget)

    def _add(
        self, widget: WidgetT, classes: str = "", mids: Sequence[str] = ()
    ) -> WidgetT:
        if classes:
            widget.add_class(classes)
        self._mount_widget(widget)
        self._tag(widget, mids)
        if self._awaiting_anchor:
            self._live_anchor = widget
            self._awaiting_anchor = False
        self.follow_tail()
        return widget

    # --- the live view's message ids -----------------------------------------

    def _tag(self, widget: Widget, mids: Sequence[str]) -> None:
        """Remember the live ids *widget* shows, and hide it if one is hidden."""
        ids = {mid for mid in mids if mid}
        if not ids:
            return
        current = self._mids.setdefault(widget, set())
        current |= ids
        if current & self._hidden:
            widget.display = False

    def _forget(self, widget: Widget) -> None:
        """Drop a widget's id tags when it leaves the transcript."""
        self._mids.pop(widget, None)
        self._live_widgets.discard(widget)
        self._inactive.discard(widget)
        with suppress(ValueError):
            self._pending_text.remove(widget)

    def set_hidden(self, hidden: Collection[str]) -> None:
        """Show the transcript's messages the live view hides, or hide them.

        **One rule for the whole transcript**, historical and live: a widget
        belongs to one or two live ids (a tool panel to its call's assistant
        message and its result message; a harness note to both halves of its
        pair), and it is visible exactly when none of them is hidden.  A
        cleared set shows everything again — a rebuild, a new turn and the
        toggle back to classic all mean the model's view is whole.
        """
        self._hidden = set(hidden)
        for widget, mids in list(self._mids.items()):
            if widget in self._inactive:
                # The other mode's view is parked; the live projection never
                # touches it.
                continue
            widget.display = not bool(mids & self._hidden)

    def show_classic(self) -> None:
        """Switch the transcript back to the classic view.

        **The classic widgets were never removed**, only hidden while live
        redrew the history; the live history widgets go hidden instead.  The
        running turn's widgets are shared and are made whole again — a
        compaction is the model's projection, not a deletion from classic.
        """
        for widget in self._live_widgets:
            self._inactive.add(widget)
            widget.display = False
        for widget in list(self._inactive):
            if widget in self._live_widgets:
                continue
            self._inactive.discard(widget)
            widget.display = True
        self._hidden = set()
        for widget in self._mids:
            if widget in self._inactive:
                continue
            widget.display = True

    def begin_live_turn(self) -> None:
        """Mark the next widget mounted as the live turn's anchor."""
        self._live_anchor = None
        self._awaiting_anchor = True

    def end_live_turn(self) -> None:
        """Forget the live turn's anchor once its events are all drawn."""
        self._live_anchor = None
        self._awaiting_anchor = False

    async def begin_history_redraw(self) -> tuple[Any, ...]:
        """Hide the classic history and replace the live history; return state.

        **The classic transcript stays mounted, hidden.**  Re-reads of the
        model's context know only the selected turns, so removing the classic
        widgets would lose the turns and messages classic mode was showing;
        parking them makes the toggle back to classic a visibility swap.  The
        live history widgets from a previous redraw are replaced.  The caller
        draws the new history and calls `end_history_redraw` with the state.
        """
        anchor = self._live_anchor
        children = list(self.children)
        if anchor is not None and anchor in children:
            cut = children.index(anchor)
        else:
            anchor = None
            cut = len(children)
        state = (
            self._turn_open,
            self._turn_drawn,
            self._streaming,
            self._streaming_text,
            self._tools,
            self._pending_usage,
            self._pending_text,
            self._awaiting_anchor,
        )
        for child in children[:cut]:
            if child in self._live_widgets:
                continue
            self._inactive.add(child)
            child.display = False
        removed = [child for child in children if child in self._live_widgets]
        for child in removed:
            self._forget(child)
        if removed:
            await self.remove_children(removed)
        self._insert_before = anchor
        self._recording_live = True
        self._turn_open = False
        self._turn_drawn = ""
        self._streaming = None
        self._streaming_text = ""
        self._tools = {}
        self._pending_usage = 0
        self._pending_text = []
        self._awaiting_anchor = False
        return state

    def end_history_redraw(self, state: tuple[Any, ...]) -> None:
        """Put the live turn's rendering state back after a history draw."""
        (
            self._turn_open,
            self._turn_drawn,
            self._streaming,
            self._streaming_text,
            self._tools,
            self._pending_usage,
            self._pending_text,
            self._awaiting_anchor,
        ) = state
        self._insert_before = None
        self._recording_live = False

    def _close_block(self) -> None:
        self._streaming = None
        self._streaming_text = ""

    # --- messages ------------------------------------------------------------

    def add_user(
        self,
        text: str,
        moment: datetime | str | None = None,
        footnote: str = "",
        channel: str = WINDOW_CHANNEL,
        mids: Sequence[str] = (),
    ) -> None:
        """`[HH:MM] <channel>> text`, the timestamp dim and the prefix bold amber.

        `moment` is when the message was *sent*, and defaults to now.  Restore
        is the only caller that passes one, and it is what keeps a rebuilt
        transcript honest: a conversation from yesterday that says every line
        arrived at the second the window opened is worse than no timestamps.
        A stored moment that will not parse is drawn as no stamp at all rather
        than as this one (`_timestamp`), so the bracket is only there when there
        is a moment to put in it.

        `footnote` is the turn's id, channel and span, and restore is its only
        caller too — a live message has no turn yet to name.  It is drawn as its
        own span rather than found in the text and restyled, which is what keeps
        this widget free of the escaping rules a marker needs: the text a person
        typed is one piece and the metadata is another, and neither has to be
        parsed back out of a string.

        `channel` is where the turn came in on, and it is asked for here rather
        than passed in as a prefix so that the two things the screen does with it
        cannot come apart: the bubble it wears (`channel_prefix`) and the marker
        it must not show (`strip_marker`).  Both are for a message that arrived
        over *another* channel — what the person typed is `You> ` and is theirs,
        which is also why their own text is never unwrapped.  Which channels are
        the person's own is `is_own_channel`, asked here and by `channel_prefix`
        so the two cannot answer differently.
        """
        self._turn_open = False
        self._turn_drawn = ""
        self._pending_text = []
        self._close_block()
        # **A new turn, so the previous turn's panels are no longer addressable.**
        # This is the one place a turn begins on this view — live and rebuilt go
        # through here — and it is where the tool map is bounded: a call id is
        # scoped to the turn that used it, so an id reused later cannot reach the
        # earlier panel and the map cannot outlive the turn it belongs to.
        self._tools.clear()
        self._user_line(text, moment, footnote, channel, mids)

    def _user_line(
        self,
        text: str,
        moment: datetime | str | None,
        footnote: str,
        channel: str,
        mids: Sequence[str] = (),
    ) -> None:
        """The one rendering of a message somebody sent.

        `add_user` is the only writer of this shape now; the mid-turn message is
        a harness note (`add_note`, `new_call=True`) rather than a user line.
        """
        if not is_own_channel(channel):
            text = strip_marker(text, *MARKERS)
        line = Text()
        stamp = _timestamp(moment)
        if stamp:
            line.append(f"[{stamp}] ", f"dim {PALETTE['dim']}")
        line.append(channel_prefix(channel), f"bold {PALETTE['amber-bold']}")
        line.append(text, PALETTE["text"])
        if footnote:
            # Inline and after the words, in the style reasoning gets: dim and
            # italic, so it reads as a note about the message rather than as
            # part of it — the distinction the styling carries, not a bracket.
            line.append(f" {footnote}", f"italic {PALETTE['dim']}")
        self._add(Static(line), "user-message", mids)

    def add_note(
        self,
        text: str,
        *,
        ends_turn: bool = False,
        new_call: bool = False,
        channel: str | None = None,
        mids: Sequence[str] = (),
    ) -> None:
        """A line from the harness rather than from anyone in the conversation.

        **The brackets are applied here, and every harness line wears them.**
        `[restored 3 turns]`, `[interrupted]`, `[⚡ jill online]` — the shape is
        what tells a reader this line is not somebody speaking, so it belongs to
        the one widget that draws them rather than to each producer.  A caller
        passing text that already carried them would be a caller spelling the
        format a second time, and a caller that forgot them would leave a line
        nothing marks as the harness's.  The words inside are
        `slife2.libs.harness.notes`' (or a plugin's, for a line that arrived over the
        wire); a pair's own answer — a compaction's sentence, a cut-in's message
        — is the tool's and is passed through as it came.

        **`channel` is for a note that carries delivered words.**  A channel
        prefixes its hand-over with the marker its model reader needs
        (`slife2.libs.harness.markers`), and that envelope is not what the
        person was sent: the bubble strips it (`ChatView.add_user`) and a note
        drawn from the same message does the same.  The strip is conditioned on
        the channel being somebody else's, because text a person typed that
        merely begins like a marker is their own words.  `None` — the default —
        is a pure harness note, which never carries one.

        **The turn stays open by default, and that is load-bearing.**  A note
        lands *inside* a turn that is still going: `_context_rebuild`'s report
        arrives before the first delta, and everything the model then streams has
        to flow into the block under it — closing the turn here would make
        `append_text` drop the rest of the answer as though it belonged to
        nobody.  So ending a turn is something a caller asks for.

        `ends_turn` is for the one note that *is* the end of a turn:
        `[interrupted]`.  A cancelled turn has no rest to stream, and leaving it
        open would let a delta already in the pump for it be drawn under this
        line as though the turn had gone on — the trigger the module docstring
        names for the finish boundary, arriving from the other side.

        `new_call` is for a note that *is* a model-call boundary: a message that
        cut in was taken at a tool boundary, and the answer after it is the next
        call's text rather than a suffix of what streamed before — so the
        drawn-prefix account starts over instead of accumulating.
        """
        if channel is not None and not is_own_channel(channel):
            text = strip_marker(text, *MARKERS)
        if ends_turn:
            self._turn_open = False
        elif new_call:
            self._turn_drawn = ""
        elif self._turn_open:
            # The note lands inside the answer; remember what the block it
            # closes already holds so the final text is not drawn twice.
            self._turn_drawn += self._streaming_text
        self._close_block()
        self._add(Static(plain(f"[{text}]", PALETTE["dim"])), "system-message", mids)

    def add_approval(self, prompt: ApprovalPrompt) -> ApprovalPrompt:
        """Mount an approval row inline, at the tail.

        **Nothing is closed for it**, for the picker's reason exactly: a call can
        be put to the person in the middle of an answer that is still arriving,
        and ending the block would drop the rest of that answer.
        """
        return self._add(prompt, "approval-prompt")

    def add_error(
        self, text: str, *, ends_turn: bool = True, mids: Sequence[str] = ()
    ) -> None:
        """A harness line whose news is bad — `add_note`'s shape, in red.

        **The same bracket as a note, on purpose.**  Both are the harness
        speaking; the difference between them is how bad the news is, and colour
        says that without a second format for a reader to learn.  The glyph sits
        inside the bracket, where the bracket is the format rather than part of
        the message.

        `ends_turn` is `add_note`'s: a management error (a model list that
        failed, a switch that did not land) arrives in the middle of a streaming
        answer and must not end it; a turn's own failure does.  Keeping the turn
        open records the drawn prefix so `finish_assistant` writes only the rest.
        """
        if ends_turn:
            self._turn_open = False
        elif self._turn_open:
            self._turn_drawn += self._streaming_text
        self._close_block()
        line = Text.assemble(
            (f"[{GLYPHS['failed']} ", f"bold {PALETTE['red']}"),
            (text, PALETTE["red"]),
            ("]", PALETTE["red"]),
        )
        self._add(Static(line), "system-message", mids)

    # --- the assistant's turn ------------------------------------------------

    def begin_assistant(self) -> None:
        """Open a turn: from here until `finish_assistant`, deltas land.

        **No block yet, because nothing has been said.**  Opening one here would
        leave it to be closed again by anything that writes a line first:
        `add_note` closes the block it is given, so a note arriving before the
        first delta would leave an empty assistant block in the transcript, a
        blank gap between the prompt and the answer.  The decision model's note
        is such a line, and so is `[interrupted]` on a turn that streamed
        nothing before it was interrupted.

        Text, reasoning and the final answer each open the block they need —
        which `append_text` already does for the case after a tool panel — so a
        turn with nothing to say leaves nothing behind.
        """
        self._close_block()
        self._turn_open = True
        self._turn_drawn = ""
        self._pending_text = []
        # A turn opens with no bill of its own.  `set_usage` fills this in, and
        # a count left over from a turn that never closed (a cancel, an error)
        # would otherwise print under this one's answer.
        self._pending_usage = 0

    def _open_block(self) -> AssistantMessage:
        block = self._add(AssistantMessage(self._agent), "assistant-message")
        self._pending_text.append(block)
        return block

    def append_text(self, delta: str) -> None:
        """Add a delta to the current block, if a turn is still open.

        Deltas that arrive after the turn's result are **dropped**, and that is
        load-bearing rather than defensive.  Progress events reach the UI as
        queued messages while the result comes back on the awaited call, so a
        delta can be handled after `finish_assistant` has already run.  Letting
        it reopen a block would append a stale fragment under the final answer.
        """
        if not self._turn_open:
            return
        if self._streaming is None:
            # Text resumed after a tool panel: a new block, same turn.
            self._streaming_text = ""
            self._streaming = self._open_block()
        self._streaming_text += delta
        self._streaming.set_text(self._streaming_text)
        self.follow_tail()

    def append_thinking(self, delta: str) -> None:
        """Add reasoning to the current block, if a turn is still open.

        Dropped after the turn's result for the same reason deltas are: a late
        fragment appended under a finished answer is worse than a missing one.
        """
        if not self._turn_open:
            return
        if self._streaming is None:
            self._streaming = self._open_block()
        self._streaming.append_thinking(delta)
        self.follow_tail()

    def finish_assistant(self, text: str) -> None:
        """Close the turn with the authoritative answer.

        Not an optimisation — a correction.  The deltas are a display channel
        and may be incomplete or late; the return value of the tool call is the
        answer, and this is where the two are reconciled.

        **A turn with nothing to say leaves nothing behind**, which
        `begin_assistant` promises and which it takes this method to keep: the
        block is opened here for a turn that streamed nothing, and an *empty*
        answer must open nothing — a lone dim `…` is the widget's "still
        working" affordance, and one left under a finished turn is a lie.  The
        bill goes with it: a turn that drew no answer has no line to print a
        token count under, so the count is dropped rather than hung on the
        previous turn's block (see :meth:`set_usage`).
        """
        self._turn_open = False
        # The authoritative text covers what the closed blocks already hold;
        # only its remainder belongs to the block this call finishes.
        drawn, self._turn_drawn = self._turn_drawn, ""
        if drawn and text.startswith(drawn):
            text = text[len(drawn) :]
        if self._streaming is None and not text:
            self._pending_usage = 0
            self._close_block()
            return
        if self._streaming is None:
            self._streaming = self._open_block()
        self._streaming_text = text
        self._streaming.set_text(text)
        # The bill, for the block that was not open yet when `set_usage` ran.
        # Re-applying an already-placed count is idempotent, which is cheaper to
        # reason about than a flag that says which of the two paths got here.
        if self._pending_usage:
            self._streaming.set_usage(self._pending_usage)
        self._pending_usage = 0
        self._pending_text = []
        self._close_block()
        # `follow_tail`, not `jump_to_tail`: ending a turn is not a reason to
        # yank the viewport off somebody who scrolled up to read — which is the
        # whole case the `_at_tail` machinery exists for.  It follows when the
        # view is at the tail, and leaves it alone when it is not.
        self.follow_tail()

    def set_usage(self, tokens: int) -> None:
        """Put a token count under the answer it belongs to.

        **Aimed at this turn's block, and held when it does not exist yet.**
        `TurnFinished` arrives on the progress stream, *before* the turn's answer
        comes back on the awaited call (`slife2.tui.app`), so a turn that has
        streamed no text yet has no block to print the number under.  Holding it
        keeps this turn's bill off the previous turn's block: a turn that ended
        with nothing to say (a `max_iterations` stop) would otherwise report its
        own tokens beneath somebody else's words.  :meth:`finish_assistant`
        places what was held.
        """
        self._pending_usage = tokens
        if self._streaming is not None:
            self._streaming.set_usage(tokens)

    # --- tools ---------------------------------------------------------------

    def add_tool_start(
        self,
        call_id: str,
        name: str,
        arguments: dict | None = None,
        iteration: int = 0,
        max_iterations: int = 0,
        mids: Sequence[str] = (),
    ) -> None:
        # Closes the current text block but not the turn: text may resume after.
        #
        # The block it closes was an iteration on the way somewhere rather than
        # the answer, so its reasoning folds away — the final answer keeps its
        # own open.  This is the only place that distinction is known.
        if self._streaming is not None:
            self._streaming.collapse_thinking()
        self._close_block()
        # **The text this call's message streamed belongs to the call's live
        # id**, so a compaction hiding the assistant message hides its block too.
        for block in self._pending_text:
            self._tag(block, mids)
        self._pending_text = []
        # The same distinction for the drawn-prefix account: what a note
        # recorded before this panel belongs to the call that just ended, and
        # the authoritative answer is the *last* call's text — carrying the
        # earlier words forward would trim a final answer that happens to
        # begin with them (`finish_assistant`).
        self._turn_drawn = ""
        widget = ToolCallWidget(
            call_id=call_id,
            name=name,
            arguments=arguments or {},
            iteration=iteration,
            max_iterations=max_iterations,
        )
        self._tools[call_id] = widget
        self._mount_widget(widget)
        self._tag(widget, mids)
        self.follow_tail()

    def add_tool_end(
        self,
        call_id: str,
        ok: bool,
        result_preview: str,
        result_chars: int,
        elapsed_ms: int,
        mids: Sequence[str] = (),
    ) -> None:
        # A miss is a result with no panel of *this* turn to complete: an id this
        # turn never started, or the same id twice.  The panel is removed as it
        # is completed — leaving it in the map made the second result complete
        # the same widget again, a claim the "twice" half of this comment says
        # cannot happen.  The map is cleared as each turn opens (`add_user`), so
        # a call id reused by a later turn cannot find the earlier panel either.
        widget = self._tools.pop(call_id, None)
        if widget is None:
            # **A result with no panel is said, not dropped.**  A live pair
            # always has its start (the tap replays from the beginning), so this
            # is a replayed transcript with a duplicate call id or a process
            # that joined after the start.  There is no panel to complete; the
            # result still belongs in the conversation, and the line is what
            # makes the missing panel findable.
            logger.warning("tool result without a panel: call_id=%s", call_id)
            return
        # `ok` is the positive phrasing and `set_complete` wants the negative
        # one.  Naming both ends after the same thing is how these get swapped;
        # a test that asserts a success says "done" is what keeps them honest.
        self._tag(widget, mids)
        widget.set_complete(
            result_preview,
            is_error=not ok,
            result_chars=result_chars,
            elapsed_ms=elapsed_ms,
        )
        self.follow_tail()

    def settle_tools(self) -> None:
        """Close out whatever a finished turn left running.

        **Every path that ends a turn comes through here**, because a panel
        showing "running" is a claim about right now and there is no longer
        anything running it: a call's only ending is a `ToolCallFinished` event,
        and a turn that was cancelled or that failed stops receiving them.  Left
        alone, the panel keeps that claim for the rest of the session — the
        ordinary "cancel a slow render" path, and the one a reader is most likely
        to take.

        The map is not cleared: `add_user` owns that, at the next turn's open, and
        an id has to stay addressable for as long as its turn is on screen.  What
        is cleared is the *claim*, which is the part that goes stale.
        """
        for widget in self._tools.values():
            widget.settle_interrupted()

    # --- for tests -----------------------------------------------------------

    def plain_text(self) -> str:
        """Everything shown, as plain text.

        Reads the widgets rather than a private mirror of what was appended, so
        a test asserting on this is asserting on what the user sees.

        **The selector is every class the transcript draws, and an approval row
        is one of them**: without its class the most consequential thing on the
        screen would be the one thing this cannot see.  A class added here and
        not there is a row that is visibly present and textually absent;
        `content_text` is what the fallback branch reads it through.
        """
        lines = []
        for widget in self.query(
            ".user-message, .assistant-message, .system-message, .tool-call, "
            ".approval-prompt"
        ):
            if not widget.display:
                continue
            if isinstance(widget, ToolCallWidget):
                lines.append(widget.plain_text())
            elif isinstance(widget, Static):
                lines.append(content_text(widget.content))
        return "\n".join(lines)


class AssistantMessage(Static):
    """What the model said, streamed in and then corrected.

    The text is rebuilt wholesale on each delta rather than appended to, which
    is what lets the authoritative answer replace it exactly — and what makes
    the optional usage line land underneath rather than being appended to the
    streamed text and then duplicated.
    """

    can_focus = True

    BINDINGS = [
        Binding("enter,space", "toggle_thinking", "Toggle thinking", show=False),
    ]

    def __init__(self, agent: str = "") -> None:
        super().__init__()
        self._agent = agent
        self._text = ""
        self._thinking = ""
        #: Shown by default, folded away only for an iteration that is not the
        #: answer.
        #:
        #: Reasoning on the *final* answer is the interesting case — it is how
        #: you tell whether the model understood the question — so it is shown.
        #: An iteration that ended in a tool call is machinery on the way
        #: somewhere, and reads better as one line; `collapse_thinking` is what
        #: a tool call does to the block it closes.
        self._thinking_open = True
        self._tokens = 0
        # Painted once at construction, so the block is there before the first
        # delta lands: an empty one renders the dim ellipsis `_refresh` draws for
        # "working", which is the only affordance a model that has not said
        # anything yet can offer.  The *signature* is painted in `_refresh`, and
        # only where there is text to sign.
        self._refresh()

    @property
    def thinking(self) -> str:
        return self._thinking

    @property
    def text(self) -> str:
        """The answer, without the reasoning that may sit above it."""
        return self._text

    @property
    def thinking_expanded(self) -> bool:
        return self._thinking_open

    def append_thinking(self, delta: str) -> None:
        self._thinking += delta
        self._refresh()

    def collapse_thinking(self) -> None:
        """Fold the reasoning away, for an iteration that is not the answer."""
        if self._thinking:
            self._thinking_open = False
            self._refresh()

    def action_toggle_thinking(self) -> None:
        self._thinking_open = not self._thinking_open
        self._refresh()

    def on_click(self) -> None:
        """A click expands, and never collapses — a click is also how text gets
        selected, and collapsing would destroy the selection."""
        if not self._thinking_open and self._thinking:
            self._thinking_open = True
            self._refresh()

    def _thinking_block(self) -> Text:
        """The reasoning, as one line or as a block.

        The label is the interface's and the count is a fact about this block,
        so the two are separate spans of one line rather than one formatted
        string: a translator moving the parenthetical has to be able to move it,
        and the glyphs on either end are not a translator's to move at all.
        """
        label = f"{GLYPHS['thinking']} {t('thinking')}"
        if not self._thinking_open:
            line = Text(
                f"{label} {t('thinking_chars', n=len(self._thinking))} "
                f"{GLYPHS['collapsed']}",
                style=f"italic {PALETTE['dim']}",
            )
            return line

        shown = self._thinking
        if len(shown) > THINKING_PREVIEW_CHARS:
            shown = shown[:THINKING_PREVIEW_CHARS] + GLYPHS["ellipsis"]
        line = Text(f"{label}{GLYPHS['ellipsis']}\n", style=f"italic {PALETTE['dim']}")
        line.append(shown, style=PALETTE["dim"])
        return line

    def set_text(self, text: str) -> None:
        self._text = text
        self._refresh()

    def set_usage(self, tokens: int) -> None:
        self._tokens = tokens
        self._refresh()

    def _refresh(self) -> None:
        line = Text()
        if self._thinking:
            line.append_text(self._thinking_block())
        if self._text:
            if self._thinking:
                line.append("\n")
            # The same treatment as the user's `You> `: a signature in bold
            # amber, so the two sides of a conversation are marked the same way
            # and the agent's name is visible where it is being used.
            #
            # Signed only where there is text to sign.  A block is opened before
            # anything is known about it — at `begin_assistant`, and again after
            # each tool panel when reasoning or text resumes — so a signature
            # painted then leaves a bare `slife2>` row for every iteration that
            # has only reasoning to show (see the module docstring).
            if self._agent:
                line.append(f"{self._agent}> ", f"bold {PALETTE['amber-bold']}")
            line.append(self._text, PALETTE["text"])
        elif not self._thinking:
            # Nothing at all yet: a dim ellipsis is the only affordance that
            # says "working", and dim so it never reads as content.
            line.append(GLYPHS["ellipsis"], PALETTE["dimmest"])
        if self._tokens:
            line.append(
                f"\n{GLYPHS['up']} {t('tokens', n=self._tokens)}", PALETTE["dim"]
            )
        self.update(line)


class ToolCallWidget(VerticalScroll):
    """One tool call, as a collapsible bordered panel.

    Collapsed it is a single header row — which is the state it will spend
    almost all its life in, since a collapsed one-liner is the whole value of
    showing a tool call at all.  Expanded it shows the arguments and the result.
    """

    can_focus = True

    BINDINGS = [
        Binding("enter,space", "toggle_detail", "Toggle detail", show=False),
    ]

    def __init__(
        self,
        *,
        call_id: str,
        name: str,
        arguments: dict,
        iteration: int = 0,
        max_iterations: int = 0,
    ) -> None:
        super().__init__()
        self.call_id = call_id
        self.tool_name = name
        self.arguments = arguments
        #: Which iteration of the turn asked for it (1-based) and the cap that
        #: turn is running under, `0` for no cap — both from the event, and both
        #: 0 for a panel rebuilt from the turn log, which keeps no such column.
        self._iteration = iteration
        self._max_iterations = max_iterations
        self._collapsed = True
        self._result = ""
        self._result_chars = 0
        self._is_error = False
        self._done = False
        #: Set when the turn this call belongs to ended before the call did.
        #: Terminal, and the only one of these four that says something about the
        #: *window* rather than about the call (`_status`).
        self._interrupted = False
        #: Wall time the call took, from the event.  Zero while it is running,
        #: and zero for a call whose duration nobody reported.
        self._elapsed_ms = 0
        self.add_class("tool-call")
        self._body = Static(classes="tool-content")
        self._refresh_display()

    def compose(self):
        yield self._body

    def _refresh_display(self) -> None:
        self._body.update(self._content())

    def _status(self) -> tuple[str, str, str]:
        """`(glyph, colour, word)` for the header row.

        The word is a key rather than the state's own name: `running` is what
        this widget's vocabulary calls the state and `运行中` is what the screen
        says about it, and only the first of those belongs in the code.

        **Four states, and the fourth is not an error.**  `interrupted` is a call
        the window was still waiting on when its turn ended — cancelled, or the
        turn failed — so the answer never arrived and never will.  It is drawn
        apart from both of the others because it is neither: the call did not
        fail, and saying it had would be this widget inventing a verdict about a
        tool that may have run to completion on the server.  A panel left in
        `running` for the rest of the session is the alternative, and that is the
        one thing a status may not be — a claim about right now that stopped
        being true.
        """
        if self._interrupted:
            return GLYPHS["interrupted"], PALETTE["dim"], t("tool_interrupted")
        if not self._done:
            return GLYPHS["running"], PALETTE["amber"], t("tool_running")
        if self._is_error:
            return GLYPHS["error"], PALETTE["red"], t("tool_error")
        return GLYPHS["done"], PALETTE["green"], t("tool_done")

    def _label(self) -> str:
        """`read_file` reads better as `Read file`."""
        return self.tool_name.replace("_", " ").capitalize()

    def _header(self) -> Text:
        glyph, colour, word = self._status()
        indicator = GLYPHS["collapsed"] if self._collapsed else GLYPHS["expanded"]
        line = Text.assemble(
            (f"{indicator} ", PALETTE["text"]),
            (f"{glyph} ", colour),
            (self._label(), f"bold {PALETTE['amber']}"),
        )
        primary = _primary_argument(self.arguments)
        if primary:
            short = primary[:PRIMARY_ARG_CHARS]
            if len(primary) > PRIMARY_ARG_CHARS:
                short += GLYPHS["ellipsis"]
            line.append(": ", PALETTE["text"])
            line.append(short, PALETTE["muted"])
        line.append("  ")
        line.append(word, colour)
        if self._iteration > 0:
            # Which iteration of the turn asked for this, in two spellings:
            # a bare `(3)` while `max_iterations` is 0 — no cap, so
            # there is no denominator to write — and `(3/30)` under one.  Either
            # way a long turn is visibly advancing, which is the whole of what
            # the counter is for; a panel with no iteration to report (a rebuilt
            # one) draws nothing rather than `(0)`.
            counter = (
                f"({self._iteration}/{self._max_iterations})"
                if self._max_iterations > 0
                else f"({self._iteration})"
            )
            line.append(f" {counter}", PALETTE["dimmest"])
        if self._elapsed_ms:
            # How long it took, in the collapsed header rather than in the
            # detail: a tool that hung for four seconds is worth seeing without
            # expanding anything, and the duration is the one thing about a
            # finished call that the result text does not say.
            line.append(
                f" {GLYPHS['ellipsis']} {_duration(self._elapsed_ms)}",
                PALETTE["dimmest"],
            )
        return line

    def _content(self) -> Text:
        line = self._header()
        if self._collapsed:
            return line

        line.append("\n")
        line.append(t("tool_arguments"), f"bold {PALETTE['muted']}")
        if self.arguments:
            for key, value in self.arguments.items():
                shown = str(value)
                if len(shown) > 500:
                    shown = shown[:500] + GLYPHS["ellipsis"]
                line.append(f"\n  {key} = ", PALETTE["muted"])
                line.append(shown, PALETTE["text-secondary"])
        else:
            line.append(f"\n  {t('tool_no_arguments')}", PALETTE["muted"])

        if self._interrupted:
            line.append(f"\n\n{t('tool_interrupted_note')}", f"italic {PALETTE['dim']}")
        elif self._done:
            if self._is_error:
                line.append(f"\n\n{t('tool_error_heading')}", f"bold {PALETTE['red']}")
                line.append("\n" + self._result, PALETTE["red"])
            else:
                line.append(
                    f"\n\n{t('tool_result_heading')}", f"bold {PALETTE['muted']}"
                )
                line.append("\n" + self._result, PALETTE["text-secondary"])
                # What the tool actually returned, when that is more than the
                # preview shows.  The result on the wire is capped at
                # `events.PREVIEW_CHARS`, so a line count says nothing; the size
                # is the number carried beside the preview for exactly this.
                if self._result_chars > len(self._result):
                    line.append(
                        f"\n{GLYPHS['ellipsis']} "
                        f"{t('tool_result_chars', n=self._result_chars)}",
                        PALETTE["dimmest"],
                    )
        return line

    def set_complete(
        self, result: str, is_error: bool, result_chars: int, elapsed_ms: int
    ) -> None:
        # **The marker comes off before it is kept, not before it is drawn.**
        # A tool result may wear one — a background call's result does
        # (`slife2.libs.harness.async_tasks`), and it is the same shape a handed-over message
        # wears — and the panel is a display: the marker is machinery's words for
        # other machinery, and a person reading a result should get the sentence
        # that follows it.
        self._result = strip_marker(result, *MARKERS)
        self._is_error = is_error
        self._result_chars = result_chars
        self._elapsed_ms = elapsed_ms
        self._done = True
        self._refresh_display()

    def settle_interrupted(self) -> None:
        """Say the turn ended before this call did — and say it once.

        Called by the view when a turn is over, on every panel the turn opened
        and never closed.  A call that already has a result keeps it: the events
        and the ending race (`slife2.tui.app`), and a result that arrived is the
        answer, whichever of the two got there first.
        """
        if self._done:
            return
        self._interrupted = True
        self._refresh_display()

    @property
    def collapsed(self) -> bool:
        """Whether the panel is showing only its header row."""
        return self._collapsed

    def action_toggle_detail(self) -> None:
        self._collapsed = not self._collapsed
        self._refresh_display()

    def on_click(self) -> None:
        """A click expands, and never collapses.

        Asymmetric on purpose: a click is also how text gets selected, and
        collapsing on click would destroy the selection the user was making.
        Collapsing is Enter or Space, which cannot be a mis-aimed drag.
        """
        if self._collapsed:
            self._collapsed = False
            self._refresh_display()

    def plain_text(self) -> str:
        return content_text(self._body.content)


def _shift_held() -> bool:
    """Whether Shift is down while an Enter key is being handled.

    **A Windows console cannot name Shift+Enter.**  The console's key record
    carries the modifier, but Textual's Windows driver forwards only the
    character, so the parser sees a bare Enter — and a terminal that does not
    speak the kitty keyboard protocol has no other way to say it.  Asking the
    keyboard is what keeps the documented `Shift+Enter` a line break there.
    """
    if sys.platform != "win32":
        return False
    import ctypes

    return bool(ctypes.windll.user32.GetAsyncKeyState(0x10) & 0x8000)


class HistoryInput(TextArea):
    """The prompt: Enter sends, Shift+Enter breaks the line.

    `TextArea` rather than `Input` because a pasted stack trace or a paragraph
    is a normal thing to send, and `Input` silently truncates at the first
    newline.  It grows from one row to twelve as the draft does, wrapped lines
    included, so a long prompt reads in place rather than through a one-row
    window.
    """

    #: How many previous prompts Up/Down can reach.
    MAX_HISTORY = 256

    BINDINGS = [
        Binding("shift+enter", "newline", "Newline", show=False, priority=True),
        Binding("up", "history_previous", "Previous prompt", show=False),
        Binding("down", "history_next", "Next prompt", show=False),
        # TextArea claims PageUp/PageDown to page through its *own* text, and
        # for a chat prompt that is the wrong target: the draft is a few rows
        # at most while the transcript above is what the reader is paging.
        # The binding is what takes the key back — a binding here beats the one
        # inherited from TextArea — and the action forwards it to the transcript.
        Binding("pageup", "transcript_page_up", show=False),
        Binding("pagedown", "transcript_page_down", show=False),
    ]

    class Submitted(TextualMessage):
        """Enter was pressed with something in the box."""

        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._history: list[str] = []
        self._index = -1
        self._draft = ""

    def check_consume_key(self, key: str, character: str | None = None) -> bool:
        """Whether this prompt takes *key* before the window's bindings do.

        **The approval row's answers are the window's while it is up.**  `y`,
        `n` and `Esc` answer the question the model is parked on, and the focus
        is moved here by any printable keystroke (`redirect_printable`) — before
        this, the next `y` was inserted into the draft instead of answering, and
        `Esc` cancelled the whole turn.  So the prompt yields those three keys
        only while an undecided `ApprovalPrompt` is on the screen; with no
        question up they are ordinary input, and a draft keeps every letter.
        """
        if key in ("y", "n", "escape") and self._answering():
            return False
        return super().check_consume_key(key, character)

    def _answering(self) -> bool:
        """Whether an approval is waiting for these keys right now."""
        return any(prompt.pending for prompt in self.screen.query(ApprovalPrompt))

    async def _on_key(self, event) -> None:
        """Enter submits, wherever the cursor happens to be.

        Handled here rather than as a binding because a binding would need to
        win against TextArea's own newline insertion at every cursor position;
        `prevent_default` stops that insertion, and stopping the event stops it
        reaching anything else.
        """
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            # A console that could not name the modifier has delivered a bare
            # Enter; the keyboard still knows Shift is down (`_shift_held`).
            if _shift_held():
                self.insert("\n")
                return
            text = self.text.strip()
            if text:
                # The message carries the text, so the box can be emptied here
                # rather than by the handler — which also means a slow handler
                # cannot leave the sent prompt sitting in the input, looking
                # like it is still about to be sent.
                self.post_message(self.Submitted(text))
                self.clear()
            return
        await super()._on_key(event)

    # --- paging the transcript, which the prompt sits under ------------------

    def _transcript(self) -> ChatView | None:
        """The chat view, or None when there is no transcript to page.

        `HistoryInput` is a `TextArea` and can be mounted on its own, where the
        keys above have nothing to forward to.
        """
        return self.screen.query_one_optional(ChatView)

    def action_transcript_page_up(self) -> None:
        """Page the transcript up — the key belongs to it, not to the draft."""
        transcript = self._transcript()
        if transcript is not None:
            transcript.scroll_page_up(animate=False)

    def action_transcript_page_down(self) -> None:
        """The mirror of :meth:`action_transcript_page_up`."""
        transcript = self._transcript()
        if transcript is not None:
            transcript.scroll_page_down(animate=False)

    # The wheel over this box is the same case as PageUp/PageDown above, and it
    # is how the transcript is normally read: Textual delivers a tick to
    # whatever is under the pointer, and the pointer sits here after typing.
    # The draft has nothing to scroll — `overflow` is `hidden` on the prompt, so
    # it follows the cursor rather than a wheel — and the base handler neither
    # moved it nor stopped the tick, leaving the tick to bubble to a Screen with
    # no scroll to give it.  `_scroll_*_for_pointer` is still asked first, so a
    # stylesheet that ever made the draft scrollable would not have this
    # override steal every tick from it.

    def _on_mouse_scroll_up(self, event: events.MouseScrollUp) -> None:
        """Forward a wheel tick the draft cannot use to the transcript."""
        if event.ctrl or event.shift:
            super()._on_mouse_scroll_up(event)  # horizontal — not ours
            return
        if not self._scroll_up_for_pointer(animate=False):
            self._wheel_transcript(up=True)
        event.stop()

    def _on_mouse_scroll_down(self, event: events.MouseScrollDown) -> None:
        """The mirror of :meth:`_on_mouse_scroll_up`."""
        if event.ctrl or event.shift:
            super()._on_mouse_scroll_down(event)
            return
        if not self._scroll_down_for_pointer(animate=False):
            self._wheel_transcript(up=False)
        event.stop()

    def _wheel_transcript(self, *, up: bool) -> None:
        """Step the transcript by one wheel notch.

        Measured from the offset, not from `scroll_target_y`: a token's follow
        is aimed at the end and may still be on its way there, so a notch taken
        from the target would jump the reader to the end minus one line instead
        of stepping from where they are looking.  `immediate=True` is the same
        point — the notch lands now, and stating the intent now is what stops
        the next token from following it back down.
        """
        transcript = self._transcript()
        if transcript is None:
            return  # nothing to scroll
        step = self.app.scroll_sensitivity_y
        transcript.scroll_to(
            y=transcript.scroll_y - step if up else transcript.scroll_y + step,
            animate=False,
            immediate=True,
        )

    def action_newline(self) -> None:
        self.insert("\n")

    def remember(self, text: str) -> None:
        """Add a submitted prompt to the history, skipping an immediate repeat."""
        text = text.strip()
        if not text or (self._history and self._history[-1] == text):
            return
        self._history.append(text)
        del self._history[: -self.MAX_HISTORY]
        self._index = -1

    def action_history_previous(self) -> None:
        """Walk back through history, but only from the first line.

        Inside a multi-line draft, Up is a cursor movement — reaching for
        history there would make a long prompt unusable.
        """
        if self.cursor_location[0] > 0 or not self._history:
            self.action_cursor_up()
            return
        if self._index == -1:
            self._draft = self.text
        if self._index < len(self._history) - 1:
            self._index += 1
            self._show(self._history[-(self._index + 1)])

    def action_history_next(self) -> None:
        if not self._history or self._index == -1:
            self.action_cursor_down()
            return
        self._index -= 1
        self._show(
            self._draft if self._index == -1 else self._history[-(self._index + 1)]
        )

    def _show(self, text: str) -> None:
        self.text = text
        self.move_cursor(self.document.end)


@dataclass(frozen=True)
class ModelChoice:
    """One model the picker offers: what to ask for, and what it is.

    A value built from the config by whoever opens the picker, rather than a
    `ModelSettings` handed over or a config read from in here.  A widget that
    can reach the config file is a widget that can disagree with the server
    about what the models are; this carries only what the row draws and what
    the switch names — `ref` — and the two are the same string by construction.
    """

    #: `provider/model` — the reference `model_switch` takes, and the row's text.
    ref: str
    #: The config's `name:` where it wrote one, and empty where it did not: a
    #: row shows a name only for a model somebody took the trouble to name.
    label: str = ""
    #: The model's declared window, which the picker's own line shows.
    context_window: int = 0
    #: The space a prompt has (`window - max_tokens`), which is what the status
    #: bar's percentage is measured against: a provider counts the requested
    #: completion against the same window, so the full window is not available
    #: to a request.
    prompt_window: int = 0
    thinking: bool = False
    vision: bool = False


def keep_line_visible(widget: Widget, line: int) -> None:
    """Scroll *widget* so content line *line* is inside its visible window.

    **The question strip is capped, so the cursor can leave the window.**  The
    cap is what keeps a long list from pushing the transcript off the screen;
    this is what keeps every row reachable through it — a cursor moved below
    the fold is a choice nobody can read.  *line* is the row's index in the
    rendered body, which the caller builds and so knows.

    Called after the body changes and once after mount.  The first call can
    arrive before the first layout has given the widget a height; it asks
    again once that has happened, and only while the widget is still mounted.
    """
    visible = widget.content_size.height
    if visible <= 0:
        if widget.is_mounted:
            widget.call_after_refresh(keep_line_visible, widget, line)
        return
    top = int(widget.scroll_y)
    if line < top:
        widget.scroll_to(y=line, animate=False)
    elif line >= top + visible:
        widget.scroll_to(y=line - visible + 1, animate=False)


def keep_cursor_visible(picker: Widget, line: int) -> None:
    """Scroll a picker's strip so the cursor's content line is in view.

    The scroller is the strip (`QuestionStrip`), not the picker: a `Static`
    capped in height does not count its hidden rows in its virtual size, so the
    strip is what measures the picker's full body.  The picker's line is offset
    by the margin and border above it, which is what the strip's content
    coordinates need.
    """
    strip = picker.parent
    if not isinstance(strip, Widget):
        return
    keep_line_visible(strip, line + picker.styles.margin.top + picker.styles.gutter.top)


class _Question[AnswerT](Static):
    """A row that asks one question and resolves one future once.

    **Once, because the blur that follows every decided question would
    otherwise set the same future a second time** — and a resolved future
    raises rather than shrugs.

    **And a future that is *gone* is not a decision to report.**  Quitting
    while the question is open unmounts the widget and cancels the worker
    parked on this future, which cancels the future itself; the blur that
    shutdown then delivers arrives with nothing to resolve it into, and
    `set_result` on a cancelled future raises `InvalidStateError` — out of the
    message pump, as a traceback at exit instead of a clean quit.
    """

    def __init__(self, future: asyncio.Future[AnswerT]) -> None:
        super().__init__("")
        self._future = future
        self._decided = False

    def _settle(self, answer: AnswerT) -> bool:
        """Resolve the future once.  True when this call was the decision."""
        if self._decided:
            return False
        self._decided = True
        if not self._future.done():
            self._future.set_result(answer)
        return True

    def _body(self) -> Text:
        """The row as it stands.

        **Not `_render`**, which is the name this wants and cannot have: Textual
        has one, it is the hook `get_content_height` calls to measure a widget,
        and overriding it makes this class return a `Text` where the framework
        wants a visual — a layout crash at the first resize, nowhere near the
        line that caused it.
        """
        raise NotImplementedError

    def plain_text(self) -> str:
        """What this row shows, for the transcript's own `plain_text`."""
        return content_text(self.content)


class _Picker[ChoiceT](_Question[ChoiceT | None]):
    """A question with rows: a cursor, four keys, and one future.

    `↑`/`↓` move a cursor, `Enter` picks the row under it, `Esc` chooses
    nothing, and the caller mounts the picker in the question strip, focuses it
    and awaits the future it was handed.

    **The bindings are `priority`, and that is what makes the keys the
    picker's.**  The priority pass runs before the focused widget, and the
    widget that would otherwise take them is the prompt — a `TextArea` whose
    `↑`/`↓` reach back through the draft's history, which is the wrong list to
    move while a question is being chosen.

    **Losing focus without a decision cancels.**  A picker is dismissed by a
    click on the transcript as easily as by `Esc`, and one left undecided is
    worse than a wasted keystroke: its future would never resolve, so the key
    that opened it would stay latched and every later press would do nothing.
    A decided picker ignores the blur, which is what makes the refocus after a
    pick harmless.

    **A choice writes no line of its own and re-renders nothing.**  The app
    removes the widget; what the choice changed is the server's fact and the
    window's note, and a cancelled question reports on nothing.

    Subclasses supply `_body` — a title line, then one line per row — and,
    when the question has an answer already in force, `_opening_cursor`.
    """

    can_focus = True

    BINDINGS = [
        Binding("up", "cursor_up", "Up", priority=True, show=False),
        Binding("down", "cursor_down", "Down", priority=True, show=False),
        Binding("enter", "pick", "Pick", priority=True, show=False),
        Binding("escape", "cancel", "Cancel", priority=True, show=False),
    ]

    def __init__(
        self,
        choices: Sequence[ChoiceT],
        future: asyncio.Future[ChoiceT | None],
    ) -> None:
        super().__init__(future)
        self._choices = list(choices)
        self._cursor = self._opening_cursor()
        self.update(self._body())

    def _opening_cursor(self) -> int:
        """The row the cursor opens on, or `-1` when no row should have it.

        A question with no answer in force opens on its first row, because a
        person who pressed the key came to choose one of them.  A subclass
        whose subject already has an answer overrides this (`ModelPicker`).
        """
        return 0 if self._choices else -1

    # --- the keys ------------------------------------------------------------

    def on_mount(self) -> None:
        """Bring the opening cursor into view.

        A long list puts the opening row below the strip's cap; a question that
        opened scrolled to the top would hide the very row a bare `Enter`
        takes.  The first call can arrive before the first layout has given the
        strip a height, and `keep_line_visible` asks again once it has.
        """
        self.call_after_refresh(keep_cursor_visible, self, self._cursor_line)

    @property
    def _cursor_line(self) -> int:
        """The content line the cursor is on, for `keep_cursor_visible`.

        `_body` draws the title first and then one line per row, so row *n* is
        content line *n + 1*; a cursor under no row sits on the line below the
        title.
        """
        return 1 + max(self._cursor, 0)

    def action_cursor_up(self) -> None:
        """Move the cursor up, clamped at the top."""
        if not self._decided and self._cursor > 0:
            self._cursor -= 1
            self._redraw()

    def action_cursor_down(self) -> None:
        """Move the cursor down, clamped at the bottom."""
        if not self._decided and self._cursor < len(self._choices) - 1:
            self._cursor += 1
            self._redraw()

    def action_pick(self) -> None:
        """Choose the row under the cursor, or nothing when no row is under it."""
        if not self._decided and 0 <= self._cursor < len(self._choices):
            self._settle(self._choices[self._cursor])

    def action_cancel(self) -> None:
        """Choose nothing."""
        self._settle(None)

    def on_blur(self) -> None:
        """Focus went elsewhere: nothing was chosen.  See the class docstring."""
        self._settle(None)

    def _redraw(self) -> None:
        """Draw a cursor move and bring the row under it into view."""
        self.update(self._body())
        self.call_after_refresh(keep_cursor_visible, self, self._cursor_line)


class ModelPicker(_Picker[ModelChoice]):
    """The models this config defines, asked in the fixed strip above the prompt.

    **The cursor opens on the model the conversation is already on**, so a bare
    `Enter` is a no-op rather than a surprise.  **A conversation on a model this
    list does not offer has no such row**, so the cursor starts under nothing,
    the row says which model is missing, and `Enter` picks nothing — rather than
    defaulting to the first model and switching the conversation onto it.
    """

    def __init__(
        self,
        choices: Sequence[ModelChoice],
        active: str,
        future: asyncio.Future[ModelChoice | None],
    ) -> None:
        # Before the base's `__init__`, which renders: the body marks the model
        # this conversation is on.
        self._active = active
        super().__init__(choices, future)

    def _opening_cursor(self) -> int:
        """The row of the model in use, or `-1` when this list has no such row.

        `-1` is ordinary after a config edit.  A cursor defaulting to row 0
        would make a bare `Enter`, documented as a no-op, switch the
        conversation onto whichever model happened to be first — so nothing is
        under the cursor, the row says why (`_body`), and `Enter` picks nothing.
        """
        return next(
            (i for i, one in enumerate(self._choices) if one.ref == self._active),
            -1,
        )

    # --- the row -------------------------------------------------------------

    def _body(self) -> Text:
        """The list, as it stands."""
        line = Text()
        line.append(t("picker_title"), f"bold {PALETTE['text']}")
        if self._cursor < 0:
            # A conversation running a model this config no longer lists: said,
            # so the missing cursor is not read as a broken picker, and so that
            # `Enter` doing nothing is explained rather than felt.  A record with
            # no name at all is named by a word of its own, so the sentence
            # reads as one either way.
            line.append("\n")
            line.append(f"{GLYPHS['failed']} ", f"bold {PALETTE['red']}")
            line.append(
                t(
                    "picker_missing",
                    name=self._active or t("picker_model_in_use"),
                ),
                PALETTE["red"],
            )
        for index, choice in enumerate(self._choices):
            current = choice.ref == self._active
            line.append("\n")
            line.append(
                f"{GLYPHS['cursor']} " if index == self._cursor else "  ",
                PALETTE["amber"],
            )
            line.append(f"{index + 1}. ", PALETTE["dim"])
            line.append(
                f"{GLYPHS['current']} " if current else "  ",
                PALETTE["amber"] if current else PALETTE["dim"],
            )
            # The reference, because that is what the switch names; the label
            # follows it, because that is what the config calls the thing.
            line.append(choice.ref, f"bold {PALETTE['text']}")
            if choice.label and choice.label != choice.ref:
                line.append(f"  {choice.label}", PALETTE["muted"])
            meta = _model_meta(choice)
            if meta:
                line.append(f"  {meta}", PALETTE["dim"])
        # The hint row: the keys as they are, and the action each one performs in
        # the interface's language.  `↑`/`↓`, `Enter` and `Esc` are what is
        # printed on the keyboard, so they are not words and do not move.
        line.append("\n")
        line.append(f"{GLYPHS['up']}/{GLYPHS['down']} ", PALETTE["dim"])
        line.append(t("picker_select"), f"bold {PALETTE['green']}")
        line.append("  Enter ", PALETTE["dim"])
        line.append(t("picker_pick"), f"bold {PALETTE['green']}")
        line.append("  Esc ", PALETTE["dim"])
        line.append(t("picker_cancel"), f"bold {PALETTE['red']}")
        return line


#: The two kinds of thing the conversation picker can watch.  The kind is also
#: the server the choice belongs to: a subagent is read from the agent server,
#: a task from the agent-task server.
WatchKind = Literal["subagent", "task"]


@dataclass(frozen=True)
class WatchChoice:
    """One row of the conversation picker: a subagent or a running task.

    **The pair is the choice, not the name.**  A subagent and a task may share a
    name, and they are two different readers on two different servers; a picker
    that carried only the name would have to guess which list it came from.
    """

    kind: WatchKind
    name: str


class ConversationPicker(_Picker[WatchChoice]):
    """The conversations this window can watch, asked in the fixed strip.

    Its rows are the agent's subagents and its running agent tasks — two
    servers, one question, so one key.  **No active row and no missing-row
    case**, unlike the model picker: there is no setting this changes, so there
    is nothing the list could already be on.  The cursor opens on the first
    name, the base's default, because a person who pressed the key came to
    watch one of them.
    """

    # --- the row -------------------------------------------------------------

    def _body(self) -> Text:
        line = Text()
        line.append(t("conversation_picker_title"), f"bold {PALETTE['text']}")
        for index, choice in enumerate(self._choices):
            line.append("\n")
            line.append(
                f"{GLYPHS['cursor']} " if index == self._cursor else "  ",
                PALETTE["amber"],
            )
            line.append(f"{index + 1}. ", PALETTE["dim"])
            line.append(t(f"picker_kind_{choice.kind}") + "  ", PALETTE["dim"])
            line.append(choice.name, f"bold {PALETTE['text']}")
        line.append("\n")
        line.append(f"{GLYPHS['up']}/{GLYPHS['down']} ", PALETTE["dim"])
        line.append(t("picker_select"), f"bold {PALETTE['green']}")
        line.append("  Enter ", PALETTE["dim"])
        line.append(t("picker_pick"), f"bold {PALETTE['green']}")
        line.append("  Esc ", PALETTE["dim"])
        line.append(t("picker_cancel"), f"bold {PALETTE['red']}")
        return line


class ApprovalPrompt(_Question[bool]):
    """One tool call, waiting for the person to allow it.

    The model asked to be checked before a call ran (`_approve`), the loop is
    parked on the answer, and this row is the question: which tool, what it would
    be called with, and the keys that answer.  A row in the transcript rather
    than a modal, so the question and the answer sit together in the history.

    **The bindings are `priority`, and the `TextArea` below is why** — the
    picker's reason, one keystroke further: without them `y` and `n` would be
    typed into the prompt and `Esc` would cancel the whole *turn* instead of
    refusing one call, so the key a person presses here would sometimes be the
    one that throws their turn away.  They are the *app's* too
    (`slife2.tui.app`), because every printable key moves the focus to the
    prompt: a row-scoped binding is out of the chain after that, and the answer
    would be inert exactly when the person had begun to type.

    **A decided row stays, as its status line.**  The panel for the tool itself
    is mounted *after* an approval and never for a refusal, so this line is the
    only place a refused call is ever seen — which is why the denial is drawn
    here rather than as a tool result.

    **Losing focus does not answer, and that is where this parts from the
    picker.**  A picker that loses focus is a question abandoned and resolves
    itself (see `_Picker`), but this row is blurred by the two things that
    take focus on purpose: every printable key, which `redirect_printable` lands
    in the prompt, and `Ctrl+S`, which opens the picker over it.  Reading that
    blur as "no" means a person who merely began their next thought — an `a`,
    a paste, the `s` of `Ctrl+S` — silently refuses the call the model was
    parked on, and then watches the picker `Ctrl+S` had opened cancel itself
    off the refocus that answer set off.  So there is deliberately **no
    `on_blur` override here**: the row stays up and `pending`, and the answers
    are the keys (`y`, `n`, `Esc`) or a cancel of the turn, which denies the
    call it holds (`slife2.tui.app._cancel_turn`) rather than leaving a future
    nobody will set.
    """

    can_focus = True

    BINDINGS = [
        Binding("y", "approve", "Approve", priority=True, show=False),
        Binding("n", "deny", "Deny", priority=True, show=False),
        Binding("escape", "deny", "Deny", priority=True, show=False),
    ]

    def __init__(
        self, name: str, arguments: dict, future: asyncio.Future[bool]
    ) -> None:
        super().__init__(future)
        self._name = name
        self._arguments = dict(arguments)
        # The answer, for the decided line: a denial's `False` is a real
        # answer, so "decided" is the base's flag and not this value.
        self._answer = False
        self.update(self._body())

    # --- the keys ------------------------------------------------------------

    def action_approve(self) -> None:
        """Let the call run."""
        self._decide(True)

    def action_deny(self) -> None:
        """Refuse it — `n` and `Esc` are the same answer."""
        self._decide(False)

    @property
    def pending(self) -> bool:
        """Whether this row is still waiting for an answer.

        A decided row keeps the class, so a caller looking for "the approval
        that is blocking the loop" selects on this rather than on the widget.
        """
        return not self._decided

    def _decide(self, approved: bool) -> None:
        """Resolve the future once, and re-render as the decision."""
        if self._settle(approved):
            self._answer = approved
            self.update(self._body())

    # --- the row -------------------------------------------------------------

    def _body(self) -> Text:
        if self._decided:
            return self._decided_line()
        line = Text()
        line.append(f"{GLYPHS['running']} ", f"bold {PALETTE['amber']}")
        line.append(self._name, f"bold {PALETTE['text']}")
        line.append(t("approval_requests"), PALETTE["amber"])
        # A glance's worth of the arguments, and the count of what is left: the
        # question is "may this run", and a call whose arguments run to a page
        # cannot be answered from a page anyway.
        items = list(self._arguments.items())
        for key, value in items[:APPROVAL_ARG_LINES]:
            shown = str(value)
            if len(shown) > APPROVAL_ARG_CHARS:
                shown = shown[:APPROVAL_ARG_CHARS] + GLYPHS["ellipsis"]
            line.append(f"\n  {key} = ", PALETTE["dim"])
            line.append(shown, PALETTE["muted"])
        rest = len(items) - APPROVAL_ARG_LINES
        if rest > 0:
            line.append(
                f"\n  {GLYPHS['ellipsis']} {t('approval_more', n=rest)}",
                PALETTE["dim"],
            )
        # `y` and `n`/`Esc` are the keys; the words after them are the actions,
        # and they are the interface's (`ModelPicker._body`'s rule).
        line.append("\n")
        line.append("y ", PALETTE["dim"])
        line.append(t("approval_approve"), f"bold {PALETTE['green']}")
        line.append("   n/Esc ", PALETTE["dim"])
        line.append(t("approval_deny"), f"bold {PALETTE['red']}")
        return line

    def _decided_line(self) -> Text:
        line = Text()
        if self._answer:
            line.append(f"{GLYPHS['check']} ", f"bold {PALETTE['green']}")
            line.append(t("approval_approved"), f"bold {PALETTE['green']}")
        else:
            line.append(f"{GLYPHS['failed']} ", f"bold {PALETTE['red']}")
            line.append(t("approval_denied"), f"bold {PALETTE['red']}")
        line.append("  ", PALETTE["dim"])
        line.append(self._name, f"bold {PALETTE['text']}")
        return line


def _model_meta(choice: ModelChoice) -> str:
    """One model's facts, as the row's trailing note: what it costs and does.

    Two of the three words are the status bar's (`StatusBar.update_status`
    reads the same keys), which is the point: a model that reasons is the same
    fact in both places, and one word for it cannot drift into two.
    """
    parts = []
    if choice.context_window:
        parts.append(t("model_context", n=choice.context_window))
    if choice.thinking:
        parts.append(t("model_thinking"))
    if choice.vision:
        parts.append(t("model_vision"))
    return "  ".join(parts)


class StatusBar(Static):
    """One dim row: who you are, what is happening, and what the keys do."""

    def update_status(
        self,
        *,
        connection: str,
        agent: str = "",
        model: str = "",
        busy: bool = False,
        queued: int = 0,
        context_tokens: int = 0,
        context_window: int = 0,
        thinking: bool = False,
        vision: bool = False,
        tools: ToolCounts | None = None,
        servers: ServerCounts | None = None,
        connected: bool = True,
        connecting: bool = False,
        display_mode: str = "classic",
    ) -> None:
        parts: list[str] = []
        if agent:
            # `[` is escaped so a name from a config cannot inject markup.
            parts.append(f"[{PALETTE['muted']}]{agent.replace('[', '[[')}[/]")
        if not connected:
            # **A pending connection is not an error.**  Both states have no
            # connection, so both words are the bar's, but only the one that
            # was tried and failed wears red — a normal start in the error
            # colour reads as a startup failure nobody can find in a log.
            colour = PALETTE["dim"] if connecting else PALETTE["red"]
            # **A transport's words are not markup.**  `connection` is an
            # exception sentence; a `[/]` in one raised out of `update` and
            # killed the drain that was reporting the failure, and a `[bold]`
            # was swallowed so the reason read with words missing.
            parts.append(f"[{colour}]{connection.replace('[', '[[')}[/]")
        elif busy:
            parts.append(
                f"[{PALETTE['amber']}]{t('status_working')}{GLYPHS['ellipsis']}[/]"
            )
        # Messages the user has sent that have not had their turn yet.  Shown
        # because they are deliberately *not* in the transcript until they run:
        # a queued message appearing above the answer still being written would
        # misreport the order the turns actually happened in.
        if queued:
            parts.append(f"[{PALETTE['dim']}]{t('status_queued', n=queued)}[/]")
        if model:
            parts.append(f"[{PALETTE['dim']}]{model.replace('[', '[[')}[/]")

        # **Loaded against the catalogue, on one ask.**  The first number is
        # what the model's list holds; the second is every row the catalogue
        # has — skills and CLI entries included, and the rows of a server that
        # is down — and both are the hub's own answer to the last ask, not a
        # count this window keeps (`slife2.libs.turn.events.ToolsCounted`).
        # `total` of zero is "nobody has said yet" rather than an empty
        # catalogue: the hub always holds its own tools, so the bar says nothing
        # until it knows.
        if tools is not None and tools.total:
            label = t("status_tools_loaded", loaded=tools.loaded, total=tools.total)
            parts.append(f"[{PALETTE['dim']}]{label}[/]")

        # **The servers' fraction, beside the tools'.**  All the numbers are the
        # hub's answers to one kind of question, and a window that shows how
        # many tools exist but not whether the servers behind them are up
        # leaves the commonest "why is my tool missing" unasked.  One down
        # server is named; several are counted, because the bar is a row and
        # not a table.  A switched-off entry is out of the denominator:
        # somebody chose it, and counting it as unavailable would page them
        # about their own switch.
        if servers is not None and servers.wanted:
            label = t("status_servers", ready=servers.ready, total=servers.wanted)
            if servers.failed:
                if len(servers.failed_names) == 1:
                    label += f" {GLYPHS['failed']}{servers.failed_names[0]}"
                else:
                    label += f" {GLYPHS['failed']}{servers.failed}"
                colour = PALETTE["red"]
            elif servers.connecting:
                colour = PALETTE["amber"]
            else:
                colour = PALETTE["dim"]
            # A name is operator-written config, and Rich reads a `[` in one as
            # markup — the same escape the agent and model names take above.
            parts.append(f"[{colour}]{label.replace('[', '[[')}[/]")

        # What the model *is*, as opposed to what it is doing — which is why
        # these are dim words beside its name rather than coloured states:
        # `amber` means a turn is running, and a capability that was amber
        # whenever the model happened to reason would read as an activity.
        #
        # Both are worth the space.  Reasoning explains the pause before an
        # answer and the block above it, and vision is the one thing a person
        # has to know *before* typing — a picture the person names is either
        # going to work or be refused, and the config already knows which.
        if thinking:
            parts.append(
                f"[{PALETTE['dim']}]{GLYPHS['thinking']} {t('model_thinking')}[/]"
            )
        if vision:
            parts.append(f"[{PALETTE['dim']}]{GLYPHS['vision']} {t('model_vision')}[/]")

        # The *last model call's* tokens, not a running total and not the turn's
        # bill: what a context percentage is a percentage of is the conversation
        # as it now stands, and a sum over every call is a number that only ever
        # grows.  It moves once per call (`UsageReported`), so a turn that calls
        # tools several times does not hold the previous turn's figure until it
        # ends.
        #
        # Shown from zero when the model has a window, rather than appearing
        # with the first answer: an indicator that is absent until it has
        # something to say is one nobody knows is there, and the window is a
        # fact about the model rather than about the turn.
        if context_window:
            text, used = context_usage(context_tokens, context_window)
            colour = PALETTE["amber"] if used >= 80 else PALETTE["dim"]
            parts.append(f"[{colour}]{GLYPHS['up']} {text}[/]")
        elif context_tokens:
            # No window is configured for this model, and inventing one would
            # render a percentage that means nothing.
            parts.append(
                f"[{PALETTE['dim']}]{GLYPHS['up']} {t('tokens', n=context_tokens)}[/]"
            )
        # **Which display mode the window is in.**  It is a state rather than an
        # activity, so classic is dim and live wears the active colour the same
        # way an in-flight turn does.
        live_mode = display_mode == "live"
        parts.append(
            f"[{PALETTE['amber'] if live_mode else PALETTE['dim']}]"
            f"{t('status_mode_live' if live_mode else 'status_mode_classic')}[/]"
        )
        # Both spellings of the cancel, because they are not interchangeable:
        # the copy actions get first refusal on ctrl+c, and escape is the one
        # that stops the turn and cannot do anything else — nothing else claims
        # it, and it never quits.
        #
        # **What is named here is what reaches the app in every terminal, and
        # that is the whole test.**  ctrl+c is the one control key nothing
        # intercepts, and it is what a person reaches for to leave; ctrl+s is
        # for the switch, "s" for switch, and it is not ctrl+g because VS Code
        # keeps that one; ctrl+o is the picker, "o" for open, and no
        # terminal claims it.  Ctrl+Q would quit too — Textual binds it — and
        # it is deliberately not named: a terminal with flow control eats it as
        # XON, so the bar would be promising a key that arrives nowhere.  A bar
        # read by somebody whose key does nothing is worse than a bar that says
        # less.
        parts.append(
            f"[{PALETTE['dimmest']}]{GLYPHS['separator']} {t('status_keybinds')}[/]"
        )
        self.update("  ".join(parts))


#: One mark and colour per plan status.  **The status is the model's claim, not
#: the harness's measurement**, so `done` is muted rather than the green a tool
#: panel's verified result wears — a reader must not mistake "the model says
#: this is finished" for "this call returned".  `blocked` is the one that wants
#: the eye, and it is the only red.
PLAN_MARKS: dict[str, tuple[str, str]] = {
    plan.PENDING: (GLYPHS["todo"], PALETTE["dim"]),
    plan.ACTIVE: (GLYPHS["cursor"], PALETTE["amber"]),
    plan.DONE: (GLYPHS["check"], PALETTE["muted"]),
    plan.BLOCKED: (GLYPHS["failed"], PALETTE["red"]),
}


class PlanView(VerticalScroll):
    """The model's plan, as the model last wrote it: a strip above the prompt.

    **A claim, not a measurement.**  The four statuses are the model's own
    words; the harness stores and draws them and never derives one from a tool
    call — there is no mapping from a call to an item, and a returned call is
    not a finished step.  That is why `PLAN_MARKS` does not borrow the tool
    panel's verified `done`.

    **Two readers, one rule.**  `set_plan` is the opening read (a window's
    transcript, a watcher's snapshot); `observe` is the live turn event.  Both
    live here so the window and the watch screen cannot render one plan two
    ways.  A write is committed only when the call that made it succeeded: a
    refused write is a plan the server never stored, and drawing it would show
    a list the next turn will not be given.

    The strip is hidden when the plan is empty, and its text is model output —
    `Text`, never markup.

    **The strip scrolls, because its cap is a window rather than a clip.**  A
    plan may hold 24 items and the stylesheet shows eight rows; a `Static`
    capped in height measures only the cap, so the rows below it are outside
    its virtual size and nothing can bring them into view — the state
    `QuestionStrip` states for its own container.  The body is therefore a
    child inside this `VerticalScroll`, the `ToolCallWidget` arrangement, and
    the model's active step is reachable however far down the list it is.
    """

    def __init__(self) -> None:
        super().__init__()
        self._items: list[plan.PlanItem] = []
        #: A plan write's arguments, by call id, until its outcome arrives.  A
        #: start whose finish never comes leaves the old plan standing, which is
        #: the same answer a cancelled turn gets.  **Bounded to the turn in
        #: flight**: :meth:`settle` clears it wherever a turn ends, so a write
        #: the turn never finished cannot leak into the next one.
        self._started: dict[str, Any] = {}
        #: The drawn plan.  A child rather than this widget's own content,
        #: because a scroll container measures its children and has no content
        #: of its own (`QuestionStrip` says the same in as many words).
        self._body = Static(classes="plan-body")
        self.display = False

    def compose(self):
        yield self._body

    def set_plan(self, items: Any) -> None:
        """Draw this plan, or hide the strip when it is empty.

        The validation is `slife2.libs.turn.plan`'s: a list this build would not
        have written is a `PlanError`, and a caller that cannot place it keeps
        the plan it has.
        """
        self._items = plan.from_wire(items, where="the plan")
        self._refresh()

    def observe(self, event: object) -> None:
        """Take one turn event: a successful plan write becomes the strip."""
        if isinstance(event, ToolCallStarted) and event.name == plan.PLAN_WRITE:
            self._started[event.call_id] = event.arguments.get("items")
            return
        if isinstance(event, ToolCallFinished) and event.name == plan.PLAN_WRITE:
            raw = self._started.pop(event.call_id, None)
            if raw is None or not event.ok:
                return
            try:
                self.set_plan(raw)
            except plan.PlanError:
                # A display drops a line it cannot read; the opening read is the
                # recovery, and the last plan stands meanwhile.
                return

    def settle(self) -> None:
        """Drop the parked writes of a turn that ended without their outcomes.

        A parked write is a claim that an outcome is still coming, and a
        cancelled or failed turn stops sending them — the same stale claim a
        tool panel's "running" is, settled at the same seams
        (`ChatView.settle_tools`).  Left parked, the entry leaks for the
        session's life, and a later turn's reused call id pops it and draws a
        stale plan as a committed one.  The plan on screen is untouched: a
        write whose outcome never came leaves the old plan standing, which is
        the rule `observe` already keeps.
        """
        self._started.clear()

    def _refresh(self) -> None:
        if not self._items:
            self._items = []
            self._body.update("")
            self.display = False
            return
        self.display = True
        done = sum(1 for item in self._items if item["status"] == plan.DONE)
        line = Text()
        line.append(
            t("plan_header", done=done, total=len(self._items)),
            style=f"bold {PALETTE['muted']}",
        )
        for item in self._items:
            glyph, colour = PLAN_MARKS[item["status"]]
            line.append("\n")
            line.append(f"{glyph} ", colour)
            line.append(
                item["text"],
                PALETTE["text"]
                if item["status"] in (plan.ACTIVE, plan.BLOCKED)
                else PALETTE["muted"],
            )
        self._body.update(line)

    def plain_text(self) -> str:
        """What the strip shows, for a test that reads the screen."""
        return content_text(self._body.content)


class QuestionStrip(VerticalScroll):
    """The fixed slot an undecided question waits in.

    **A question is current state, not history.**  A picker mounted in the
    transcript scrolls away under the turn loop that keeps writing — the keys
    still reach it, but the list stops being readable, which is the one thing a
    question must not do.  So the picker waits here, out of the transcript's
    scroll; the loop's output lands above it and moves nothing.

    **Stacked above the plan strip, not in its place.**  The plan is the strip
    directly above the prompt; a question that pops up later stacks above it,
    and both stay visible.  The strip is hidden while no question is open, and
    only one question can be open at a time (the app's latches; a second
    `Ctrl+S`/`Ctrl+O` is ignored until the first is decided or cancelled).

    **The choice leaves no line of its own.**  `Ctrl+O` opens the watch screen,
    whose header names what is being watched; `Ctrl+S` ends in the server's
    own note; `Esc` closes the question silently.  This strip only ever holds
    the asking.

    **This is the scroller, not the picker.**  A `Static` capped in height
    cannot scroll its own text: the cap is what Textual measures, so the rows
    below it are not in its virtual size.  A `VerticalScroll` measures its
    children — the picker's full body — so the cap is a window and every row is
    reachable.  The picker keeps the cursor row in view through
    `keep_cursor_visible`.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.display = False
