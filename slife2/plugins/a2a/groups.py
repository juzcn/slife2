"""Named groups on the mesh: what a member knows, and what a wire event means.

A group is a **roster with an owner**, not a third network: its members are
the same agent names the mesh already addresses, and it rides the same
``event`` topic category.  What is new is that a group event is *directed* —
published to ``event/{org}/{unit}/member:<name>``, one topic per recipient —
so a non-member never receives the group's traffic and a member that missed an
earlier control event still has a fixed subscription to learn from the next
message.

**The state is the member's own.**  Each member persists a groups file under
its directory (``agents/<agent>/groups.yaml`` for the peer network, or the
subagent's directory for the local one), and every group event it receives is
applied to that copy.  There is no shared group database: a member learns the
roster from an owner's ``group_set`` or from the first message that names it.
QoS 0 means a missed control is ordinary, so the rules below are written to
converge from messages, not to assume every control arrived.

**A member has one store per network.**  The peer server and the local server
are two processes, and both keep groups for the same agent directory; one file
they both read once and rewrite whole would be a last-writer-wins overwrite
that resurrects whatever the other process just disbanded.  The file name
carries the network (`groups_file`), so each process is the only writer of its
own store.

**A gid names the group instance.**  Without it a delayed event could
resurrect a group a member left or the owner disbanded, and reusing a name
would be ambiguous.  A tombstone remembers ``(name, gid)`` for exactly the
transition where this member stopped belonging; only an owner's ``group_set``
(the re-invitation) clears it.

**What each event may change.**  Owner traffic is authoritative for the
roster and the owner; a plain member's message can never change membership.
A sender that is not in the local roster is dropped — that is the guard
against a member removed by a roster replacement continuing to inject into a
group it no longer belongs to.

The module deliberately knows nothing about FastMCP, the mesh or the server:
the mesh turns bytes into payloads (``parse_event``), the server applies them
to a :class:`GroupStore` and renders the accepted messages.  The policy lives
here, in one place, because it is the part that is hard to get right.
"""

from __future__ import annotations

import json
import logging
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from slife2.libs.host import statefile
from slife2.libs.host.config import REMOTE, Net
from slife2.libs.host.paths import agent_dir
from slife2.plugins.a2a.inbound_store import iso_now
from slife2.plugins.a2a.parts import MAX_FILES
from slife2.plugins.a2a.states import CONTROL_RE

logger = logging.getLogger(__name__)

#: The per-member file, under that member's own directory.  **The network is
#: part of the name** — see `groups_file`.
GROUPS_FILE = "groups.yaml"

#: The document's shape.  A version this build does not know is treated like
#: a corrupt file rather than guessed at.
SCHEMA_VERSION = 1

#: Wire kinds carried in an event payload's ``kind`` field.  ``group_message``
#: is also the marker's ``type``; the control kinds never reach a conversation.
GROUP_MESSAGE = "group_message"
KIND_SET = "group_set"
KIND_LEAVE = "group_leave"
KIND_DISBANDED = "group_disbanded"
GROUP_KINDS = (KIND_SET, KIND_LEAVE, KIND_DISBANDED)
WIRE_KINDS = (GROUP_MESSAGE, *GROUP_KINDS)

#: Bounds.  A group is a conversation among agents, not a directory: the cap
#: is far past any roster a person would read and keeps one fan-out bounded.
MAX_GROUP_NAME = 64
MAX_MEMBER_NAME = 128
MAX_MEMBERS = 64
MAX_TOMBSTONES = 256
MAX_GID = 64

#: Characters a topic segment cannot carry (the member topic embeds the name)
#: and a channel cannot carry (the channel is ``<group_channel>:<group>:<sender>``).
#: Group names additionally refuse ``:``; member names are allowed to have one
#: because the channel parser only splits the group off.
_TOPIC_FORBIDDEN = frozenset("/+#")


class GroupError(ValueError):
    """A group operation the caller asked for that cannot be done."""


def groups_file(net: Net) -> str:
    """The file one member's groups on *net* live in.

    **The peer network keeps the name the file has always had**, and every
    other network prefixes it with its own `Net.key` (`subagent-groups.yaml`).
    The two plugin processes both serve one member's directory, so a single
    shared file would be read once into two in-memory stores and rewritten
    whole by each — the last save wins, and a group the other process just
    disbanded comes back with that process's next write.  A file per network
    makes each process the only writer of its own groups.
    """
    return GROUPS_FILE if net.key == REMOTE.key else f"{net.key}-{GROUPS_FILE}"


def groups_path(agent: str, subagent: str = "", *, net: Net) -> Path:
    """The file one member keeps its groups in on *net*: its own directory.

    *net* is required: the one file both networks shared is the bug this
    parameter exists to prevent, and a default would let a new caller fall
    back into it.
    """
    return agent_dir(agent, subagent) / groups_file(net)


def valid_member_name(name: object) -> bool:
    """Whether *name* can be an MQTT topic segment and a group's member.

    A member name is used verbatim in ``event("member:<name>")``, so ``/``,
    ``+``, ``#`` and NUL cannot appear.  Control characters are refused for the
    same reason every other wire-derived name is scrubbed: the name reaches a
    channel, a marker and a log.
    """
    return _valid_name(name, MAX_MEMBER_NAME, extra="")


def unaddressable(name: object) -> GroupError:
    """The refusal a name that is not a member name gets.

    One sentence for every gate that checks one — the roster a `group_set`
    asks for and the mesh's fan-out — because the model reads the same claim
    about the same name whichever gate refused it.
    """
    return GroupError(f"{name!r} is not a member name this network can address.")


def valid_group_name(name: object) -> bool:
    """Whether *name* can be a group name.

    ``:`` is additionally refused: a group channel is
    ``<group_channel>:<group>:<sender>``, and a colon in the group would make
    the reader's split ambiguous.  Group names are not topic segments, so the
    MQTT wildcard characters are refused only because they would be confusing
    in a name rather than because a broker would reject them.
    """
    return _valid_name(name, MAX_GROUP_NAME, extra=":")


def _valid_name(name: object, limit: int, *, extra: str) -> bool:
    if not isinstance(name, str):
        return False
    if not name or name != name.strip() or len(name) > limit:
        return False
    if CONTROL_RE.search(name):
        return False
    if any(character in name for character in _TOPIC_FORBIDDEN):
        return False
    return not any(character in name for character in extra)


def clean_members(owner: str, members: Iterable[str]) -> tuple[str, ...]:
    """The roster a ``group_set`` asks for, validated and in caller order.

    The owner is a member whether or not it was named, and it is first: the
    roster's order is meaningful (it is how an owner's departure chooses the
    next owner), so the caller's order is kept for everyone else rather than
    sorted.
    """
    if not valid_member_name(owner):
        raise unaddressable(owner)
    found: list[str] = [owner]
    seen = {owner}
    for raw in members:
        if not isinstance(raw, str):
            raise GroupError(f"{raw!r} is not a member name.")
        name = raw.strip()
        if not valid_member_name(name):
            raise unaddressable(name)
        if name in seen:
            continue
        seen.add(name)
        found.append(name)
    if len(found) > MAX_MEMBERS:
        raise GroupError(
            f"a group holds at most {MAX_MEMBERS} members; this one names {len(found)}."
        )
    return tuple(found)


# ── The vocabulary a group message wears ───────────────────────────────


def group_marker(net: Net, sender: str, group: str, owner: str) -> str:
    """The envelope a group message opens with, in *net*'s group vocabulary.

    ``[PeerAgentGroup:{"from": "alice", "group": "builders", "owner": "alice",
    "type": "group_message"}] `` or the local network's
    ``[SubagentGroup:…]``.

    **The roster is deliberately not here.**  Viewing the members is a separate
    read (`group_member_list`), as it is in a chat app: a large group would otherwise
    repeat every name in every message, in every member's context.  The wire
    payload still carries the roster (`mesh.group_fanout`) because membership
    has to converge from traffic; this marker is only the subset a conversation
    reads.

    ``from`` is the sender, the same key every other marker uses, and never
    ``agent_name``, which is the receiver's own identity.
    """
    payload = {
        "from": sender,
        "group": group,
        "owner": owner,
        "type": GROUP_MESSAGE,
    }
    return f"{net.group_marker}{json.dumps(payload, ensure_ascii=False)}] "


def group_channel_for(net: Net, group: str, sender: str) -> str:
    """The channel a group turn arrived on: ``<group_channel>:<group>:<sender>``."""
    return f"{net.group_channel}:{group}:{sender}"


# ── The event, and what it is allowed to change ─────────────────────────


@dataclass(frozen=True)
class Group:
    """One group as this member knows it."""

    name: str
    owner: str
    #: Roster order is meaningful: an owner's departure hands the group to
    #: the first remaining member in this order.
    members: tuple[str, ...]
    gid: str
    updated: str = ""


@dataclass(frozen=True)
class GroupEvent:
    """One validated group wire event."""

    kind: str
    sender: str
    group: str
    owner: str
    gid: str
    members: tuple[str, ...]
    text: str = ""
    #: File parts the sender published with the message.  A group has no task
    #: id, so ``event_id`` is the batch name every recipient stores under.
    files: tuple[dict[str, Any], ...] = ()
    event_id: str = ""


@dataclass(frozen=True)
class EventResult:
    """What applying one event means for its receiver.

    ``deliver`` is true only for an accepted ``group_message`` that belongs in
    the conversation.  ``changed`` is true when the persisted store must be
    rewritten.
    """

    deliver: bool = False
    changed: bool = False


def _roster(owner: str, raw_members: object) -> tuple[str, ...] | None:
    """One event's or one file's member list, or `None` when it is not one.

    **One validation for the two readers** — the wire parser and the groups
    file.  They had copies whose checks were ordered differently: the parser
    refused more than `MAX_MEMBERS` *raw* entries before de-duplicating, the
    loader de-duplicated first.  A 65-entry roster reducing to 64 therefore
    loaded and was dropped again on the same roster sent as a `group_set`.
    """
    if not isinstance(raw_members, list) or not raw_members:
        return None
    members: list[str] = []
    for raw in raw_members:
        if not isinstance(raw, str) or not valid_member_name(raw):
            return None
        if raw not in members:
            members.append(raw)
    if owner not in members or len(members) > MAX_MEMBERS:
        return None
    return tuple(members)


def _file_parts(raw: object) -> tuple[dict[str, Any], ...] | None:
    """The file parts a group message carries, or None when the shape is bad.

    Same validation as a direct message's parts: a mapping with ``raw`` or
    ``url``.  The bytes themselves are the store's to judge, but a part that is
    not even a file part must not reach one.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list) or len(raw) > MAX_FILES:
        return None
    found: list[dict[str, Any]] = []
    for part in raw:
        if not isinstance(part, dict):
            return None
        if not (isinstance(part.get("raw"), str) or isinstance(part.get("url"), str)):
            return None
        found.append(part)
    return tuple(found)


def parse_event(data: Mapping[str, Any]) -> GroupEvent | None:
    """Validate one raw event payload, or answer ``None``.

    Every field that reaches a store, a channel or a marker is checked here,
    before anything else reads it.  The shape differences between the kinds
    are load-bearing: a ``group_set`` must come from the owner, a
    ``group_leave``'s sender is no longer in the roster, and a
    ``group_message`` must come from a member and carry text.
    """
    kind = data.get("kind")
    if kind not in WIRE_KINDS:
        return None
    sender = data.get("sender")
    group = data.get("group")
    owner = data.get("owner")
    gid = data.get("gid")
    raw_members = data.get("members")
    text = data.get("text", "")
    event_id = data.get("event_id", "")
    raw_parts = data.get("parts", [])
    if not isinstance(sender, str) or not valid_member_name(sender):
        return None
    if not isinstance(group, str) or not valid_group_name(group):
        return None
    if not isinstance(owner, str) or not valid_member_name(owner):
        return None
    if not isinstance(gid, str) or not gid or len(gid) > MAX_GID:
        return None
    if not isinstance(event_id, str) or len(event_id) > MAX_GID:
        return None
    files = _file_parts(raw_parts) if kind == GROUP_MESSAGE else ()
    if files is None:
        return None
    members = _roster(owner, raw_members)
    if members is None:
        return None
    if kind == GROUP_MESSAGE:
        if not isinstance(text, str):
            return None
        if not text and not files:
            return None
        if sender not in members:
            return None
    elif kind == KIND_SET:
        if sender != owner:
            return None
    elif kind == KIND_LEAVE:
        if sender in members:
            return None
    elif kind == KIND_DISBANDED:
        if sender != owner:
            return None
        text = ""
    else:  # pragma: no cover - WIRE_KINDS is exhaustive above
        return None
    if not isinstance(text, str):
        return None
    return GroupEvent(
        kind=kind,
        sender=sender,
        group=group,
        owner=owner,
        gid=gid,
        members=members,
        text=text,
        files=files,
        event_id=event_id,
    )


def apply_event(store: GroupStore, event: GroupEvent, me: str) -> EventResult:
    """Apply one event to *store*, with *me* as the receiving member.

    The rules are in the module docstring; the shape here is one branch per
    kind, and each branch answers two questions: does this member still belong,
    and does the roster/owner need to change?
    """
    existing = store.groups.get(event.group)
    if event.kind == GROUP_MESSAGE:
        return _apply_message(store, existing, event, me)
    if event.kind == KIND_SET:
        return _apply_set(store, existing, event, me)
    if event.kind == KIND_LEAVE:
        return _apply_leave(store, existing, event, me)
    return _apply_disbanded(store, existing, event)


def _apply_message(
    store: GroupStore,
    existing: Group | None,
    event: GroupEvent,
    me: str,
) -> EventResult:
    if existing is None:
        if store.is_tombstoned(event.group, event.gid):
            return EventResult()
        if me not in event.members:
            return EventResult()
        store.learn(event)
        return EventResult(deliver=True, changed=True)

    if event.sender == event.owner:
        # The sender claims to be the owner.  That is authoritative only when
        # it is the owner we know, or when the owner we know has left the
        # roster this message carries (a transfer this receiver missed).
        if existing.owner != event.sender and existing.owner in event.members:
            return EventResult()
        if event.gid != existing.gid and existing.owner in event.members:
            return EventResult()
        if me not in event.members:
            store.forget(existing)
            return EventResult(changed=True)
        changed = (
            event.gid != existing.gid
            or event.owner != existing.owner
            or event.members != existing.members
        )
        if changed:
            store.learn(event)
        return EventResult(deliver=True, changed=changed)

    # **A plain member may speak, but may change nothing** — and that includes
    # the roster the message carries.  The members list is the sender's view,
    # not an instruction: reading it would let any member add a name, or omit
    # this receiver and evict it, which is the membership change the module
    # docstring says only owner traffic may make.  A roster the owner changed
    # reaches this member with the owner's own next message (or a `group_set`),
    # which is the authority this rule trades convergence for.
    if event.gid != existing.gid or event.owner != existing.owner:
        return EventResult()
    if event.sender not in existing.members:
        return EventResult()
    if me not in existing.members:
        # The store held a group this member is not in — a state no event of
        # this build writes, and one to clean up rather than deliver from.
        store.forget(existing)
        return EventResult(changed=True)
    return EventResult(deliver=True)


def _apply_set(
    store: GroupStore,
    existing: Group | None,
    event: GroupEvent,
    me: str,
) -> EventResult:
    if existing is None:
        if me not in event.members:
            return EventResult()
        # **A `group_set` is the one event that may clear a tombstone.**  The
        # sender is the owner (parse enforces it), so this is either a new
        # group or a re-invitation of a member who left; `learn` clears the
        # `(name, gid)` that a plain message is not allowed to bypass.
        store.learn(event)
        return EventResult(changed=True)

    if event.sender != existing.owner and existing.owner in event.members:
        # A member cannot seize a group while the owner it knows is still in
        # it.  The one exception is catch-up after a lost transfer: the owner
        # this receiver recorded is absent from the roster the sender names.
        return EventResult()

    if me not in event.members:
        store.forget(existing)
        return EventResult(changed=True)

    changed = (
        event.gid != existing.gid
        or event.owner != existing.owner
        or event.members != existing.members
    )
    if changed:
        store.learn(event)
    return EventResult(changed=changed)


def _apply_leave(
    store: GroupStore,
    existing: Group | None,
    event: GroupEvent,
    me: str,
) -> EventResult:
    if existing is None or event.gid != existing.gid:
        return EventResult()
    if event.sender not in existing.members:
        return EventResult()

    if event.sender == existing.owner:
        # The departing owner computed the successor; require it to name one.
        if event.owner == event.sender or event.owner not in event.members:
            return EventResult()
        owner = event.owner
    else:
        # A plain member's leave removes only that member.  The owner change
        # is accepted only as catch-up, when the recorded owner is gone from
        # the roster the event carries.
        if event.owner != existing.owner and existing.owner in event.members:
            return EventResult()
        owner = event.owner

    remaining = tuple(member for member in existing.members if member != event.sender)
    if not remaining:
        store.forget(existing)
        return EventResult(changed=True)
    if me not in remaining:
        store.forget(existing)
        return EventResult(changed=True)
    if owner not in remaining:
        # A roster that does not contain the owner it names is not one this
        # member can persist; a stale transfer is the ordinary cause.
        return EventResult()

    # The sender leaving always changes the roster; a transfer changes the
    # owner with it.  Both go through one write.
    store.set_roster(existing.name, owner, remaining)
    return EventResult(changed=True)


def _apply_disbanded(
    store: GroupStore,
    existing: Group | None,
    event: GroupEvent,
) -> EventResult:
    if existing is None or event.gid != existing.gid:
        return EventResult()
    if event.sender != existing.owner:
        return EventResult()
    store.forget(existing)
    return EventResult(changed=True)


# ── The file ────────────────────────────────────────────────────────────


@dataclass
class GroupStore:
    """One member's groups, and the file they are written to.

    ``path`` is ``None`` for the in-memory store a test or a directly built
    :class:`~slife2.plugins.a2a.server.Session` gets; :meth:`save` then does
    nothing.  The plugin's real session loads the member's file.
    """

    path: Path | None = None
    groups: dict[str, Group] = field(default_factory=dict)
    #: ``(name, gid)`` this member has left, been removed from, or seen
    #: disbanded.  Bounded insertion-ordered list; the oldest goes first.
    tombstones: list[tuple[str, str]] = field(default_factory=list)
    #: Why the file could not be read, or could not be quarantined.  While this
    #: is set, **every group tool refuses**: the groups are not "none", they are
    #: a file that needs repairing, and a read that answered an empty list would
    #: be damage read as absence.  A `load_error` naming a preserved copy is the
    #: one fact the `.corrupt` file and the refusal share; a second boolean said
    #: the same thing to nobody in production.
    load_error: str = ""

    @classmethod
    def load(cls, path: Path | None) -> GroupStore:
        """Read *path*, or answer an empty store with the reason it is empty."""
        store = cls(path=path)
        if path is None or not path.is_file():
            return store
        try:
            raw = statefile.reader().load(path.read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001 - any unreadable file is one answer
            return store._quarantine(f"{type(e).__name__}: {e}")
        if not isinstance(raw, Mapping) or raw.get("version") != SCHEMA_VERSION:
            return store._quarantine("not a groups document this build understands")
        groups = raw.get("groups")
        if groups is None:
            groups = {}
        if not isinstance(groups, Mapping):
            return store._quarantine("the groups entry is not a mapping")
        for name, entry in groups.items():
            group = _group_from_yaml(name, entry)
            if group is None:
                # **One unreadable entry is damage to the file, not a group to
                # skip.**  The file is machine-written, so an entry this build
                # cannot read is a file this build did not write; carrying on
                # would drop the group from `store.groups`, and the next
                # successful save would erase it from disk (SDD Appendix C: a
                # value that cannot be read is not a value that is absent).
                return store._quarantine(
                    f"the group entry {name!r} is not a group this build understands"
                )
            store.groups[group.name] = group
        damage = store._load_tombstones(raw.get("tombstones"))
        if damage:
            return store._quarantine(damage)
        return store

    def _quarantine(self, reason: str) -> GroupStore:
        """Preserve the bytes of a file this build cannot read, and **refuse**.

        **Damage is not "no groups".**  The file is set aside as ``.corrupt``
        so its bytes survive, but the store is not usable: every group tool
        raises `load_error`, naming the preserved file and the repair.  A read
        that answered an empty list would tell the model the conversation has
        no groups, which is a fact the damage did not make (SDD Appendix C).

        The one quarantine slot is not overwritten: a second corruption leaves
        the first preserved copy alone and keeps this file in place, still
        refusing.  Either way `load_error` is set, so nothing writes over the
        bytes that still hold the operator's groups.

        **Nothing partial is served.**  A file is one document, and the entries
        read before the damage are not a document this build trusts; keeping
        them would let a caller that skipped `load_error` answer from half a
        file.
        """
        assert self.path is not None
        self.groups.clear()
        self.tombstones.clear()
        corrupt = self.path.with_name(self.path.name + ".corrupt")
        try:
            # **One quarantine slot is not a licence to overwrite it.**  A
            # second corruption would replace the first preserved copy, which
            # is the one file the person can still recover the older groups
            # from; leaving this file in place and refusing mutations keeps
            # both on disk.
            if corrupt.exists():
                raise OSError(
                    f"{corrupt} already holds the copy preserved by an earlier "
                    f"corruption"
                )
            self.path.replace(corrupt)
        except OSError as e:
            self.load_error = (
                f"{self.path} could not be read ({reason}) and could not be moved "
                f"aside ({e}); fix or remove it before using groups."
            )
            logger.error("a2a_groups_unrecoverable path=%s: %s", self.path, e)
            return self
        self.load_error = (
            f"the groups file at {self.path} could not be read ({reason}); it was "
            f"preserved as {corrupt} — repair or remove it before using groups"
        )
        logger.error("a2a_groups_quarantined path=%s: %s", self.path, self.load_error)
        return self

    def _load_tombstones(self, raw: Any) -> str | None:
        """Read the tombstones, or answer why the file is not one this build wrote.

        Tombstones are machine-written too (`_payload`), so a wrong shape is
        damage like an unreadable group entry: skipping it would resurrect a
        group this member left, or lose the departure it is still owed.  The
        answer is the quarantine's reason rather than a silent `None`.
        """
        if raw is None:
            return None
        if not isinstance(raw, list):
            return "the tombstones entry is not a list"
        for entry in raw:
            if not isinstance(entry, Mapping):
                return "a tombstone is not a mapping"
            name = entry.get("name")
            gid = entry.get("gid")
            if not (isinstance(name, str) and isinstance(gid, str) and name and gid):
                return "a tombstone does not name a group and its gid"
            self.tombstones.append((name, gid))
        del self.tombstones[:-MAX_TOMBSTONES]
        return None

    def save(self) -> None:
        """Write the whole store, atomically.  A store with no path is memory."""
        if self.path is None:
            return
        if self.load_error:
            raise GroupError(self.load_error)
        statefile.write(self.path, self._payload())

    def _payload(self) -> dict[str, Any]:
        return {
            "version": SCHEMA_VERSION,
            "groups": {
                name: {
                    "gid": group.gid,
                    "owner": group.owner,
                    "members": list(group.members),
                    "updated": group.updated,
                }
                for name, group in sorted(self.groups.items())
            },
            "tombstones": [{"name": name, "gid": gid} for name, gid in self.tombstones],
        }

    def get(self, name: str) -> Group | None:
        return self.groups.get(name)

    def learn(self, event: GroupEvent) -> None:
        """Record the roster an event carries, clearing its tombstone."""
        self.groups[event.group] = Group(
            name=event.group,
            owner=event.owner,
            members=event.members,
            gid=event.gid,
            updated=iso_now(),
        )
        self.clear_tombstone(event.group, event.gid)

    def set_roster(self, name: str, owner: str, members: Iterable[str]) -> Group:
        """Replace a group's owner and roster, keeping its gid.

        The gid names the instance, not the roster: an owner's departure hands
        the group to a successor without making it a different group.
        """
        current = self.groups[name]
        self.groups[name] = Group(
            name=name,
            owner=owner,
            members=tuple(members),
            gid=current.gid,
            updated=iso_now(),
        )
        return self.groups[name]

    def forget(self, group: Group) -> None:
        """Drop a group this member no longer belongs to, and remember its gid."""
        self.groups.pop(group.name, None)
        self.add_tombstone(group.name, group.gid)

    def add_tombstone(self, name: str, gid: str) -> None:
        if (name, gid) in self.tombstones:
            return
        self.tombstones.append((name, gid))
        del self.tombstones[:-MAX_TOMBSTONES]

    def is_tombstoned(self, name: str, gid: str) -> bool:
        return (name, gid) in self.tombstones

    def clear_tombstone(self, name: str, gid: str) -> None:
        if (name, gid) in self.tombstones:
            self.tombstones.remove((name, gid))

    def new_gid(self) -> str:
        return uuid.uuid4().hex


def _group_from_yaml(name: object, entry: object) -> Group | None:
    """One stored group, or ``None`` when the entry is not usable."""
    if not isinstance(name, str) or not valid_group_name(name):
        return None
    if not isinstance(entry, Mapping):
        return None
    owner = entry.get("owner")
    gid = entry.get("gid")
    raw_members = entry.get("members")
    updated = entry.get("updated", "")
    if not isinstance(owner, str) or not valid_member_name(owner):
        return None
    if not isinstance(gid, str) or not gid or len(gid) > MAX_GID:
        return None
    members = _roster(owner, raw_members)
    if members is None:
        return None
    if not isinstance(updated, str):
        updated = ""
    return Group(
        name=name,
        owner=owner,
        members=members,
        gid=gid,
        updated=updated,
    )
