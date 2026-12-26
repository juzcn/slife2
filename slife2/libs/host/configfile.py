"""Writing `slife2.yaml` — the one place that edits the operator's file.

**A library, and not a plugin, by the test `SDD` §2.4 states**: it holds a
file and nothing else, and a file needs no process — "one writer is what a SQLite
lock already is", which is the same reason `slife2.libs.store.db` is imported rather than
asked.  What imports it is the four plugins that own a section: `mcp:` by
`slife2-mcp-tools`, `rest-api:` by `slife2-restapi-tools`, `cli:` by
`slife2-cli`, `skills:` by `slife2-skills`.  Each one edits the section it
already reads, and none of them knows anything about the others' — which is why
this module takes a *section name* rather than knowing what a tool server is.
The validating is `slife2.libs.host.config`'s (`_tool_server`, `_cli_tool`), and it stays
there: a library that knew the sections would be a second place that knows the
config's shape.

**The comment preservation is not decoration.**  `pyproject.toml` claims ruamel
for exactly this — "so a rewrite does not eat the file's explanation of itself"
— and until this module existed that claim had never been tested, because
nothing in slife2 had ever written the file: `slife2.libs.host.config` opens it with
`YAML(typ="safe")`, which drops comments on the floor.  So this one loads the
document in round-trip mode and edits it *as a document*: a key added under
`mcp:` is a key added to the mapping that is already there, and every comment
around it stays where the operator put it.

**A write is validated by the reader before it counts.** The rendered document
is staged beside the file and the whole staged copy goes back through
`slife2.libs.host.config.load`; only a candidate the loader accepts is renamed
onto the path.  A file it refuses is never published, so there is nothing to
roll back and no window in which a refused config is on disk.  The alternative
— trusting the edit — fails one process later, at the next start, in a process
that has no idea an edit happened; and the entry that produced it (a `mcp:`
entry with neither `command` nor `url`, say) would be one the tool reported as
written.

**The lock is the kernel's**, from `slife2.libs.host.runtime.exclusive`: the four plugins
are four processes and two of them can write at once, so a read-modify-write
window has to be held across processes.  Nothing hand-rolled here decides
whether a lock is stale — see `exclusive`'s own docstring for why that matters.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Collection, Mapping
from io import StringIO
from pathlib import Path
from typing import Any, cast

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq
from ruamel.yaml.error import StringMark, YAMLError
from ruamel.yaml.tokens import CommentToken

import slife2.helpers.timeouts as _T
from slife2.libs.host.config import Config, ConfigError, find_config_path, load
from slife2.libs.host.paths import replace_file, stage
from slife2.libs.host.runtime import config_key, exclusive

logger = logging.getLogger(__name__)


def _yaml() -> YAML:
    """The round-trip loader, set up to edit `slife2.yaml` without reformatting it.

    `typ="rt"` is what keeps comments, quote styles and key order.  Each of the
    four settings below undoes a ruamel default that is wrong for this file;
    they were arrived at by measurement against configs that are 65–77% comments
    and just as Chinese:

    - **preserve_quotes** — the file's own quote style survives a rewrite.
    - **allow_unicode** — without it non-ASCII is dumped as `\\uXXXX`, so every
      Chinese description in `slife2.yaml` would change character on the first
      write that touched anything near it.
    - **width** — ruamel wraps at 80 columns and will break a long scalar inside
      the string.  The value survives; the file churns on every write.
    - **indent** — the style the file already uses: two-space mappings, sequence
      dashes indented two under their own key.  This is also what a *new* key is
      emitted with, which is why it has to agree with the file rather than with
      ruamel.
    """
    yaml = YAML(typ="rt")
    yaml.preserve_quotes = True
    yaml.allow_unicode = True
    yaml.width = 4096
    yaml.indent(mapping=2, sequence=4, offset=2)
    return yaml


def _document(text: str, path: Path) -> CommentedMap:
    """Parse the file into an editable document.

    A mapping is required and nothing else is tolerated: everything below is
    "reach into this section by name", and a file that is a list, or empty, has
    no section to reach into — said here rather than at the first `KeyError`.
    """
    if not text.strip():
        return CommentedMap()
    try:
        document = _yaml().load(text)
    except YAMLError as exc:
        raise ConfigError(f"{path} is not YAML: {exc}") from exc
    if document is None:
        return CommentedMap()
    if not isinstance(document, dict):
        raise ConfigError(f"{path} is not a mapping, so it has no sections")
    # `rt` mode builds every mapping as a CommentedMap, so the shape check above
    # has proved the concrete type too — which a plain `isinstance(…, dict)`
    # widens back out of.
    return cast(CommentedMap, document)


def _render(document: CommentedMap) -> str:
    stream = StringIO()
    _yaml().dump(document, stream)
    return stream.getvalue()


def _stage(path: Path, text: str) -> Path:
    """Write *text* beside *path*, flushed and with the file's mode; answer it.

    A temp file in the same directory, so the rename that follows is atomic on
    the filesystem the file lives on and a reader sees the old document or the
    new one.  The write itself is `slife2.libs.host.paths.stage`'s; what is this
    caller's is the mode, copied from the file being replaced because `mkstemp`
    creates `0600`, which would silently tighten a config somebody had made
    group-readable.
    """
    tmp = stage(path, text)
    if path.exists():
        try:
            os.chmod(tmp, path.stat().st_mode & 0o7777)
        except OSError as exc:
            # **Said out loud, because the mode is a promise this makes.**
            # SDD §11.8 states the swap as preserving the file's mode;
            # swallowing this left the config at `mkstemp`'s `0600`, which
            # *tightens* a file somebody had made group-readable — an
            # unreadable config for another user of the same machine, and
            # nothing anywhere to say why (SDD Appendix C).
            logger.warning("%s: the file's mode was not kept: %s", path, exc)
    return tmp


def _edit(
    path: Path,
    mutate: Callable[[CommentedMap], None],
    check: Callable[[Config], None] | None = None,
) -> None:
    """One locked, validated read-modify-write of the config file.

    Everything that writes goes through here, so the four properties a config
    edit needs — held across processes, comment-preserving, atomic, and refused
    by the loader if it produced nonsense — are stated once.

    `check` is the caller's own judge, run on the parsed config *inside the
    lock* and before the write counts.  `load` alone accepts things that are
    only wrong in the light of a section's meaning — a `default:` naming no
    model is a valid string — so a caller that knows its value passes a
    predicate here, and it must raise `ConfigError` to refuse.

    **The candidate is judged before it is published.**  The file used to be
    swapped in first and rolled back when the loader refused it, which put the
    refused document on disk for the window between the two swaps — and on
    Windows the rollback itself could be refused by a reader holding the file
    it was restoring.  Instead the rendered text is staged beside the file, the
    staged copy is loaded — same directory, so the home's `context.yaml` and
    every relative resolution are the ones the installed file would get — and
    only a candidate the loader (and `check`) accept is renamed onto the path.  A refused edit
    therefore never touches the file at all.
    """
    with exclusive(config_key(path), timeout=_T.timeouts.storage.filelock):
        before = path.read_text(encoding="utf-8") if path.exists() else ""
        document = _document(before, path)
        mutate(document)
        text = _render(document)
        if text == before:
            # An edit that found nothing to change — a `remove` of an entry that
            # was not there — is not a write.  Rewriting the same bytes would
            # only move the file's mtime and make a reader think something
            # happened.
            return
        staged = _stage(path, text)
        try:
            # The reader is the judge: an entry this refuses is one the next
            # `slife2` would fail to start on, so it must never be published.
            config = load(staged)
            if check is not None:
                check(config)
        except Exception as exc:
            with contextlib.suppress(OSError):
                staged.unlink()
            # The judge can refuse with more than `ConfigError`: `load` resolves
            # a `skills:` entry's environment eagerly, and a keyring that refuses
            # mid-session raises its own error.  Whatever the refusal, an edit
            # that did not validate is not an edit that happened — and the file
            # it would have replaced is still exactly as it was.
            if isinstance(exc, ConfigError):
                raise ConfigError(f"refused, so nothing was written: {exc}") from exc
            raise
        try:
            replace_file(staged, path)
        except BaseException:
            with contextlib.suppress(OSError):
                staged.unlink()
            raise


def read_section(
    section: str,
    *,
    skip: Collection[str] = (),
    path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """One section as the *file* has it, as plain Python, secrets unresolved.

    **`skip` names the section's scalars, not its entries.**  `providers:` has
    one — `default:` — and it sits beside the provider entries it chooses
    between; reading it as an entry would refuse a perfectly good section.
    The entries themselves are still mappings, and a value that is not one is
    still refused.

    **The listing tools read this rather than the settings they hold**, and the
    difference is a leak: `ToolServerSettings.env` may hold a literal secret, and
    `resolved_env` materialises every ``${VAR}`` when a connection is made — so
    an answer built from the settings could print the operator's credential
    into the conversation and the transcript.  What a person wrote is
    `${SERPER_API_KEY}`, and that is what a listing shows.

    Plain Python and not a round-trip document because this is a *read*: nothing
    here is written back, and a caller returning it from a tool needs something
    FastMCP can serialise.

    **A section this cannot read is refused, and not answered as empty.**  The
    reader is `slife2.libs.host.config`, and a section that is not a mapping is a
    `ConfigError` there rather than an empty section — so answering `{}` here
    would be this function disagreeing with the one that decides whether the
    system starts, and disagreeing *quietly*: a listing tool would report a
    section that has four entries as one that has none, and the operator would
    see the truth only on the next start.  Reading a value that is not there as
    a value that is empty is the first deformation in SDD Appendix C, and the
    listing tools are exactly where it does the most damage — the model is told
    about a config nobody has.
    """
    target = path or config_path()
    document = _read(target)
    values = document.get(section)
    if values is None:
        return {}
    if not isinstance(values, dict):
        raise ConfigError(
            f"{target}: `{section}:` is not a mapping, so nothing under it can "
            "be read. Fix the section, or take it out."
        )
    entries: dict[str, dict[str, Any]] = {}
    for name, entry in values.items():
        if str(name) in skip:
            continue
        if not isinstance(entry, dict):
            raise ConfigError(
                f"{target}: `{section}.{name}:` is not a mapping. Reading it as "
                "an entry that is not there is what hides it."
            )
        entries[str(name)] = dict(entry)
    return entries


def read_providers(*, path: Path | None = None) -> dict[str, dict[str, Any]]:
    """The `providers:` entries — `default` is the section's scalar, not one."""
    return read_section("providers", skip=("default",), path=path)


def config_path() -> Path:
    """`slife2.yaml`, or the reason there is nothing to edit.

    **A missing file is refused rather than created**, and that is the whole of
    what this function is for.  A home runs on its config and `load` refuses one
    without it (SDD Appendix C), so a file invented here to hold the single
    section an edit names would be a config this process made up: everything
    the home's operator had said would be missing from it, over an edit that
    reported success.  The answer is the loader's own sentence — the file is
    named, and so is what to do about it.
    """
    return find_config_path()


def _section(
    document: CommentedMap, section: str, *, create: bool = True
) -> CommentedMap | None:
    """The top-level mapping *section*, created when it is missing.

    **A malformed value is refused and not replaced.**  It used to be replaced
    by an empty mapping, on the argument that every caller has already decided
    to write here and that the reader is the one to complain — and the reader
    does (`slife2.libs.host.config` refuses a section that is not a mapping), but that is
    a complaint at the *next start* about a value this call has already
    destroyed.  The operator's `mcp: "oops"` became `mcp: {}` on the way past,
    and the tool that did it reported success; the write is refused now, naming
    the section, because a value that cannot be read is not a value that is
    absent (SDD Appendix C) — and the one place that difference is *data loss*
    rather than a wrong answer is here.
    """
    current = document.get(section)
    if isinstance(current, dict):
        return cast(CommentedMap, current)
    if current is not None:
        raise ConfigError(
            f"`{section}:` is not a mapping, so there is nothing to write an "
            "entry into — writing one would replace what is there. Fix the "
            "section, or take it out."
        )
    if not create:
        return None
    current = CommentedMap()
    document[section] = current
    return current


def _without_empties(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Drop the fields that say nothing.

    `None` (the caller did not supply it) and the empty string, list and mapping
    are four spellings of "no value", and an entry that keeps them is noise in a
    file people read and hand-edit — `url: ''` also reads as a claim that there
    *is* a URL.  What survives is what the entry actually says.
    """
    return {
        key: value
        for key, value in entry.items()
        if value is not None and value != "" and value != [] and value != {}
    }


def upsert(
    section: str, name: str, entry: Mapping[str, Any], *, path: Path | None = None
) -> None:
    """Write *entry* under *section* → *name*, replacing what is there.

    **Replace and not merge**, so a `set` says what the whole entry *is*: a
    field the caller leaves out is a field the entry does not have.  That is
    what makes switching a `mcp:` entry from `url` to `command` possible at
    all — a merge would keep the stale `url`, and the loader would then refuse
    the entry for naming two transports.  Flipping one field and leaving the
    rest alone is a *different* operation, and the one that has to read first:
    `set_enabled`.

    The entry's key order and comments are the caller's now — an entry written
    fresh is rendered in the order it was built.  What survives from the file is
    that entry's comment in the *section*, the explanation a person put above it,
    and the one above the entry *after* it, because that is where ruamel keeps
    it and throwing the old mapping away throws it too (`_swap_entry`).

    `enabled: true` **removes** the key rather than writing it, because
    `enabled` is the default and the file's own convention is that only
    `enabled: false` is written down — see `slife2.libs.host.config._tool_server`, which
    reads a missing key as true.
    """
    target = path or config_path()

    def mutate(document: CommentedMap) -> None:
        values = _without_empties(entry)
        if values.get("enabled") is True:
            values.pop("enabled")
        current = cast(CommentedMap, _section(document, section))
        # A fresh mapping rather than an update of the one that is there: what
        # is written is exactly what was handed in, and nothing the caller did
        # not name survives from whatever the entry used to say.
        _swap_entry(current, name, values)

    _edit(target, mutate)
    logger.info("config_upsert section=%s name=%s", section, name)


def set_organization(
    profiles: Mapping[str, Any],
    *,
    path: Path | None = None,
) -> None:
    """Write the caller home's `organization:` section as a publishing home.

    **Two keys are one write, because the loader judges the whole file.**  A
    `source: broker` removed and `publish: true` with `profiles:` written in
    separate locked edits would each have to be a file the loader accepts on
    its own, and the middle one — profiles with a broker source — is exactly
    what the loader refuses.  So the tool's creation is one atomic edit.

    There is no `active:` to write: which profile a run uses is the run's
    (`--post post.profile`), and one home may host agents taking posts from
    different profiles.

    `profiles:` goes through `_swap_entry`, so the comment introducing the entry
    below it survives; the section's own keys are replaced rather than merged,
    because what this writes is what the organization *is*.
    """
    target = path or config_path()

    def mutate(document: CommentedMap) -> None:
        values = cast(CommentedMap, _section(document, "organization"))
        # **The two obsolete keys are removed with `pop`, not `_drop_entry`.**
        # `_drop_entry` on a section's last key replaces the section's mapping
        # (`_empty_section`), leaving this local reference detached; the
        # profiles written next would go into a mapping no longer in the
        # document.  A `source:`/`active:` the tool is replacing is not a
        # survivor whose comment has to be kept.
        values.pop("source", None)
        values.pop("active", None)
        values["publish"] = True
        _swap_entry(values, "profiles", profiles)

    _edit(target, mutate)
    logger.info("config_set_organization profiles=%d", len(profiles))


def _empty_section(document: CommentedMap, section: str) -> None:
    """Leave an emptied section in the file as `section: {}`, comment and all.

    **A section is not dropped when its last entry goes**, and getting that wrong
    is not cosmetic: `slife2.yaml` explains each section in a comment block above
    its key, so a `mcp:` that vanished would take a paragraph of the file's
    documentation with it and put the section back at the bottom of the file the
    next time somebody added an entry.

    Two things have to happen, and both are ruamel's doing rather than ours:

    * **The emptied mapping is replaced, not left hollowed.**  Deleting the last
      key of a block mapping leaves a `CommentedMap` with no keys and a comment
      still attached to it, which ruamel renders as the key, that comment, then
      `{}` at column zero — invalid YAML, so the write was refused and rolled
      back by `_edit`'s own check, every time a section's last entry went and
      that section had a comment inside it.
    * **The deleted entry's comment is cleared off the section's key.**  ruamel
      does not drop it with the entry: it re-homes it onto the enclosing map's
      entry for *that key*, in the slot that renders after the value.  Left
      there it would print inside the empty section, under a key that has no
      entries — a comment describing something that no longer exists, which is
      the one thing a comment must not do.

    What survives is exactly what should: the section's own explanation, still
    attached to the section, and nothing about the entry that went.
    """
    document[section] = CommentedMap()
    comments = document.ca.items.get(section)
    if comments and len(comments) > 3:
        comments[3] = None


#: Which slot of a `ca.items` entry holds the block that *follows* a value, by
#: the kind of node the walk in `_tail_of` ended on.  A mapping keeps it third
#: (`ca.items[k][2]`); a block sequence keeps it on the **first slot of its last
#: item** (`ca.items[i][0]`), because that is where the parser puts a comment
#: that comes after an item.  The two are not the same slot, and the difference
#: is not written down anywhere ruamel points a reader at: a block written into
#: the wrong one renders as nothing at all, which is silent loss rather than a
#: visible mistake.
_TRAILING_SLOT = {CommentedMap: 2, CommentedSeq: 0}


def _tail_of(container: CommentedMap, name: str) -> tuple[Any, Any, int]:
    """The `(holder, key, slot)` that carries the block introducing the entry
    after `name`.

    **ruamel does not store "the comment above `k2`" on `k2`.**  It stores it as
    the comment that follows the last value of `k1` — or, when the commented
    entry is the mapping's first key, as the mapping's own pending comment
    (`ca.comment[1]`).  So a block a person reads as *introducing* an entry is,
    to the parser, trailing whatever came before it, and the slot it lives in is
    the deepest last position of that entry's value: a nested mapping's last
    key, not the mapping itself.  Everything below is the consequence of that
    one fact, which is not documented anywhere ruamel points a reader at.

    **A last value that is a block sequence is the case that walk used to stop
    on**, and stopping there loses the block rather than misplacing it.
    `mcp:` entries end in `args:` and `providers:` entries end in `models:` —
    the shape `slife2.yaml` itself is written in — and the comment introducing
    the entry *below* one of those is trailing the sequence, not the key that
    holds it: `while isinstance(node, dict)` read `slow-one`'s own mapping,
    found `ca.items["args"]` empty, took nothing, and the sequence that really
    held "Describes filesystem" went out with the replaced or deleted entry.
    So the walk goes into a sequence too and reports the slot that kind of node
    uses (`_TRAILING_SLOT`), and `_take_intro`/`_put_intro` read and write that
    one rather than always the third.

    The walk ends on a node that keeps no comments at all — a plain `dict` or
    `list`, which is what a value handed in by `upsert` is until ruamel writes
    it.  There is no comment below such a value, and asking one for its `ca` is
    an `AttributeError` rather than an empty answer.
    """
    holder: Any = container
    key: Any = name
    slot = _TRAILING_SLOT[CommentedMap]
    node = container[name]
    while node:
        if isinstance(node, CommentedSeq):
            holder, key, slot = node, len(node) - 1, _TRAILING_SLOT[CommentedSeq]
        elif isinstance(node, CommentedMap):
            key, slot = list(node)[-1], _TRAILING_SLOT[CommentedMap]
            holder = node
        else:
            break
        node = node[key]
    return holder, key, slot


def _take_intro(container: CommentedMap, name: str) -> Any:
    """Lift off the comment block that introduces the entry after `name`."""
    holder, key, at = _tail_of(container, name)
    slot = holder.ca.items.get(key)
    if slot is None or len(slot) <= at or slot[at] is None:
        return None
    taken = slot[at]
    slot[at] = None
    return taken


def _put_intro(container: CommentedMap, name: str, block: Any) -> None:
    """Hang *block* off `name`, where the entry that follows it will read it.

    **The entry's own inline comment is kept.**  ruamel merges the comment on
    an entry's last line (`command: a  # keep me`) and the block introducing
    the *next* entry into one token, so overwriting the slot wholesale deleted
    a survivor's inline comment along with the doomed entry's introduction —
    even when there was no block to move at all.  The head is the token's first
    line when it does not begin with a newline; the block remainder is what
    this write replaces.
    """
    holder, key, at = _tail_of(container, name)
    slot = holder.ca.items.setdefault(key, [None, None, None, None])
    while len(slot) <= at:
        slot.append(None)
    existing = slot[at]
    head = ""
    if existing is not None:
        value = str(existing.value)
        if not value.startswith("\n"):
            head = value.split("\n", 1)[0] + "\n"
    if block is None:
        slot[at] = (
            CommentToken(head, existing.start_mark, existing.end_mark, existing.column)
            if head and existing is not None
            else None
        )
        return
    if head and existing is not None:
        # The block's leading newline separates it from the value above; after
        # an inline head, the head's own newline is that separator.
        value = str(block.value)
        merged = head + (value[1:] if value.startswith("\n") else value)
        slot[at] = CommentToken(
            merged, existing.start_mark, existing.end_mark, existing.column
        )
    else:
        slot[at] = block


def _inline_head(block: Any) -> Any:
    """The inline comment a trailing token opens with, or `None`.

    ruamel merges "the comment on this line" and "the block introducing the
    next entry" into one token; a token that begins with a newline has no
    inline head.  `_put_intro` splits it the same way when it writes.
    """
    if block is None:
        return None
    value = str(block.value)
    if value.startswith("\n"):
        return None
    return CommentToken(
        value.split("\n", 1)[0] + "\n",
        block.start_mark,
        block.end_mark,
        block.column,
    )


def _still_holds(holder: Any, key: Any) -> bool:
    """Whether the slot's node survived the mutation in `_move_intro`."""
    if isinstance(holder, CommentedMap):
        return key in holder
    if isinstance(holder, CommentedSeq):
        return isinstance(key, int) and 0 <= key < len(holder)
    return False


def _move_intro(container: CommentedMap, name: str, change: Callable[[], None]) -> None:
    """Run *change* on one entry and keep the block introducing the next one after it.

    **`set_enabled` changes which key is last**, and ruamel keeps the next
    entry's comment trailing the old last value.  Adding `enabled: false` after
    an `args:`-ending entry left that comment between the sequence and the new
    switch — inside the entry, describing nothing — and removing a last
    `enabled:` key took it away with the key.  So the token is lifted, the
    change runs, and the token is re-hung where the entry now ends.

    **The inline comment is not the block.**  If the old last value carried
    `# keep me` on its line and survives the change, that head goes back where
    it was; only the block moves.  A last key that *is* removed takes its inline
    comment with it, exactly as `_drop_entry` says.
    """
    holder, key, at = _tail_of(container, name)
    slot = holder.ca.items.get(key)
    taken = None
    if slot is not None and len(slot) > at:
        taken = slot[at]
        slot[at] = None
    change()
    if taken is None:
        return
    head = _inline_head(taken)
    if head is not None and _still_holds(holder, key):
        slot = holder.ca.items.setdefault(key, [None, None, None, None])
        while len(slot) <= at:
            slot.append(None)
        slot[at] = head
    block = _without_inline(taken)
    if block is not None:
        _put_intro(container, name, block)


def _as_pending(block: Any, column: int) -> Any:
    """*block*, in the shape a mapping's pending slot holds, at *column*.

    **The two slots do not hold the same shape**, and the difference is
    invisible until it is wrong.  What ruamel keeps *after* an entry's value
    begins with the newline and indentation that put the comment on its own line
    (`"\\n  # a\\n  # b\\n"`); what it keeps *above the first key* does not
    (`"# a\\n  # b\\n"`) — there the renderer supplies the first line's indent
    itself and writes every later line verbatim.  Moved across unchanged, a
    comment renders as a blank line or lands at column zero.

    **`column` is the first key's own column, not the token's old one.**  A block
    that trailed a list item was marked at that item's column (13 in the shape
    `mcp:` writes); the pending renderer writes the first line at the mark's
    column, so a block moved to the first key has to be re-marked where that key
    begins or it prints indented to the middle of nowhere.
    """
    value = str(block.value)
    if value.startswith("\n"):
        value = value[1:]
        indent = len(value) - len(value.lstrip(" "))
        value = value[indent:]
    mark = block.start_mark
    start = StringMark(
        mark.name, mark.index, mark.line, column, mark.buffer, mark.pointer
    )
    return CommentToken(value, start, block.end_mark, column)


def _put_first(
    document: CommentedMap, section: str, current: CommentedMap, block: Any
) -> None:
    """Hang *block* above the first key of `section`, where ruamel reads it.

    **Two slots, and both have to be written.**  A comment above a mapping's
    first key is held twice — as the mapping's own pending comment
    (`ca.comment[1]`) and as the parent's entry for that key
    (`ca.items[section][3]`) — and the renderer prefers the parent's.
    `_empty_section` found the same slot from the other direction, clearing it
    so a deleted entry's comment would not print inside an emptied section; this
    one writes it.  Setting only one leaves the comment that was already there,
    which is the bug this is here to fix.
    """
    token = None
    if block is not None:
        # **The first key's own column**, which is where the comment belongs;
        # the block's old mark points at whatever entry it used to trail.
        first = next(iter(current), None)
        column = current.lc.key(first)[1] if first is not None else 2
        token = _as_pending(block, column)
    current.ca.comment = [None, [token] if token is not None else None]
    slot = document.ca.items.setdefault(section, [None, None, None, None])
    while len(slot) < 4:
        slot.append(None)
    slot[3] = [token] if token is not None else None


def _without_inline(block: Any) -> Any:
    """*block* minus the inline comment of the entry that is going.

    ruamel stores an entry's last-line comment and the block introducing the
    entry *below* it as one trailing token: a merged value is
    ``"# inline\\n  # introduces next\\n"``, and a block-only value begins with
    a newline.  A removal moves the block and drops the inline — the comment
    describes a line that is about to cease to exist — so the token is split
    back into the standalone block ruamel would have stored.  A token that was
    only the inline answers `None`: there is nothing to move.

    **A replacement keeps both** (`_swap_entry`): the entry survives, and its
    own inline comment still sits on the line it describes.
    """
    if block is None:
        return None
    value = str(block.value)
    if value.startswith("\n"):
        return block
    remainder = value.partition("\n")[2]
    if not remainder.strip():
        return None
    return CommentToken(
        "\n" + remainder, block.start_mark, block.end_mark, block.column
    )


def _drop_entry(
    current: CommentedMap, document: CommentedMap, section: str, name: str
) -> None:
    """Delete `section → name`, and leave every *other* entry's comment on it.

    **The half of a removal that is about the file rather than the entry**, and
    the reason it is more than `del`.  Deleting a key from a `CommentedMap`
    moves two comment blocks, and the second move is wrong:

    * the block that *introduced* the entry goes with it, which is right;
    * the block that introduces the entry *after* it does too, because that is
      where ruamel was keeping it (see `_tail_of`) — so a comment describing the
      survivor is destroyed, and the deleted entry's own comment slides up over
      the survivor in its place.

    What is left is a comment about something that no longer exists, attached to
    the one entry it is least true of: the failure `_empty_section` names for a
    section's last entry, here for a middle one.  So the survivor's block is
    lifted off the doomed entry *first* and re-hung where its entry now begins —
    above the first key when the deleted entry was first, and otherwise off the
    entry that is now before it.
    """
    names = list(current)
    index = names.index(name)
    # **The entry's own inline comment dies with it.**  `_take_intro` lifts the
    # merged token — the inline head and the block introducing the next entry —
    # and only the block moves; carrying the whole token re-hung the deleted
    # entry's comment on its predecessor (`_without_inline`).
    survivor = _without_inline(_take_intro(current, name))
    del current[name]
    if not current:
        _empty_section(document, section)
        return
    if index == 0:
        _put_first(document, section, current, survivor)
    else:
        _put_intro(current, names[index - 1], survivor)


def _commented(value: Any) -> Any:
    """*value* as ruamel nodes, so a comment can be hung off its last item.

    **A plain `list` or `dict` stops the walk in `_tail_of`.**  `upsert` and
    `update_entry` hand `_swap_entry` plain Python values, and ruamel renders
    them but keeps no comment slots for them: `_put_intro` then wrote the block
    introducing the *next* entry onto the edited entry's last key, and the
    renderer printed it at the head of that plain container — inside `args:`,
    above its first item, where it describes nothing.  A later `remove` of the
    entry took it with the container.  The conversion is recursive for the same
    reason: the last value may itself be a list of mappings (`models:`).
    """
    if isinstance(value, Mapping):
        return CommentedMap((key, _commented(one)) for key, one in value.items())
    if isinstance(value, (list, tuple)):
        return CommentedSeq(_commented(one) for one in value)
    return value


def _swap_entry(current: CommentedMap, name: str, values: Mapping[str, Any]) -> None:
    """Put *values* under `name` in *current*, keeping the entry below it whole.

    **The mapping that is already there is not only the entry.**  ruamel keeps
    "the comment above entry N+1" as a *trailing* comment of entry N's last
    value (`_tail_of`), so assigning a fresh `CommentedMap` over `name` throws
    that block away with the old mapping and its `ca.items` — and the entry
    below loses the explanation a person wrote for it, in a write that reported
    success.  A `remove` is the same hazard and does the surgery for it
    (`_drop_entry`); this is that move, one operation over: lift the block off
    the entry being replaced, write the new one, and hang the block back where
    the entry it introduces now begins.

    **The new value is commented all the way down** (`_commented`): the walk
    that hangs the block needs a node with comment slots, and the caller's
    plain lists and mappings have none.

    Nothing is lifted when the name is not there yet — a fresh entry has no
    comment of its own to lose, and `_tail_of` needs the key to exist.
    """
    survivor = _take_intro(current, name) if name in current else None
    current[name] = _commented(_without_empties(values))
    if survivor is not None:
        _put_intro(current, name, survivor)


def remove(section: str, name: str, *, path: Path | None = None) -> bool:
    """Delete *section* → *name*; True if it was there.

    Nothing is written when it was not — see `_edit`, which does not touch a file
    it would only rewrite byte for byte — so "remove something that is not there"
    costs a read and leaves the file's mtime alone.
    """
    target = path or config_path()
    found = False

    def mutate(document: CommentedMap) -> None:
        nonlocal found
        current = _section(document, section, create=False)
        if current is None or name not in current:
            return
        _drop_entry(current, document, section, name)
        found = True

    _edit(target, mutate)
    logger.info("config_remove section=%s name=%s found=%s", section, name, found)
    return found


def set_enabled(
    section: str, name: str, enabled: bool, *, path: Path | None = None
) -> bool:
    """Write the `enabled` switch for *section* → *name*; True if it was there.

    `False` writes the key; `True` removes it, for the reason `upsert` gives.
    """
    target = path or config_path()
    found = False

    def mutate(document: CommentedMap) -> None:
        nonlocal found
        current = _section(document, section, create=False)
        if current is None or name not in current:
            return
        entry = current[name]
        if not isinstance(entry, dict):
            # Not replaced by an empty entry: that write reported success and
            # destroyed whatever the operator had put there (SDD Appendix C).
            raise ConfigError(
                f"`{section}.{name}:` is not a mapping, so there is no entry to "
                "switch. Fix the entry, or take it out."
            )

        def switch_off() -> None:
            entry["enabled"] = False

        def switch_on() -> None:
            entry.pop("enabled", None)

        _move_intro(current, name, switch_on if enabled else switch_off)
        found = True

    _edit(target, mutate)
    logger.info(
        "config_set_enabled section=%s name=%s enabled=%s", section, name, enabled
    )
    return found


def update_entry(
    section: str,
    name: str,
    change: Callable[[dict[str, Any]], Mapping[str, Any] | None],
    *,
    path: Path | None = None,
) -> bool:
    """Read-modify-write one entry, inside the file's lock.

    **Why this exists beside `upsert`.**  A `providers:` entry holds a *list* of
    models, and `upsert` writes exactly what it is handed — so "write the new
    model" would delete every sibling.  Reading the entry and calling `upsert`
    would be a read-modify-write with the lock only on the write, which is the
    interleave the kernel lock exists to prevent and whose cost is silent: two
    callers add a model to one provider, one model is gone.

    `change` is handed the entry **as the file has it** — a plain dict, `{}` when
    the name is not there yet — and answers the mapping to write, or `None` to
    delete the entry (an emptied section is left as `section: {}` with its
    comment, the same as `remove`).  Returns whether the entry existed before.
    """
    target = path or config_path()
    existed = False

    def mutate(document: CommentedMap) -> None:
        nonlocal existed
        values = cast(CommentedMap, _section(document, section))
        existed = name in values
        raw = values.get(name)
        if raw is not None and not isinstance(raw, dict):
            # Handed to `change` as "not there yet" this used to *become* the
            # entry `change` returns, which is the operator's value replaced by
            # a tool's idea of it (SDD Appendix C).
            raise ConfigError(
                f"`{section}.{name}:` is not a mapping, so there is no entry to "
                "change — fixing it would replace what is there."
            )
        current = dict(raw) if isinstance(raw, dict) else {}
        result = change(current)
        if result is None:
            if name in values:
                # Through `_drop_entry`, not `pop`: a plain deletion takes the
                # survivor's comment with it and leaves the deleted entry's own
                # comment above a stranger (`configfile._drop_entry`).
                _drop_entry(values, document, section, name)
        else:
            _swap_entry(values, name, result)

    _edit(target, mutate)
    logger.info("config_update section=%s name=%s existed=%s", section, name, existed)
    return existed


def read_default(*, path: Path | None = None) -> str:
    """The default model: `providers.default`, beside the providers it chooses.

    A value that is not a string is refused — it is a config the next start
    would refuse, not a value this reader may flatten.  An absent key is `""`,
    which `first_reference` reads as the first provider's first model.
    """
    target = path or config_path()
    document = _read(target)
    providers = document.get("providers")
    if not isinstance(providers, dict):
        return ""
    nested = providers.get("default")
    if nested is None:
        return ""
    if not isinstance(nested, str):
        raise ConfigError("providers.default: expected a `provider/model` reference")
    return nested.strip()


def set_default(
    value: str,
    *,
    check: Callable[[Config], None] | None = None,
    path: Path | None = None,
) -> None:
    """Write `providers.default`, the model a new conversation starts on."""
    target = path or config_path()

    def mutate(document: CommentedMap) -> None:
        providers = _section(document, "providers")
        assert providers is not None
        providers["default"] = value

    _edit(target, mutate, check=check)
    logger.info("config_set_default value=%s", value)


def set_tui_display(value: str, *, path: Path | None = None) -> None:
    """Write `tui.display`, the window's display mode (`classic` or `live`).

    **A scalar of its section, beside the entries it does not have.**  The
    loader judges the candidate before the swap (`_edit`), so a value the next
    start would refuse is never written.
    """
    target = path or config_path()

    def mutate(document: CommentedMap) -> None:
        section = cast(CommentedMap, _section(document, "tui"))
        section["display"] = value

    _edit(target, mutate)
    logger.info("config_set_tui_display value=%s", value)


def _read(target: Path) -> dict[str, Any]:
    """The file, as plain data — *refused* rather than defaulted when unreadable.

    Both readers below the writers need exactly this, and each spelled it out:
    read the text, parse it safely, refuse a non-mapping.  One copy, because the
    three failure messages are what a person sees and three copies is how they
    come to disagree about which file they are describing.

    Safe and not the round-trip loader on purpose — nothing here is written
    back, and the round-trip document would carry comments into a value a tool
    returns over a wire.
    """
    text = target.read_text(encoding="utf-8")
    try:
        # **Only a null document is empty.**  `or {}` read `[]`, `""`, `false`
        # and `0` as an empty file, so a listing answered `{}` for a file the
        # loader refuses — the "a section that has four entries reported as
        # one that has none" disagreement this reader exists to prevent.
        document = YAML(typ="safe").load(text)
    except YAMLError as exc:
        raise ConfigError(f"{target} is not YAML: {exc}") from exc
    if document is None:
        document = {}
    if not isinstance(document, dict):
        raise ConfigError(f"{target} is not a mapping, so it has no sections")
    return document
