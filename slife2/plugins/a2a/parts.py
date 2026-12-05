"""File parts on the A2A wire — and what arrives of them on disk.

**The profile's file semantics, spelled once.**  An A2A v1.0.0 ``Part`` is one
of four things — ``text``, ``raw`` bytes (base64 in JSON), a ``url`` reference,
or ``data`` — with optional ``filename`` and ``mediaType``.  The profile's
baseline JSON mode carries a file as ``{"raw": …}``; ``url`` is a reference,
not a transfer, so this build sends bytes for a local file and a reference for
an ``http(s)`` source it was given.  Nothing here fetches a URL: a receiver is
told the address, and the model decides what to do with it.

**Three jobs, one module.**  Outbound, a model's file sources become parts.
Inbound, a part is written under the member's own directory *before* the
message reaches its conversation, so the delivered text names a path that
outlives the process.  And each side renders what it received as a short text
block — no marker, no JSON envelope — because the reader is a model that acts
on a path and a person who reads the same line in the window.

**The caps are the transfer's contract.**  A2A over MQTT is one JSON-RPC
message per request and the requester ladder republishes it, so an unbounded
attachment is an unbounded broker packet and an unbounded copy in memory.
``MAX_FILE_BYTES``/``MAX_TOTAL_BYTES``/``MAX_FILES`` are stated here, enforced
on both sides, and a source over one is refused by name rather than truncated:
half a file behind a path is worse than a refusal.

**A received name is untrusted.**  It comes off the wire, so it is reduced to
its basename, stripped of the characters Windows and a log line cannot carry,
and made unique in its own batch directory.  The batch directory is named by
``paths.digest`` rather than by the task id for the same reason: a Task.id is
remote input and is not a directory name.
"""

from __future__ import annotations

import base64
import binascii
import json
import mimetypes
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from slife2.libs.host.paths import (
    agent_path,
    digest,
    in_home,
    local_path,
    replace_file,
)

#: The batch directory under a member's own directory.  A received file lives
#: at ``agents/<agent>/a2a-files/<digest>/<name>`` (and one level deeper for a
#: subagent), and the delivered text names that path relative to the home — so
#: a shell the agent runs can open it and a markdown viewer can too.
A2A_FILES_DIR = "a2a-files"

#: What one message may carry.  Local mosquitto has no packet ceiling; a
#: remote broker's is the operator's (EMQX's default is smaller), and the
#: refusal a publish gets there is the ladder's unreachable ending, not a
#: silent truncation.  The total is twice the per-file number, which is a
#: burst a model can still read from disk promptly.
MAX_FILES = 8
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_TOTAL_BYTES = 16 * 1024 * 1024

#: A filename's length after sanitising, and a URL's length on the wire.
MAX_NAME = 120
MAX_URL = 4096

#: Characters a Windows filename cannot carry, plus every control character.
#: The same set `safe_name` (the mesh's display scrubber) refuses for a peer
#: name, extended with the path separators this function has already removed.
_ILLEGAL_NAME = re.compile(r'[\x00-\x1f\x7f<>:"|?*]')

#: A URL legitimately carries `:` and `/`; what it must not carry is a
#: character that breaks a displayed line.
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")

#: Windows device names.  `open("NUL", "wb")` succeeds and throws the bytes
#: away, so a received file with one of these names would be reported saved and
#: be gone; the name is prefixed instead.
_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul"}
    | {f"com{number}" for number in range(1, 10)}
    | {f"lpt{number}" for number in range(1, 10)}
)

#: A media type is `type/subtype`; anything else is not one and is replaced by
#: a guess from the filename rather than put on the wire as written.
_MEDIA_TYPE = re.compile(r"^[A-Za-z0-9!#$&^_.+-]+/[A-Za-z0-9!#$&^_.+-]+$")


class FileError(ValueError):
    """A file source a caller named that cannot be sent, with the sentence."""


@dataclass(frozen=True)
class ReceivedFile:
    """One inbound file, as the conversation is told about it.

    Exactly one of ``path`` (bytes stored locally), ``url`` (a reference this
    build did not fetch), or ``error`` (why there is neither) is set.
    ``path`` is relative to the member's home with forward slashes, because a
    marker outlives the directory's location and a backslash reads as an
    escape in JSON.
    """

    name: str
    media_type: str = ""
    size: int = 0
    path: str = ""
    url: str = ""
    error: str = ""

    def record(self) -> dict[str, Any]:
        """The plain mapping a durable inbox row stores, empty fields omitted."""
        found: dict[str, Any] = {"name": self.name}
        if self.media_type:
            found["media_type"] = self.media_type
        if self.size:
            found["size"] = self.size
        if self.path:
            found["path"] = self.path
        if self.url:
            found["url"] = self.url
        if self.error:
            found["error"] = self.error
        return found

    def line(self) -> str:
        """How one file reads in the delivered block."""
        if self.error:
            return f"- {self.name}: not saved ({self.error})"
        kind = self.media_type or "type unknown"
        if self.url:
            return f"- {self.name} ({kind}) — URL: {self.url}"
        size = f", {human_size(self.size)}" if self.size else ""
        return f"- {self.name} ({kind}{size}) — {self.path}"


def human_size(count: int) -> str:
    """A byte count as a reader says it: `812 B`, `1.2 KB`, `3.4 MB`."""
    if count < 1024:
        return f"{count} B"
    if count < 1024 * 1024:
        return f"{count / 1024:.1f} KB"
    return f"{count / (1024 * 1024):.1f} MB"


#: **The common types are stated, not looked up.**  Windows' registry answers
#: `.csv` as `application/vnd.ms-excel`, so `mimetypes` alone makes the same
#: file travel under a different type depending on the sender's machine — and
#: the receiver's reader, the person opening it and a test all see the
#: difference.  The table is the spelling the far end expects; `mimetypes` is
#: the fallback for a suffix nobody here has an opinion about.
MEDIA_TYPES: dict[str, str] = {
    ".txt": "text/plain",
    ".md": "text/markdown",
    ".csv": "text/csv",
    ".json": "application/json",
    ".xml": "application/xml",
    ".html": "text/html",
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".zip": "application/zip",
    ".py": "text/x-python",
}


def media_type_for(name: str) -> str:
    """The media type a filename names, or the generic octets."""
    suffix = Path(name).suffix.lower()
    return (
        MEDIA_TYPES.get(suffix)
        or mimetypes.guess_type(name)[0]
        or "application/octet-stream"
    )


def safe_media_type(raw: object) -> str:
    """One wire media type if it has the shape, else empty (a guess follows)."""
    text = str(raw or "").strip()
    return text if _MEDIA_TYPE.match(text) else ""


def safe_url(raw: object) -> str:
    """One `http(s)` reference, or empty when it is not a usable one.

    A URL is displayed in the delivered block, so a newline or an escape in it
    would forge a line in every window showing the conversation — the same
    rule `safe_name` applies to a peer's name.  The scheme is checked too: a
    `file:` or `javascript:` reference is not what this build transfers.
    """
    text = str(raw or "").strip()
    if (
        not text
        or len(text) > MAX_URL
        or not text.startswith(("http://", "https://"))
        or _CONTROL.search(text)
    ):
        return ""
    return text


def safe_name(raw: object, fallback: str = "file") -> str:
    """A filename fit for this filesystem, never a path.

    The basename is taken after both separators, the characters Windows cannot
    carry are removed, and a trailing dot or space — which Windows also cannot
    carry — is stripped.  The suffix is kept when it is a real one (a long tail
    after a dot is part of the name, not a type).
    """
    text = str(raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    text = _ILLEGAL_NAME.sub("", text).strip().strip(".")
    if text in ("", ".", ".."):
        return fallback
    stem, suffix = os.path.splitext(text)
    if len(suffix) > 16 or not stem:
        stem, suffix = text, ""
    if stem.split(".")[0].casefold() in _RESERVED_NAMES:
        stem = f"_{stem}"
    stem = stem[: MAX_NAME - len(suffix)].rstrip() or fallback
    return stem + suffix


def with_files(text: str, files: Sequence[ReceivedFile]) -> str:
    """*text* followed by the block that names what arrived with it."""
    if not files:
        return text
    lines = ["", "", "Files received — open a stored one by its path:"]
    lines.extend(one.line() for one in files)
    return text + "\n".join(lines)


# ── Outbound: a model's sources, as wire parts ─────────────────────────────


def outgoing_files(sources: Sequence[str], base: Path) -> list[dict[str, Any]]:
    """Turn file sources into A2A parts, or raise :class:`FileError`.

    A local path is read and sent as ``raw``; an ``http(s)`` URL is sent as a
    ``url`` reference without a request being made.  The batch is
    all-or-nothing: a caller that named a file it cannot send gets the reason
    instead of a message with the rest of the batch.
    """
    found: list[dict[str, Any]] = []
    seen: set[str] = set()
    total = 0
    for raw in sources:
        source = str(raw).strip()
        if not source:
            raise FileError(
                "a file source is empty — name a path or an URL, or drop it."
            )
        if source.startswith(("http://", "https://")):
            if not safe_url(source):
                raise FileError(f"{source[:80]}… is not a usable http(s) reference.")
            if source in seen:
                continue
            if len(found) >= MAX_FILES:
                raise FileError(
                    f"at most {MAX_FILES} files ride one message; this one names more."
                )
            seen.add(source)
            name = safe_name(unquote(urlparse(source).path), "download")
            found.append(
                {
                    "url": source,
                    "filename": name,
                    "mediaType": media_type_for(name),
                }
            )
            continue
        if "://" in source or source.startswith("data:"):
            raise FileError(
                f"{source[:80]}: send a local file or an http(s) URL; this "
                f"build does not embed other schemes."
            )
        try:
            path = local_path(source, base=base)
        except ValueError as exc:
            raise FileError(f"{source}: {exc}") from exc
        try:
            resolved = str(path.resolve())
            if not path.is_file():
                raise FileError(f"{source}: no such file")
            size = path.stat().st_size
        except OSError as exc:
            raise FileError(f"{source}: could not be read ({exc})") from exc
        if resolved in seen:
            continue
        if len(found) >= MAX_FILES:
            raise FileError(
                f"at most {MAX_FILES} files ride one message; this one names more."
            )
        if size > MAX_FILE_BYTES:
            raise FileError(
                f"{source}: {human_size(size)}, over the "
                f"{human_size(MAX_FILE_BYTES)} a single file may weigh."
            )
        if total + size > MAX_TOTAL_BYTES:
            raise FileError(
                f"{source} takes the batch over {human_size(MAX_TOTAL_BYTES)} — "
                f"send fewer or smaller files."
            )
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise FileError(f"{source}: could not be read ({exc})") from exc
        name = safe_name(path.name)
        seen.add(resolved)
        total += size
        found.append(
            {
                "raw": base64.b64encode(data).decode("ascii"),
                "filename": name,
                "mediaType": media_type_for(name),
            }
        )
    return found


def argument_files(arguments: Mapping[str, Any], base: Path) -> list[str]:
    """The files a gated call's arguments name, for an approval to carry.

    **A path in the arguments is what the call is about**, so a delegated
    approval attaches what it can open: a value that resolves to a regular file
    (or an ``http(s)`` address) inside the caps.  A value that names nothing —
    a sentence, a missing path, a directory — is skipped rather than refused:
    the approval's job is to show the action, and an argument that is not a
    file is not a mistake in the call.  The full argument text still reaches the
    approver, so a path that was skipped is still named there.
    """
    found: list[str] = []
    seen: set[str] = set()
    total = 0

    def consider(value: str) -> None:
        nonlocal total
        text = value.strip()
        if not text or len(text) > MAX_URL or "\n" in text or "\x00" in text:
            return
        if len(found) >= MAX_FILES:
            return
        if text.startswith(("http://", "https://")):
            if safe_url(text) and text not in seen:
                seen.add(text)
                found.append(text)
            return
        if "://" in text or text.startswith("data:"):
            return
        try:
            path = local_path(text, base=base)
            if not path.is_file():
                return
            resolved = str(path.resolve())
            size = path.stat().st_size
        except (OSError, ValueError):
            return
        if resolved in seen or size > MAX_FILE_BYTES:
            return
        if total + size > MAX_TOTAL_BYTES:
            return
        seen.add(resolved)
        total += size
        found.append(text)

    def visit(value: Any) -> None:
        if isinstance(value, Mapping):
            for one in value.values():
                visit(one)
        elif isinstance(value, (list, tuple)):
            for one in value:
                visit(one)
        elif isinstance(value, str):
            consider(value)

    visit(arguments)
    return found


# ── Inbound: the parts of one message or reply ─────────────────────────────


def message_content(message: Mapping[str, Any]) -> tuple[str, list[dict[str, Any]]]:
    """``(text, file parts)`` for one A2A Message.

    Text parts are joined in order; a ``data`` part is its JSON, as the
    protocol's own classifier renders it.  File parts stay whole — decoding is
    the store's job, and a part that cannot be decoded is reported there rather
    than lost here.
    """
    text: list[str] = []
    files: list[dict[str, Any]] = []
    raw_parts = message.get("parts")
    if not isinstance(raw_parts, list):
        return "", []
    for part in raw_parts:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str):
            text.append(part["text"])
        elif "data" in part:
            try:
                text.append(json.dumps(part["data"], ensure_ascii=False))
            except (TypeError, ValueError):
                continue
        elif isinstance(part.get("raw"), str) or isinstance(part.get("url"), str):
            files.append(part)
    return "".join(text), files


def _result_part_lists(result: Mapping[str, Any]) -> list[list[Any]]:
    """Every ``parts`` list one reply shape can carry, in reading order."""
    found: list[list[Any]] = []
    status = result.get("statusUpdate")
    if isinstance(status, dict):
        message = status.get("status")
        if isinstance(message, dict):
            inner = message.get("message")
            if isinstance(inner, dict):
                found.append(inner.get("parts") or [])
    artifact = result.get("artifactUpdate")
    if isinstance(artifact, dict):
        body = artifact.get("artifact")
        if isinstance(body, dict):
            found.append(body.get("parts") or [])
    task = result.get("task")
    if isinstance(task, dict):
        for one in task.get("artifacts") or []:
            if isinstance(one, dict):
                found.append(one.get("parts") or [])
        status = task.get("status")
        if isinstance(status, dict):
            inner = status.get("message")
            if isinstance(inner, dict):
                found.append(inner.get("parts") or [])
    message = result.get("message")
    if isinstance(message, dict):
        found.append(message.get("parts") or [])
    return found


def _parts_text(parts: Sequence[Any]) -> str:
    """Text and data parts joined; file parts skipped."""
    text: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str):
            text.append(part["text"])
        elif "data" in part:
            try:
                text.append(json.dumps(part["data"], ensure_ascii=False))
            except (TypeError, ValueError):
                continue
    return "".join(text)


def reply_text(data: Mapping[str, Any]) -> str:
    """The text a reply carries, ignoring its files.

    The SDK's classifier renders a raw part as ``[binary: name]``, which is a
    useful fallback for an unknown shape but the wrong answer here: this side
    stores the file and names its path, so the binary placeholder would be a
    second, worse claim about the same attachment.
    """
    result = data.get("result")
    if not isinstance(result, dict):
        return ""
    task = result.get("task")
    if isinstance(task, dict):
        # A task's artifacts win over its status message, as the classifier's
        # own completion rule does; a task may carry more than one artifact.
        artifacts = "".join(
            _parts_text(one.get("parts") or [])
            for one in task.get("artifacts") or []
            if isinstance(one, dict)
        )
        if artifacts:
            return artifacts
        status = task.get("status")
        message = status.get("message") if isinstance(status, dict) else None
        return (
            _parts_text(message.get("parts") or []) if isinstance(message, dict) else ""
        )
    lists = _result_part_lists(result)
    return _parts_text(lists[0]) if lists else ""


def reply_files(data: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every file part a reply carries, in order."""
    result = data.get("result")
    if not isinstance(result, dict):
        return []
    found: list[dict[str, Any]] = []
    for parts in _result_part_lists(result):
        for part in parts:
            if isinstance(part, dict) and (
                isinstance(part.get("raw"), str) or isinstance(part.get("url"), str)
            ):
                found.append(part)
    return found


# ── Store: an inbound part, on this member's disk ──────────────────────────


def receive_files(
    root: Path,
    agent: str,
    subagent: str,
    batch: str,
    file_parts: Sequence[Mapping[str, Any]],
) -> list[ReceivedFile]:
    """Store every file part under the member's own batch directory.

    Never raises for one part: a part that is oversized, malformed, or cannot
    be written becomes a :class:`ReceivedFile` with an ``error``, and the
    delivered block says so.  The alternative — failing the whole message —
    would lose the words the peer sent over a file that is not even the point
    of the message.
    """
    if not file_parts:
        return []
    try:
        with in_home(root):
            directory = agent_path(agent, subagent) / A2A_FILES_DIR / digest(batch)
        directory_error = ""
    except OSError as exc:
        # **A home that cannot be reached fails its files, not the message.**
        # The words the peer sent are still the delivery; each file says why
        # it is not there.
        directory = None
        directory_error = f"could not be saved ({exc})"
    try:
        home_root = Path(root).resolve()
    except OSError:
        home_root = Path(root)
    found: list[ReceivedFile] = []
    total = 0
    for index, part in enumerate(file_parts):
        name = safe_name(part.get("filename"), f"file-{index + 1}")
        media_type = safe_media_type(part.get("mediaType")) or media_type_for(name)
        if index >= MAX_FILES:
            found.append(
                ReceivedFile(
                    name,
                    media_type,
                    error=f"over the {MAX_FILES}-file limit for one message",
                )
            )
            continue
        raw = part.get("raw")
        # **An empty string is an empty file, not a missing part.**  Base64 of
        # zero bytes is `""`, so a peer sending a just-created file is sending
        # this; reading it as "not a file part" would report a file that exists
        # as a malformed one.
        if isinstance(raw, str):
            # Asked of the encoded length first: an oversized part must not be
            # decoded into memory just to be refused.
            if len(raw) * 3 // 4 - 2 > MAX_FILE_BYTES:
                found.append(
                    ReceivedFile(
                        name,
                        media_type,
                        error=(
                            f"over the {human_size(MAX_FILE_BYTES)} limit for one file"
                        ),
                    )
                )
                continue
            try:
                data = base64.b64decode(raw, validate=True)
            except (binascii.Error, ValueError):
                found.append(ReceivedFile(name, media_type, error="not valid base64"))
                continue
            if len(data) > MAX_FILE_BYTES:
                found.append(
                    ReceivedFile(
                        name,
                        media_type,
                        error=(
                            f"over the {human_size(MAX_FILE_BYTES)} limit for one file"
                        ),
                    )
                )
                continue
            if total + len(data) > MAX_TOTAL_BYTES:
                found.append(
                    ReceivedFile(
                        name,
                        media_type,
                        error=(
                            f"over the {human_size(MAX_TOTAL_BYTES)} limit "
                            f"for one message"
                        ),
                    )
                )
                continue
            if directory is None:
                found.append(ReceivedFile(name, media_type, error=directory_error))
                continue
            try:
                written = _write_bytes(directory, name, data)
            except OSError as exc:
                found.append(
                    ReceivedFile(name, media_type, error=f"could not be saved ({exc})")
                )
                continue
            total += len(data)
            found.append(
                ReceivedFile(
                    name,
                    media_type,
                    size=len(data),
                    path=_relative(written, home_root),
                )
            )
            continue
        url = safe_url(part.get("url"))
        if url:
            found.append(ReceivedFile(name, media_type, url=url))
            continue
        if isinstance(part.get("url"), str):
            found.append(ReceivedFile(name, media_type, error="not a usable URL"))
            continue
        found.append(ReceivedFile(name, media_type, error="not a file part"))
    return found


def _write_bytes(directory: Path, name: str, data: bytes) -> Path:
    """Publish *data* at a unique name in *directory*, whole or not at all."""
    directory.mkdir(parents=True, exist_ok=True)
    target = _available(directory, name)
    fd, temporary = tempfile.mkstemp(dir=str(directory), suffix=".part")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        replace_file(Path(temporary), target)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return target


def _available(directory: Path, name: str) -> Path:
    """*name* in *directory*, suffixed until it collides with nothing."""
    target = directory / name
    if not target.exists():
        return target
    stem, suffix = os.path.splitext(name)
    for index in range(1, 1000):
        candidate = directory / f"{stem}-{index}{suffix}"
        if not candidate.exists():
            return candidate
    raise OSError(f"too many files named {name!r} in one batch")


def _relative(path: Path, root: Path) -> str:
    """The agent-facing spelling: relative to the home, forward slashes."""
    try:
        return path.resolve().relative_to(root).as_posix()
    except (OSError, ValueError):
        return path.resolve().as_posix()
