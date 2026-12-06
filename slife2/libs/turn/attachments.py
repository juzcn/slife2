"""Attaching images to a turn: three kinds of source, and where they land.

An image reaches the model one way and one way only — `attach_image`, the tool
the model calls for itself:

    看看 D:\\shots\\a.png 上面有什么

is a path in a sentence, and the model attaching it is how it comes to see it.
There is no marker syntax and no harness call; a person writes what they mean and
a model does the one thing a person cannot do for it.

**Three kinds of source**, and only the first is read here:

* a **local path** — read, capped, base64-encoded into a `data:` URL;
* an **`http(s)` URL** — passed on untouched, because the *provider* fetches it
  (OpenAI's `image_url` takes one and Anthropic's `image` block has a `url`
  source), so nothing in this system makes a request anybody did not ask for;
* a **`data:` URI** — already what a provider wants, passed on.

**A source that cannot be read is a refusal, not a failure of the batch.**  One
missing file among five must not cost the other four, so `resolve` answers with
what it attached and what it did not, and the tool's answer says both.  A
refusal that nobody is told about is the outcome worse than either.

**Where the pixels go, and how long they live.**  They are content parts on the
**user message** — the only place a wire here can carry an image, since a tool
result is text on every backend this system speaks.  The live part is what the
model reads now.  The **record** keeps an `[Image:…]` reference to a cabinet copy
(`image_reference`, written by the agent server before the save), so a restored
conversation is text plus that address and `attach_image` is how the picture
comes back.  `image_note` is the fallback for a part that reached the store
without being kept: a failed turn whose provider refused it, or a caller of the
store that is not the agent server.

**And a turn that dies at the provider drops them.**  A picture a provider
refuses is refused again on every request that carries it, and a failed turn's
messages are re-sent by every turn that follows — so one bad attachment would
otherwise end the conversation, and in a server process that outlives the
terminal there would be no way back.  The repair is `drop`, and it leaves the
same sentence in the live list that the row keeps: the two never disagree about
a picture that is no longer in hand.
"""

from __future__ import annotations

import base64
import logging
from collections.abc import Awaitable, Callable, Mapping, MutableSequence, Sequence
from pathlib import Path
from typing import Any

from slife2.helpers.threads import off_loop
from slife2.libs.harness.markers import wrap

logger = logging.getLogger(__name__)

#: Suffix -> media type, for what a provider is told the bytes are.  A suffix
#: this table does not hold is **refused**, not guessed: the header decides how
#: the far end decodes the payload, so a wrong one is bytes nobody can read.
#: `media/adapters._data_uri` refuses an unknown suffix for the same question,
#: and two routes to a provider may not disagree about one thing — the earlier
#: guess here (`image/png` for an SVG or an ICO) is the disagreement this table
#: now closes.
MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

#: How large a local file may be.  Base64 inflates by a third and the whole thing
#: travels in one JSON-RPC message, so a ceiling is required; this one is above
#: any screenshot and below anything that makes a request unreasonable; those
#: two bounds are what set the number.
MAX_BYTES = 20 * 1024 * 1024


def _encode(source: str, base: Path | None = None) -> tuple[str, str]:
    """One source as `(url, refusal)` — exactly one of the two is filled in.

    `base` is where a relative path is resolved: the agent's data directory for
    a model's `attach_image`, so a path a tool printed relative to its working
    directory can be attached.  An absolute path ignores it, and so does a
    `data:` or `http(s)` URL.  A caller with no base (a person's own message)
    leaves a relative path as the process sees it.

    **A `data:` URI and an `http(s)` URL pass straight through**, worth stating
    because it looks like a capability this process does not have: a remote URL
    is not fetched *here*.  It goes on the wire and the **provider** fetches it
    — OpenAI's `image_url` takes one, and Anthropic's `image` block has a `url`
    source — so nothing in this system makes a request anybody did not ask for.

    Anything else is a path on this machine: read, capped, and base64-encoded —
    with the media type its suffix names, or refused when the suffix names none
    this build knows (`MEDIA_TYPES`).  The refusal is the same rule
    `media/adapters._data_uri` applies to the same question: a guessed type is
    bytes the far end cannot decode, and the two routes must not disagree.

    **The reason comes back with the failure, and that is the point of the
    pair.**  This used to answer `""` and leave `resolve` to work out *why* from
    a second `is_file` and a second `stat` — two policies about one file, and the
    one that produced the URL was not the one that explained it.  A failure is
    still a value rather than an exception, because one unreadable source among
    five must not cost the other four — dropping a whole batch on the first
    missing file is the outcome this shape rules out.
    """
    if source.startswith(("data:", "http://", "https://")):
        return source, ""
    path = Path(source).expanduser()
    if base is not None and not path.is_absolute():
        path = base / path
    if not path.is_file():
        return "", f"{source}: no such file"
    media_type = MEDIA_TYPES.get(path.suffix.lower(), "")
    if not media_type:
        return "", (
            f"{source}: {path.suffix or '(no suffix)'} is not an image format "
            f"this knows ({', '.join(sorted(MEDIA_TYPES))}) — the bytes would "
            f"arrive at the provider under a guessed type it cannot decode"
        )
    # **Asked of the file before it is read**, not of the bytes afterwards: an
    # oversized source is refused *without* allocating it, which matters because
    # the cap exists precisely for the file nobody should be holding in memory.
    try:
        size = path.stat().st_size
    except OSError as exc:
        logger.debug("attachment %s could not be stat'd: %s", path, exc)
        return "", f"{source}: could not be read"
    if size > MAX_BYTES:
        logger.warning("attachment %s is %d bytes, over the cap", path, size)
        return "", (
            f"{source}: {size / 1_048_576:.1f} MB, over the "
            f"{MAX_BYTES // 1_048_576} MB limit"
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        logger.debug("attachment %s could not be read: %s", path, exc)
        return "", f"{source}: could not be read"
    return f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}", ""


#: What a caller's cabinet answers for the sources the encoder could not read:
#: **one ask for the whole batch**, because the connection is the caller's and
#: opening it per source would be one open per picture.
Lookup = Callable[
    [list[tuple[str, str]]],
    Awaitable[tuple[list[tuple[str, str]], list[str]]],
]

#: One key, fetched through a caller's own cabinet connection: the URL it
#: resolves to, or `None` when the cabinet does not hold it.
Fetch = Callable[[str], Awaitable[str | None]]


def split(
    sources: Sequence[str], *, base: Path | None = None
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """*sources* split two ways: the pairs, and `(source, refusal)` for the rest.

    The second answer is what `resolve_sources` retries against the cabinet, and
    it is separated here so the direct pass (dedupe, order, one refusal per
    source) is written once.
    """
    pairs: list[tuple[str, str]] = []
    keys: list[tuple[str, str]] = []
    seen: set[str] = set()
    for source in sources:
        if source in seen:
            # Named twice, attached once: the second copy is the same bytes in
            # the same request, and a screenshot is megabytes the model does not
            # read twice.
            continue
        seen.add(source)
        url, refusal = _encode(source, base)
        if refusal:
            keys.append((source, refusal))
            continue
        pairs.append((source, url))
    return pairs, keys


def resolve(
    sources: Sequence[str], *, base: Path | None = None
) -> tuple[list[tuple[str, str]], list[str]]:
    """Those sources, as `([(source, data_url)], refusals)` — one bad one costs
    only itself.  `base` is where a relative path is resolved (`_encode`).

    The source travels back with its encoded form so that a caller can *name*
    what it attached: a data URL is megabytes and is never printed, while the
    answer the model reads has to say which files it was shown — which is also
    what its own history keeps after the pixels are gone.

    **The one place a source becomes bytes**, so the model's tool call and a
    caller passing sources cannot come to different conclusions about the same
    file.  The batch rule is why: dropping the whole list on one unreadable
    source would send four good images away with the missing fifth.
    """
    pairs, keys = split(sources, base=base)
    return pairs, [refusal for _source, refusal in keys]


async def resolve_sources(
    sources: Sequence[str],
    *,
    base: Path | None = None,
    lookup: Lookup | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Like `resolve`, and then ask `lookup` about what it could not read.

    **The second chance is for a `[Image:…]` key.**  A restored conversation
    carries markers instead of pixels, so the string a model passes to
    `attach_image` may be a cabinet path rather than a file or URL — and only the
    cabinet can tell the two apart.  `lookup` is asked **once for the whole
    batch** (`(source, refusal)` pairs in, `(pairs, refusals)` out), because
    opening its connection is the caller's step and doing it per source would
    make a batch of five keys five opens.

    `lookup` is `None` for a caller with no cabinet: every failed source then
    keeps the encoder's own sentence, exactly as `resolve` answers.

    **The split runs off the loop.**  It reads files — up to `MAX_BYTES` each —
    and base64-encodes them, and this coroutine is awaited on the one loop every
    conversation of a server shares: on it, a batch of screenshots stalls turns
    that are attaching nothing (`slife2.helpers.threads` states the rule).
    """
    pairs, keys = await off_loop(split, sources, base=base)
    if not keys or lookup is None:
        return pairs, [refusal for _source, refusal in keys]
    more, refusals = await lookup(keys)
    return pairs + more, refusals


async def from_keys(
    keys: Sequence[tuple[str, str]],
    fetch: Fetch,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Retry each failed source as a cabinet key, through `fetch` — one refusal
    per source either way.

    `fetch` answers the URL the key resolves to, or `None` when the cabinet does
    not hold it; a `fetch` that raises is that source's refusal and not the
    batch's.  The open, the patient and the call are the caller's, because the
    two servers that attach images reach the cabinet differently (`Lookup` says
    why the batch is handed over once).

    A source that is neither a file, a URL nor a key keeps the encoder's own
    sentence — "no such file" — rather than a sentence about the cabinet, which
    is what makes the refusal name the string the model wrote.
    """
    pairs: list[tuple[str, str]] = []
    refusals: list[str] = []
    for source, refusal in keys:
        try:
            url = await fetch(source)
        except Exception as exc:  # noqa: BLE001 - one source's refusal, not the batch's
            # **A harness failure is not a source that is not there.**  The
            # cabinet answering with a shape this build cannot read is the same
            # damage `tool_payload` refuses; reading it as "the cabinet does not
            # hold it" would turn a build mismatch into a confident miss.  Import
            # the type lazily for `slife2.libs.turn.tools`'s reason: attaching a
            # picture must not pull the plugin protocol — and FastMCP — into the
            # loop's import graph.
            from slife2.libs.plugin.protocol import UnreadableAnswer

            if isinstance(exc, UnreadableAnswer):
                raise
            refusals.append(refusal)
            continue
        if not isinstance(url, str) or not url:
            refusals.append(refusal)
            continue
        pairs.append((source, url))
    return pairs, refusals


def inject(messages: MutableSequence[Any], images: Sequence[str]) -> bool:
    """Put the images on the **last user message** in *messages*.  `any placed`.

    The last user message and not the newest message: by the time this runs the
    loop has appended the person's message and nothing else, but on a later turn
    it may have appended a whole exchange — and what is being attached is always
    what somebody said, never a tool result.  The search goes backwards from the
    end to the last user message, and it skips every tool result on the way.

    A message whose content is already parts is extended; a string becomes text
    parts first.  **Idempotent by construction**: a second call with the same
    images appends them again, which is why the caller does this once per turn
    (`attach_image` is asked for once) rather than being relied on not to.

    Returns whether anything was placed, so a caller can tell "attached" from
    "there was no user message to attach it to" — the second being a bug in the
    caller rather than something to report to a person.
    """
    if not images:
        return False
    for message in reversed(messages):
        role = message.get("role") if isinstance(message, dict) else message.role
        if role != "user":
            continue
        content = (
            message.get("content") if isinstance(message, dict) else message.content
        )
        built = (
            [{"type": "text", "text": content}]
            if isinstance(content, str)
            else list(content or [])
        )
        built += [_image_part(url) for url in images]
        if isinstance(message, dict):
            message["content"] = built
        else:
            message.content = built
        return True
    return False


def _image_part(url: str) -> dict[str, Any]:
    """One image, as the wire spells it.

    **One site, because the module's whole argument is that the two routes must
    not come to different conclusions.**  `inject` and `parts` are the two ways
    a picture reaches a conversation — a tool adding one mid-turn and a caller
    naming one up front — and between them this literal was written twice.  It
    is a wire shape rather than a policy, so the two would not have disagreed
    about anything yet; the next field that joins it is where they would.
    """
    return {"type": "image_url", "image_url": {"url": url}}


def parts(prompt: str, urls: Sequence[str]) -> list[dict[str, Any]]:
    """The user's message as content parts: their text, then the images.

    Built before the turn starts and handed to the loop as the message itself,
    which is what the *caller's* `images=` needs — a source resolved up front
    rather than by a tool.  The tool's route uses `inject` instead, because by
    then the message is already in the list.
    """
    return [
        {"type": "text", "text": prompt},
        *(_image_part(url) for url in urls),
    ]


#: The marker a **kept** image's part becomes in the turn log.  Capitals, like
#: `[TURN:…]` and `[DUMP:…]`: this is what the process knows about the picture,
#: not something anybody said (`SDD` §5.5).  The payload is the address
#: the model attaches again from — `key` for bytes the cabinet holds, `source`
#: for a URL the provider fetches — and the fields a reader acts on, nothing
#: else.  The image note is what a picture that was **not** kept leaves.
IMAGE_PREFIX = "[Image:"


def image_reference(
    *, key: str = "", source: str = "", mime: str = "", size: int = 0
) -> str:
    """The address a kept image leaves in the turn row.

    One builder, because the agent server writes it and a test reads it and a
    second spelling would be a second thing to keep in step.  Empty fields are
    omitted rather than written as `""`: a bytes image has a `key` and no
    `source`, a URL image the reverse, and a payload with both empty means the
    caller had nothing to say.
    """
    payload: dict[str, Any] = {}
    if key:
        payload["key"] = key
    if source:
        payload["source"] = source
    if mime:
        payload["mime"] = mime
    if size:
        payload["size"] = int(size)
    return wrap(IMAGE_PREFIX, payload)


def image_url(part: Any) -> str | None:
    """The URL of one `image_url` content part, or None for any other part.

    **One reader of the wire shape.**  The record's keeper and the failed
    turn's repair both have to recognise the same part, and a second spelling
    of `{"type": "image_url", "image_url": {"url": …}}` is a second place for
    the shape to drift.
    """
    if not isinstance(part, dict) or part.get("type") != "image_url":
        return None
    image = part.get("image_url")
    url = image.get("url") if isinstance(image, dict) else None
    return url if isinstance(url, str) and url else None


def image_note(part: dict[str, Any]) -> str:
    """What one image part leaves behind when the pixels are not kept.

    **One function for both keepers**, because the sentence is model-facing text
    twice over: a restored turn reads it, and — after `drop` — the live
    conversation reads it.  Two spellings would be two claims about one
    attachment, and the model has no way to tell which of them is the lie.

    The size is derived from the payload rather than stored: base64 carries four
    characters per three bytes, so the arithmetic is exact enough for a reader
    deciding whether to ask for the picture again.

    **A type it cannot read is named, not guessed.**  A `data:` URL names its
    media type in the header, and a remote URL is named by itself; a part whose
    source is neither — one the record kept without an address, or a `data:` URL
    with no type — was rendered as a bare `image`, a claim about a picture this
    function never had, in the one place a restored turn reads back (SDD Appendix C).  It
    says the source is unnamed instead.
    """
    media_type, _, payload = str(image_url(part) or "").partition(";base64,")
    media_type = media_type.removeprefix("data:") or "an unnamed source"
    size = f", ~{len(payload) * 3 // 4 // 1024} KB" if payload else ""
    return (
        f"[image not stored: {media_type}{size} — the source is in this turn, "
        f"and attaching it again sends it]"
    )


#: The refusals `attach_image` answers with, written once for both servers that
#: serve it — the agent's and the agent task's.  Each is model-facing text twice
#: over, the same argument `image_note` makes: two spellings would be two claims
#: about one call, and the model has no way to tell which of them is the lie.
#: The batch rule is the module's; these are the half that hands it to the model.
NO_SOURCE = (
    "this call named no source; pass the paths, URLs or `data:` "
    "URIs of the images to attach."
)

#: What a call gets when the live list holds no user message to carry the
#: picture — a fault in the caller rather than something to report to a person
#: (`inject` says why it answers a boolean).
NO_MESSAGE = "there is no message here to attach an image to."


def cannot_read_images(model: str) -> str:
    """The refusal a non-vision model's call gets, naming the model and the fix.

    Encoding is refused rather than letting a provider drop the images: the
    refusal is the tool result the model reads, so it can tell the person —
    rather than the harness writing an assistant message on the model's behalf.
    """
    return (
        f"{model} cannot read images, so nothing was attached — "
        f"move to a model whose config lists `image` under `input`."
    )


def cabinet_unreachable(refusal: str, exc: Exception) -> str:
    """One source's refusal when the cabinet could not be asked about it.

    A missing path is not a cabinet failure: the lookup is only how a string
    that failed the encoder is checked against the cabinet's keys, so an
    unreachable cabinet leaves each such source with the encoder's own sentence
    — plus why the second check could not be made, because a key that never got
    its turn is a different fact from a path that is genuinely absent.
    """
    return f"{refusal} (the cabinet could not be reached: {exc})"


#: What a *person* is told when `drop` has just taken their picture away, as
#: opposed to what the model reads where the picture was (`image_note`).
#:
#: Two audiences and so two sentences, which is not the two spellings
#: `image_note` exists to prevent: that rule is about one attachment described
#: twice *to the model*.  This one is an error line, and it has to say what the
#: note cannot — that something went wrong, and that nothing is broken.
DROPPED_IMAGES = (
    "The turn failed, so the attached image(s) were dropped from the "
    "conversation — a picture the provider refuses is refused by every turn "
    "after it. Send the picture again in a new message to attach it again."
)


def drop(
    messages: MutableSequence[Any],
    *,
    kept: Mapping[str, str] | None = None,
) -> int:
    """Replace every attached image in *messages* with its address.  `how many went`.

    **A picture the record already kept leaves its `[Image:…]` reference, not
    the note.**  `kept` maps a part's URL to the reference the row holds; the
    row and a restore say `[Image:key]`, and a live list saying "not stored"
    would disagree with both and lose the model's reattach address.  A picture
    nobody kept — the turn failed before its record, or before this one — has
    no reference and keeps the note.

    **In place, which is the caller's need rather than a convenience.**  This runs
    when a turn has failed, and what it repairs is the live list the *next* turn
    runs on — a copy would leave the poisoned parts exactly where they were.  The
    failure need not be the provider's: a hub or transport failure can take the
    picture with it, which is the deliberate trade `repaired_error` states.  `slife2.libs.store.db.strip_images` answers the same question for a list on its way
    to disk and it copies instead, because its caller's conversation may still be
    reasoning about the picture; that is the whole of the difference between them,
    and the note they leave is `image_note`.

    **The count rather than a boolean, because it is what the caller has to say.**
    A turn that failed with a picture in the conversation has been repaired, and
    the person waiting on it is owed that fact; a turn that failed with no picture
    anywhere is an ordinary failure, and a sentence about images there would be
    noise about something that did not happen.

    **Whole messages, not the tail.**  The caller hands the conversation rather
    than the turn, because a picture an earlier turn already got an answer about
    is still re-sent by every request — and because what this produces is what a
    restore would have produced, where no turn keeps one.  The cost is that the
    model cannot look at that older picture again without being given it again,
    which is the same cost restoring has always had.

    Only parts can hold an image, so a message whose content is still a plain
    string is left alone rather than rewritten into parts it does not need.
    """
    dropped = 0
    for message in messages:
        content = (
            message.get("content") if isinstance(message, dict) else message.content
        )
        if not isinstance(content, list):
            continue
        for index, part in enumerate(content):
            url = image_url(part)
            if url is None:
                continue
            reference = kept.get(url) if kept is not None else None
            content[index] = {
                "type": "text",
                "text": reference or image_note(part),
            }
            dropped += 1
    return dropped
