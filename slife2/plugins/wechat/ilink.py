"""The iLink ClawBot protocol: WeChat, as much of it as a program may have.

WeChat opens no API to a program.  What exists is a hosted bridge — iLink's
ClawBot endpoints on `ilinkai.weixin.qq.com` — and this module is the whole of
what slife2 knows about it: the headers a request carries, the six endpoints
behind them, the QR handshake that turns a phone into a token, the long poll
that token buys, and the envelopes that mean something other than what their
status code says.

**A library, and not a plugin**, by the test SDD §2.4 states: what holds a
credential is a plugin, and this holds none — a token is handed to it by
`slife2-wechat`, which is the process that owns the session file.  The split
earns its keep: the protocol can be driven end to end with no server anywhere,
because :class:`Http` is the seam and the real implementation is four lines.

Adapted from SiverKing/weixin-ClawBot-API (MIT License).

## Two envelopes a status code does not describe

iLink answers a **revoked or rejected token** with `200 OK` and a body carrying
`errno` / `error` / `retcode` instead of `msgs`.  A client that reads `msgs` and
defaults to "no messages" spins forever against a dead token while every status
question answers `logged_in` — which is why :func:`error_envelope` exists as a
thing named rather than a check inlined at each of the three places it is
needed.

**And the same "no" comes in a second spelling**, which is how this defect came
back after being fixed once.  iLink keeps **one live session per WeChat
account**: scanning a code for a second agent — or on a second machine — with the
same phone retires the older login, and the retired one is then answered
`{"errcode": -14, "errmsg": "session timeout"}` to its polls *and its sends*,
instantly and for as long as the token is offered.  Nothing about that body is
new: it is a rejection wearing a `200`, the thing this section is about.  What
was new is the pair of keys — a reader that knew `errno` and not `errcode` read
it as an empty poll, so the retired session kept a poll loop, kept answering
`logged_in`, and kept **reporting a send as delivered that the bridge had already
thrown away**.  Both pairs are read (see :data:`ENVELOPE_ERROR_KEYS`), and the
window is told its link is down by the same loop that used to spin.

The **`get_updates_buf`** cursor is the other half of the same problem.  iLink
re-serves recent messages until the cursor advances, so a client that does not
persist it re-ingests the whole replay window after every restart.  The cursor
is this client's state and the *file* is the plugin's business; `updates_buf`
is where the two meet.

## Media

An image, voice note or file rides the bridge encrypted with AES-128-ECB and
PKCS#7 padding, and downloaded/uploaded through the WeChat CDN rather than
through the JSON endpoints.  The JSON calls (`getupdates`, `getuploadurl`,
`sendmessage`) carry the metadata and a CDN reference whose `full_url` or
`encrypt_query_param` names the bytes; the `Cdn` seam beside `Http` is where
those transfers happen.  `media_message`, `media_url`, `media_key`,
`encrypt_media` and `decrypt_media` are the pure protocol halves; the
`IlinkClient` methods wrap them with the send and download envelopes.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import quote

import httpx2
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

import slife2.helpers.timeouts as _T

logger = logging.getLogger(__name__)

BASE_URL = "https://ilinkai.weixin.qq.com"

#: Where media lives when the bridge has not handed out a `full_url`: the
#: legacy CDN concatenation, and the upload endpoint built from `upload_param`.
CDN_BASE_URL = "https://novac2c.cdn.weixin.qq.com/c2c"

#: Message item types, as the protocol numbers them.
ITEM_TEXT = 1
ITEM_IMAGE = 2
ITEM_VOICE = 3
ITEM_FILE = 4
ITEM_VIDEO = 5

#: `getuploadurl`'s media types.
MEDIA_IMAGE = 1
MEDIA_VIDEO = 2
MEDIA_FILE = 3
MEDIA_VOICE = 4

#: The voice `encode_type` values, as file suffixes for the transcription tool.
VOICE_SUFFIXES: dict[int, str] = {
    1: "pcm",
    2: "adpcm",
    3: "feature",
    4: "speex",
    5: "amr",
    6: "silk",
    7: "mp3",
    8: "ogg",
}

#: The file formats the AES-128-ECB key length allows, and the ceiling on one
#: media transfer in either direction.  100 MiB is the documented inbound limit;
#: a larger transfer is refused before it is held in memory.
AES_KEY_BYTES = 16
MAX_MEDIA_BYTES = 100 * 1024 * 1024

#: The client the far end is told it is talking to.  `2.4.10` is not this
#: project's version: it is the *bridge's* protocol revision — the release the
#: official `@tencent-weixin/openclaw-weixin` client shipped — and the far end is
#: entitled to answer differently to a different one.
CHANNEL_VERSION = "2.4.10"
ILINK_APP_ID = "bot"


def _client_version(version: str) -> str:
    """The dotted version as `iLink-App-ClientVersion` packs it: `0x00MMNNPP`.

    Derived rather than written beside :data:`CHANNEL_VERSION`, so a protocol
    bump is one edit and the two headers cannot disagree about which release
    this client claims to be.
    """
    parts = [int(part) for part in version.split(".")]
    major, minor, patch = (parts + [0, 0, 0])[:3]
    return str(((major & 0xFF) << 16) | ((minor & 0xFF) << 8) | (patch & 0xFF))


ILINK_APP_CLIENT_VERSION = _client_version(CHANNEL_VERSION)
BOT_AGENT = "slife2-wechat/1.0.0 (python)"


@dataclass(frozen=True)
class Answer:
    """What a call came back with: the status, and the body as it arrived.

    The body stays text because iLink's failures are *envelopes*, not statuses:
    a rejected token is a `200` carrying `{"errno": …}`, so this module has to
    read the body before it can say whether the call worked.  Decoding is
    therefore the caller's — the one place that knows whether a body is
    expected to be JSON.
    """

    status: int
    text: str


class Http(Protocol):
    """One HTTP round trip, as this protocol needs it.

    **The seam is the request, not the socket.**  What a test wants to replace
    is the protocol: a fake answers these six endpoints with the envelopes a
    real bot sees — a scan that redirects to another node, a token that gets
    revoked mid-session — and no socket is involved at all.
    """

    async def __call__(
        self,
        method: str,
        url: str,
        *,
        headers: Mapping[str, str],
        body: Mapping[str, Any] | None,
        timeout: float,
    ) -> Answer: ...


async def request(
    method: str,
    url: str,
    *,
    headers: Mapping[str, str],
    body: Mapping[str, Any] | None,
    timeout: float,
) -> Answer:
    """The real :class:`Http`: one `httpx2` request, and its body as text.

    **A client per call, and deliberately.**  One pooled client would be fewer
    handshakes, but an `aiohttp` session binds to the event loop that made it,
    and a session that outlives its loop across a restart is a known failure.
    A context manager per call cannot be bound to a loop that is gone, and the
    cost is one TCP handshake per poll — against a poll that is a long-poll by
    design.

    Nothing here logs the body.  `get_qrcode_status` answers with the **live
    bot token** in it, so a debug line with the body in it is a credential in a
    plaintext file; this does not have the text to leak.
    """
    kwargs: dict[str, Any] = {} if body is None else {"json": dict(body)}
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(timeout)) as session:
        response = await session.request(method, url, headers=dict(headers), **kwargs)
        logger.debug("ilink %s %s -> %s", method, url, response.status_code)
        return Answer(status=response.status_code, text=response.text)


class Cdn(Protocol):
    """One CDN transfer, as media needs it: ciphertext down, ciphertext up.

    The media path is not JSON — the bridge's encrypted bytes ride a plain HTTP
    body, and the upload answer is a header rather than an envelope — so it is
    its own seam beside :class:`Http`, not a widening of that one.  A test that
    fakes the bridge's JSON endpoints therefore stays the shape it was, and a
    test about media fakes this one.
    """

    async def fetch(self, url: str, *, timeout: float) -> bytes: ...

    async def put(
        self,
        url: str,
        data: bytes,
        *,
        headers: Mapping[str, str],
        timeout: float,
    ) -> tuple[int, Mapping[str, str]]: ...


class HttpCdn:
    """The real :class:`Cdn`: one `httpx2` request per transfer.

    Like :func:`request`, a client per call — a session bound to a loop that
    has gone is the failure this design avoids, and media transfers are rare
    enough that a handshake costs nothing worth holding a session for.
    """

    async def fetch(self, url: str, *, timeout: float) -> bytes:
        async with httpx2.AsyncClient(timeout=httpx2.Timeout(timeout)) as session:
            response = await session.get(url)
            logger.debug("ilink cdn GET -> %s", response.status_code)
            if not 200 <= response.status_code < 300:
                raise RuntimeError(
                    f"the WeChat CDN answered {response.status_code} for a download"
                )
            return response.content

    async def put(
        self,
        url: str,
        data: bytes,
        *,
        headers: Mapping[str, str],
        timeout: float,
    ) -> tuple[int, Mapping[str, str]]:
        async with httpx2.AsyncClient(timeout=httpx2.Timeout(timeout)) as session:
            response = await session.post(url, content=data, headers=dict(headers))
            logger.debug("ilink cdn POST -> %s", response.status_code)
            return response.status_code, {
                str(key).lower(): str(value) for key, value in response.headers.items()
            }


#: The default CDN seam: one instance is stateless and safe to share.
DEFAULT_CDN = HttpCdn()


@dataclass(frozen=True)
class MediaMessage:
    """One inbound media item, as the bridge described it.

    `kind` is `image`, `voice` or `file`; `media` is the CDN reference the
    download and key resolution read.  `aeskey` is `image_item`'s own hex key
    when it carried one, `filename` is `file_item.file_name`, and `text` is
    the transcript WeChat sometimes attaches to a voice note.  `encode_type`
    picks the suffix a saved voice file is given for the transcription tool.
    """

    kind: str
    media: Mapping[str, Any]
    aeskey: str = ""
    filename: str = ""
    text: str = ""
    encode_type: int = 0


def _integer(value: Any, default: int = 0) -> int:
    """A protocol number that may arrive as a number or a numeric string."""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def media_message(item: Mapping[str, Any]) -> MediaMessage | None:
    """One `item_list` element as a :class:`MediaMessage`, or None.

    None is the protocol's own "this item is not media this build can read" —
    an unknown type, a container missing its field, or a media block with no
    CDN reference.  A voice item that already carries `text` without media is
    still readable: that is WeChat's own transcript and needs no download.
    """
    if not isinstance(item, Mapping):
        return None
    raw_type = _integer(item.get("type"))
    if raw_type == ITEM_IMAGE:
        body = item.get("image_item")
        if not isinstance(body, Mapping):
            return None
        media = body.get("media")
        if not isinstance(media, Mapping) or not media:
            return None
        return MediaMessage(
            kind="image",
            media=media,
            aeskey=str(body.get("aeskey") or ""),
        )
    if raw_type == ITEM_VOICE:
        body = item.get("voice_item")
        if not isinstance(body, Mapping):
            return None
        media = body.get("media")
        text = str(body.get("text") or "")
        if not isinstance(media, Mapping) or not media:
            if not text.strip():
                return None
        return MediaMessage(
            kind="voice",
            media=media if isinstance(media, Mapping) else {},
            text=text,
            encode_type=_integer(body.get("encode_type")),
        )
    if raw_type == ITEM_FILE:
        body = item.get("file_item")
        if not isinstance(body, Mapping):
            return None
        media = body.get("media")
        if not isinstance(media, Mapping) or not media:
            return None
        return MediaMessage(
            kind="file",
            media=media,
            filename=str(body.get("file_name") or "file"),
        )
    return None


def media_url(media: Mapping[str, Any]) -> str:
    """Where one media reference can be downloaded from.

    `full_url` is preferred because the bridge may place media on a CDN other
    than the documented legacy base; only when it is absent is the old
    `{cdnBaseUrl}/download?...` concatenation used.
    """
    full = media.get("full_url")
    if isinstance(full, str) and full:
        return full
    param = media.get("encrypt_query_param")
    if isinstance(param, str) and param:
        return f"{CDN_BASE_URL}/download?encrypted_query_param={quote(param, safe='')}"
    raise ValueError("media carries neither `full_url` nor `encrypt_query_param`")


def media_key(media: Mapping[str, Any], *, aeskey: str = "") -> bytes:
    """The 16-byte AES-128 key for one media reference.

    Three spellings exist in the protocol: `image_item.aeskey` is raw hex; a
    `media.aes_key` is base64 of either the 16 raw bytes or the ASCII hex
    string.  All three are resolved here once; anything else is a refusal rather
    than a key guessed out of the wrong length.
    """
    if aeskey:
        try:
            key = bytes.fromhex(aeskey)
        except ValueError as exc:
            raise ValueError(f"the media aeskey is not hex: {exc}") from exc
        if len(key) != AES_KEY_BYTES:
            raise ValueError(
                f"the media aeskey is {len(key)} bytes, not {AES_KEY_BYTES}"
            )
        return key
    encoded = media.get("aes_key")
    if not isinstance(encoded, str) or not encoded:
        raise ValueError("media carries no AES key")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except Exception as exc:  # noqa: BLE001 - any decode failure is the refusal
        raise ValueError(f"media aes_key is not base64: {exc}") from exc
    if len(raw) == AES_KEY_BYTES:
        return raw
    if len(raw) == AES_KEY_BYTES * 2:
        try:
            key = bytes.fromhex(raw.decode("ascii"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(
                f"media aes_key decodes to text that is not hex: {exc}"
            ) from exc
        if len(key) == AES_KEY_BYTES:
            return key
    raise ValueError(
        f"media aes_key is {len(raw)} bytes — neither a 16-byte key nor a "
        "32-character hex key"
    )


def aes_key_header(key: bytes) -> str:
    """A key as an outbound `media.aes_key`: base64 of the ASCII hex string."""
    return base64.b64encode(key.hex().encode("ascii")).decode("ascii")


def encrypt_media(data: bytes, key: bytes) -> bytes:
    """AES-128-ECB + PKCS#7, the bridge's media encryption."""
    padder = padding.PKCS7(128).padder()
    padded = padder.update(data) + padder.finalize()
    encryptor = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
    return encryptor.update(padded) + encryptor.finalize()


def decrypt_media(data: bytes, key: bytes) -> bytes:
    """The inverse of :func:`encrypt_media`; bad padding is a refusal."""
    decryptor = Cipher(algorithms.AES(key), modes.ECB()).decryptor()
    padded = decryptor.update(data) + decryptor.finalize()
    unpadder = padding.PKCS7(128).unpadder()
    return unpadder.update(padded) + unpadder.finalize()


def image_mime(data: bytes) -> str:
    """The image media type a byte header names, or JPEG as WeChat's default.

    The bridge's image item carries no MIME field, so the bytes' own signature
    is what a data URL can honestly name.  PNG, JPEG, GIF and WebP are the
    formats the model wires accept; anything else is named as JPEG rather than
    sent without a type.
    """
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _header(headers: Mapping[str, str], name: str) -> str:
    """One response header, case-insensitively."""
    wanted = name.lower()
    for key, value in headers.items():
        if str(key).lower() == wanted:
            return str(value)
    return ""


def headers(token: str | None = None) -> dict[str, str]:
    """The headers every iLink call carries.

    `X-WECHAT-UIN` is a random number, base64'd, regenerated per call — it is
    what the bridge counts a *device* by, and a constant one is a device that
    never reconnects.  The randomness is load-bearing rather than decorative.
    """
    uin = str(random.randint(0, 0xFFFFFFFF))
    made = {
        "Content-Type": "application/json",
        "AuthorizationType": "ilink_bot_token",
        "X-WECHAT-UIN": base64.b64encode(uin.encode()).decode(),
        "iLink-App-Id": ILINK_APP_ID,
        "iLink-App-ClientVersion": ILINK_APP_CLIENT_VERSION,
    }
    if token:
        made["Authorization"] = f"Bearer {token}"
    return made


def base_info() -> dict[str, str]:
    """The two fields every body carries, saying which client is asking."""
    return {"channel_version": CHANNEL_VERSION, "bot_agent": BOT_AGENT}


#: The keys the bridge says "no" with.  Two spellings of one thing, and the
#: second is not decoration: a session a newer login of the same WeChat account
#: has taken over is answered `{"errcode": -14, "errmsg": "session timeout"}`,
#: which a reader that knew only the first pair read as a healthy empty poll —
#: see the module docstring.  **`errmsg` is deliberately not here**: it is the
#: *text* of a "no", and a body carrying text without a verdict has not said one.
ENVELOPE_ERROR_KEYS = ("errno", "error", "retcode", "errcode")

#: Where that "no"'s own words are read off, most specific first — `errmsg`
#: before the numeric codes because a `-14` is a number nobody can act on.
ENVELOPE_TEXT_KEYS = ("error", "errmsg", "errno", "retcode", "errcode")


def error_envelope(result: Mapping[str, Any]) -> bool:
    """Whether an iLink body is a *failure* wearing a `200`.

    See the module docstring: any of :data:`ENVELOPE_ERROR_KEYS` is the bridge
    saying "no" in a successful response, and a client that only reads `msgs`
    reads every one of them as silence.
    """
    return any(result.get(key) for key in ENVELOPE_ERROR_KEYS)


def envelope_error(result: Mapping[str, Any]) -> str:
    """What the bridge said, in its own words — `""` when it said nothing.

    **The failure and nothing around it**, because every caller is already
    writing that sentence: a caller that handed this to a model prefixed with
    "the server rejected the login" would otherwise have it say "the server
    rejected the login (session rejected by server: session timeout)", and the
    half worth reading is the bridge's (`session timeout`), not ours twice.

    `errmsg` is preferred to the numeric codes for the same reason: a `-14` is a
    number nobody can act on.  An envelope that carries only numbers answers
    with one, which is the bridge being terse rather than this being empty.
    """
    for key in ENVELOPE_TEXT_KEYS:
        if result.get(key):
            return str(result[key])
    return ""


class UnreadableAnswer(RuntimeError):
    """A call whose body was not the JSON object this protocol reads.

    **The third way to fail, and the one that used to be read as success.**  The
    module's docstring names two — "the bridge said no" (an envelope) and
    "there is nothing here to read" — and a body that is not JSON is neither:
    it is something answering that is *not the bridge*.  A proxy's error page
    and a captive portal both arrive as a `200` carrying HTML, and decoding that
    to `{}` made it the same answer as an empty poll: `error_envelope({})` is
    false, so `last_error` was cleared, `validate_session` answered `True`, and
    `wechat_check_status` told the model the link was connected over a bridge
    that was not there.  It is raised rather than read, and every caller already
    has somewhere to put it — `_getupdates` records it as the failure of the
    call, and a task's `send` reports it to the model as text.
    """


def _decoded(answer: Answer, path: str) -> dict[str, Any]:
    """One body, as the object this protocol reads — or the reason it is not.

    A JSON *list*, string or number is as unreadable as HTML here: every
    endpoint answers an object, and one that answers something else has changed
    shape rather than said "no".
    """
    try:
        decoded = json.loads(answer.text)
    except ValueError as exc:
        raise UnreadableAnswer(
            f"{path} answered {answer.status} with a body that is not JSON "
            f"({answer.text[:80]!r})"
        ) from exc
    if not isinstance(decoded, dict):
        raise UnreadableAnswer(
            f"{path} answered {answer.status} with a {type(decoded).__name__}, "
            "not the object this protocol reads"
        )
    return decoded


class IlinkClient:
    """One bot's session: the token, the cursor, and the calls made over them.

    The QR handshake is driven by `slife2-wechat` rather than by this class —
    the login is a *turn*'s worth of waiting and a status a person watches, and
    what belongs here is the four calls it is made of (`fetch_qrcode`,
    `poll_login_status`, `start`, `get_session_dict`).
    """

    def __init__(self, *, http: Http = request, cdn: Cdn = DEFAULT_CDN) -> None:
        self._http = http
        self._cdn = cdn
        self._bot_token: str = ""
        self._base_url: str = BASE_URL
        self._get_updates_buf: str = ""
        #: Each peer's typing ticket and when it was fetched (`monotonic`), for
        #: `pacing.typing_ticket_ttl`.
        self._typing_tickets: dict[str, tuple[str, float]] = {}
        #: The account that scanned the login, as the bridge named it.  It seeds
        #: the status answer's peer; it is **not** the id `getconfig` takes —
        #: that one is each message's sender (`_typing_ticket`).
        self._ilink_user_id: str = ""
        self._ilink_bot_id: str = ""
        #: Who last messaged, so the model can be told who a reply goes to.
        self.last_contact: dict[str, str | None] = {
            "from_id": None,
            "context_token": None,
        }
        #: Session health, and the two are different questions.  `last_error`
        #: is the most recent failure of any kind, `auth_failed` is the one
        #: kind that needs a fresh login rather than a retry.
        self.last_error: str | None = None
        self.auth_failed: bool = False

    # ── The QR handshake ─────────────────────────────────────────────────

    async def fetch_qrcode(self, base_url: str = "") -> dict[str, Any]:
        """A fresh login QR, as the bridge describes it.

        POST first and GET as the second route: the documented call is the POST,
        and the bridge answers the same endpoint on GET when the POST comes
        back without a `qrcode` — kept because a login that cannot start is a
        login that cannot be retried.  This is **a second route to the same
        capability, not a fallback**: it returns the code or fails exactly as
        the POST does, so nothing is given up by taking it.
        **What reaches the GET is a POST that answered and had no `qrcode`**:
        one whose body could not be read raises (`UnreadableAnswer`), because
        taking a second run at a link that just answered something
        unintelligible is how it gets to look healthy.
        """
        data = await self._post(
            "ilink/bot/get_bot_qrcode?bot_type=3",
            {"local_token_list": []},
            base_url,
        )
        if data.get("qrcode"):
            return data
        logger.debug("qr_post_empty action=get_second_route")
        return await self._get("ilink/bot/get_bot_qrcode?bot_type=3", base_url)

    async def poll_login_status(
        self, qrcode: str, base_url: str, verify_code: str | None = None
    ) -> dict[str, Any]:
        """Where one QR is in its life, as one of a small set of facts.

        **The bridge's states are translated here rather than at the caller**,
        because they are its vocabulary and the caller's is a login: `scaned`,
        `confirmed`, `expired`, `binded_redirect`, and the verify-code pair are
        six words for what is a four-state loop, and the loop that acts on them
        is the plugin's.

        `redirect_base` is the one that matters: a code scanned on the wrong
        node answers `scaned_but_redirect`, and a loop that keeps polling the
        original host waits forever for a confirmation that went somewhere
        else.
        """
        endpoint = f"ilink/bot/get_qrcode_status?qrcode={quote(qrcode, safe='')}"
        if verify_code:
            endpoint += f"&verify_code={quote(verify_code, safe='')}"
        status = await self._get(endpoint, base_url)
        state = str(status.get("status", ""))

        if state == "confirmed" or status.get("bot_token"):
            return {
                "bot_token": status.get("bot_token"),
                "baseurl": status.get("baseurl") or status.get("base_url") or base_url,
                "ilink_bot_id": status.get("ilink_bot_id"),
                "ilink_user_id": status.get("ilink_user_id"),
            }
        if state == "binded_redirect" or status.get("binded_redirect"):
            return {"already_connected": True}
        if state == "expired":
            return {"expired": True}
        if state == "scaned_but_redirect":
            redirect_host = status.get("redirect_host")
            if not redirect_host:
                # **The state says the code was scanned and names the host to
                # follow it on.**  Answering `{}` here is indistinguishable from
                # "still waiting", so the watch would poll the original host
                # until its deadline and then report that nobody scanned — the
                # wrong verdict for a login that did happen.  A damaged answer
                # fails as itself.
                raise UnreadableAnswer(
                    "the bridge reported the code scanned but named no redirect host"
                )
            return {"redirect_base": f"https://{redirect_host}"}
        if state == "scaned":
            return {"scanned": True, "verify_code_accepted": bool(verify_code)}
        if state in ("need_verifycode", "verify_code_blocked") or status.get(
            "need_verifycode"
        ):
            if state == "verify_code_blocked":
                return {"verify_code_blocked": True}
            return {"need_verifycode": True, "retry_verifycode": bool(verify_code)}
        if state and state != "wait":
            logger.debug("login_poll status=%s", state)
        return {}

    # ── The session ──────────────────────────────────────────────────────

    async def start(
        self,
        bot_token: str,
        base_url: str = "",
        ilink_user_id: str = "",
        ilink_bot_id: str = "",
    ) -> None:
        """Adopt a token, and the identity that came with it."""
        self._bot_token = bot_token
        self._base_url = base_url or BASE_URL
        self._ilink_user_id = ilink_user_id
        self._ilink_bot_id = ilink_bot_id
        # A ticket belongs to the login that minted it; a new token is a new
        # account as often as not, and a ticket from the old one would be used
        # for the new one's first reply.
        self._typing_tickets.clear()

    async def try_restore_session(
        self, saved: Mapping[str, Any] | None, *, max_age: float
    ) -> bool:
        """Adopt a saved session, if it is neither empty nor too old.

        **Age only** — a token the far end has revoked passes this, which is
        why :meth:`validate_session` exists and why the caller runs them in
        that order.  `max_age` is the caller's, because the lifetime of a
        session is a policy about *this login* and not a fact about the
        protocol — a number about WeChat has no business living in a module
        about everything.
        """
        if not saved:
            return False
        if time.time() - float(saved.get("saved_at") or 0) > max_age:
            logger.debug("session_expired max_age=%s", max_age)
            return False
        bot_token = saved.get("bot_token")
        if not bot_token:
            return False
        await self.start(
            str(bot_token),
            str(saved.get("base_url") or BASE_URL),
            ilink_user_id=str(saved.get("ilink_user_id") or ""),
            ilink_bot_id=str(saved.get("ilink_bot_id") or ""),
        )
        return True

    async def validate_session(self) -> bool:
        """Whether the far end still accepts this token.

        Returns `False` for *any* failure and records why in `last_error`; the
        caller tells the two apart by `auth_failed`, which is set only when the
        far end said no.  A network failure is transient and a revoked token is
        not, and treating them as one thing is how a session gets thrown away
        over a flaky moment.

        An envelope that is neither an error nor a message list is read as
        *valid*: this can only revoke on evidence, and an ambiguous answer is
        not evidence.
        """
        result = await self._getupdates()
        return result is not None and not error_envelope(result)

    async def _getupdates(self) -> dict[str, Any] | None:
        """One `getupdates` call, with the failure it can have already recorded.

        **Both readers of this endpoint are one call**, and this is where the two
        cannot drift apart: :meth:`validate_session` and :meth:`poll_updates` ask
        the same question, advance the same cursor and read the same envelope —
        an error wearing a `200` — and the only difference between them is what
        they want back.  A copy of the envelope handling in each is a copy that
        comes to disagree about what "rejected" is, which is the failure this
        module's docstring was written about.

        `None` means the call did not produce a body to read — a transport error
        or a non-object envelope — and `last_error` says why.  A returned mapping
        has had its envelope decided here: if it is an error, `auth_failed` and
        `last_error` are set; otherwise `last_error` is cleared.  So a caller only
        has to decide the answer that is *its own*, which is the one thing the
        two readers do differently.
        """
        try:
            result = await self._post(
                "ilink/bot/getupdates",
                {"get_updates_buf": self._get_updates_buf, "base_info": base_info()},
            )
        except Exception as exc:  # noqa: BLE001 — recorded, and the loop retries
            self.last_error = str(exc)
            return None
        if not isinstance(result, dict):
            self.last_error = f"unexpected getupdates envelope: {result!r}"
            return None
        if error_envelope(result):
            self.auth_failed = True
            self.last_error = envelope_error(result) or "session rejected"
            return result
        self.last_error = None
        return result

    def get_session_dict(self) -> dict[str, Any]:
        """This session, as the plugin writes it down.

        `saved_at` is stamped here rather than by the writer, so that what is
        saved is when the *login* happened — the age the next start measures.
        """
        return {
            "bot_token": self._bot_token,
            "base_url": self._base_url,
            "ilink_user_id": self._ilink_user_id,
            "ilink_bot_id": self._ilink_bot_id,
            "saved_at": time.time(),
        }

    @property
    def is_logged_in(self) -> bool:
        """Whether there is a token at all.  Not whether it still works."""
        return bool(self._bot_token)

    @property
    def updates_buf(self) -> str:
        """The ack cursor: handing it back tells the bridge what has been seen."""
        return self._get_updates_buf

    @updates_buf.setter
    def updates_buf(self, value: str) -> None:
        self._get_updates_buf = value or ""

    def reject_session(self) -> None:
        """Drop the credentials, after the far end refused them.

        `try_restore_session` adopts a token before anything confirms it, so a
        token that turns out to be dead has to be *removed* — otherwise
        `is_logged_in` keeps answering yes and every status read is a phantom.
        The session file is not touched: forgetting it is the caller's decision
        and a different one.
        """
        self._bot_token = ""
        self._base_url = BASE_URL
        self._get_updates_buf = ""
        self._typing_tickets.clear()
        self._ilink_user_id = ""
        self._ilink_bot_id = ""
        self.last_contact = {"from_id": None, "context_token": None}
        self.last_error = None
        self.auth_failed = False

    def clear_session_faults(self) -> None:
        """Forget the faults, after something proved the link works again."""
        self.last_error = None
        self.auth_failed = False

    # ── Messages ─────────────────────────────────────────────────────────

    async def poll_updates(self) -> list[dict[str, Any]]:
        """Long-poll for messages, advancing the ack cursor.

        **A failed poll returns `[]` rather than raising**, and records why in
        `last_error`.  That is not swallowing an error: the caller's loop is a
        *poll*, and every outcome it can have is a reason to poll again a
        moment later — what it needs from a failure is the fact, which is what
        `last_error` is, so that the status tool can tell the model the link is
        down instead of reporting a healthy session that has been quietly
        collecting nothing for an hour.

        The call itself and the envelope it can wear are :meth:`_getupdates`'s,
        shared with :meth:`validate_session` so the two cannot disagree about
        what a rejection is; what is left here is the cursor and the messages,
        which only this reader wants.
        """
        result = await self._getupdates()
        if result is None or error_envelope(result):
            return []
        self._get_updates_buf = result.get("get_updates_buf") or self._get_updates_buf
        msgs = result.get("msgs")
        return (
            [m for m in msgs if isinstance(m, dict)] if isinstance(msgs, list) else []
        )

    async def send_message(
        self, to_user_id: str, context_token: str, text: str
    ) -> dict[str, Any]:
        """Send one text message.

        The body is the bridge's shape, and every field in it is load-bearing:
        `message_type: 2` and `message_state: 2` are what make it a *sent* text
        rather than a draft, and `client_id` is what the far end deduplicates a
        retry by — so it is random per call rather than derived from the text,
        which would make two identical messages one message.
        """
        return await self._send_items(
            to_user_id,
            context_token,
            [{"type": ITEM_TEXT, "text_item": {"text": text}}],
        )

    async def send_image(
        self, to_user_id: str, context_token: str, data: bytes
    ) -> dict[str, Any]:
        """Upload and send one image, answering the send's envelope."""
        return await self._send_media(to_user_id, context_token, MEDIA_IMAGE, data, "")

    async def send_file(
        self,
        to_user_id: str,
        context_token: str,
        filename: str,
        data: bytes,
    ) -> dict[str, Any]:
        """Upload and send one file, answering the send's envelope."""
        return await self._send_media(
            to_user_id, context_token, MEDIA_FILE, data, filename
        )

    async def _send_items(
        self,
        to_user_id: str,
        context_token: str,
        items: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """One `sendmessage` carrying *items*; one item per call is the rule."""
        client_id = f"slife2-wechat-{random.randint(0, 0xFFFFFFFF):08x}"
        return await self._post(
            "ilink/bot/sendmessage",
            {
                "msg": {
                    "from_user_id": "",
                    "to_user_id": to_user_id,
                    "client_id": client_id,
                    "message_type": 2,
                    "message_state": 2,
                    "context_token": context_token,
                    "item_list": list(items),
                },
                "base_info": base_info(),
            },
        )

    async def _send_media(
        self,
        to_user_id: str,
        context_token: str,
        media_type: int,
        data: bytes,
        filename: str,
    ) -> dict[str, Any]:
        """Encrypt, upload, and send one image or file.

        The protocol's four steps, in order: `getuploadurl` with the plaintext
        size/MD5, ciphertext AES-128-ECB with PKCS#7, a plain POST of the
        ciphertext to the CDN whose answer header is the message's
        `encrypt_query_param`, and a one-item `sendmessage` carrying the media
        object.  The key travels as base64 of its ASCII hex spelling.
        """
        if not data:
            raise ValueError("cannot send empty media")
        if len(data) > MAX_MEDIA_BYTES:
            raise ValueError(
                f"media is {len(data) / 1_048_576:.1f} MB, over the "
                f"{MAX_MEDIA_BYTES // 1_048_576} MB limit"
            )
        key = os.urandom(AES_KEY_BYTES)
        aeskey_hex = key.hex()
        filekey = os.urandom(AES_KEY_BYTES).hex()
        ciphertext = await asyncio.to_thread(encrypt_media, data, key)
        rawsize = len(data)
        rawfilemd5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
        filesize = len(ciphertext)
        answer = await self._post(
            "ilink/bot/getuploadurl",
            {
                "filekey": filekey,
                "media_type": media_type,
                "to_user_id": to_user_id,
                "rawsize": rawsize,
                "rawfilemd5": rawfilemd5,
                "filesize": filesize,
                "no_need_thumb": True,
                "aeskey": aeskey_hex,
                "base_info": base_info(),
            },
        )
        ret = answer.get("ret")
        if error_envelope(answer) or ret not in (None, 0):
            reason = envelope_error(answer) or f"ret={ret}"
            raise RuntimeError(f"the bridge refused the upload: {reason}")
        upload_url = answer.get("upload_full_url")
        if not isinstance(upload_url, str) or not upload_url:
            param = answer.get("upload_param")
            if not isinstance(param, str) or not param:
                raise RuntimeError("the bridge returned no upload URL")
            upload_url = (
                f"{CDN_BASE_URL}/upload?encrypted_query_param="
                f"{quote(param, safe='')}&filekey={quote(filekey, safe='')}"
            )
        status, response_headers = await self._cdn.put(
            upload_url,
            ciphertext,
            headers={"Content-Type": "application/octet-stream"},
            timeout=_T.timeouts.transport.wechat_request,
        )
        if not 200 <= status < 300:
            raise RuntimeError(f"the WeChat CDN answered {status} for an upload")
        encrypted_param = _header(response_headers, "x-encrypted-param")
        if not encrypted_param:
            raise RuntimeError("the WeChat CDN answered without x-encrypted-param")
        media = {
            "encrypt_query_param": encrypted_param,
            "aes_key": aes_key_header(key),
            "encrypt_type": 1,
        }
        if media_type == MEDIA_IMAGE:
            item: dict[str, Any] = {
                "type": ITEM_IMAGE,
                "image_item": {"media": media, "mid_size": filesize},
            }
        elif media_type == MEDIA_FILE:
            item = {
                "type": ITEM_FILE,
                "file_item": {
                    "media": media,
                    "file_name": filename,
                    "len": str(rawsize),
                },
            }
        else:
            raise ValueError(f"media_type {media_type} is not one this sends")
        return await self._send_items(to_user_id, context_token, [item])

    async def download_media(
        self, media: Mapping[str, Any], *, aeskey: str = ""
    ) -> bytes:
        """Fetch and decrypt one inbound media reference.

        The key resolution and the AES step run in a worker thread: a voice
        note or video is megabytes, and this client shares the plugin's event
        loop with every other agent's poll.
        """
        url = media_url(media)
        key = media_key(media, aeskey=aeskey)
        ciphertext = await self._cdn.fetch(
            url, timeout=_T.timeouts.transport.wechat_request
        )
        if len(ciphertext) > MAX_MEDIA_BYTES + AES_KEY_BYTES:
            raise ValueError(
                f"the media is {len(ciphertext) / 1_048_576:.1f} MB, over the "
                f"{MAX_MEDIA_BYTES // 1_048_576} MB limit"
            )
        try:
            return await asyncio.to_thread(decrypt_media, ciphertext, key)
        except Exception as exc:  # noqa: BLE001 - bad padding is a refusal
            raise ValueError(f"the media could not be decrypted: {exc}") from exc

    async def send_typing(
        self, to_user_id: str, context_token: str, status: int = 1
    ) -> dict[str, Any] | None:
        """Show (`status=1`) or hide (`status=2`) the typing indicator.

        Answers `None` when no ticket can be had: a typing indicator is a
        courtesy and a failed one is not a failed turn.  A ticket that *was*
        had and a call the bridge refused are different things, and the refusal
        is logged so a phone that shows nothing has a line to look for.
        """
        ticket = await self._typing_ticket(to_user_id, context_token)
        if not ticket:
            return None
        result = await self._post(
            "ilink/bot/sendtyping",
            {
                "ilink_user_id": to_user_id,
                "typing_ticket": ticket,
                "status": status,
                "base_info": base_info(),
            },
            timeout=_T.timeouts.transport.wechat_config,
        )
        if result.get("ret") not in (None, 0):
            logger.debug(
                "typing_refused peer=%s ret=%s errmsg=%s",
                to_user_id,
                result.get("ret"),
                result.get("errmsg") or "",
            )
        return result

    async def _typing_ticket(self, user_id: str, context_token: str) -> str:
        """The per-conversation ticket a typing indicator needs, cached.

        **`getconfig` takes the peer's id** — the `from_user_id` the message
        carried — and that conversation's `context_token`; the ticket it mints
        is what `sendtyping` displays to that person.  The login's own
        `ilink_user_id` is the account that scanned the code, which is the same
        value only when that account is the one writing.

        A ticket is cached per peer for `pacing.typing_ticket_ttl`, and an empty
        answer is not cached: a bridge that was briefly unavailable must not
        disable the indicator for the rest of the process's life.  The empty
        answer is a warning rather than a debug line, because nothing else will
        say why a phone shows nothing.
        """
        if not user_id:
            # A message with no sender has no conversation to show the hint in;
            # asking `getconfig` without an id only earns `ret=-2`.
            logger.debug("typing_ticket_skipped reason=no_peer")
            return ""
        cached = self._typing_tickets.get(user_id)
        if cached and (
            time.monotonic() - cached[1] < _T.timeouts.pacing.typing_ticket_ttl
        ):
            return cached[0]
        body: dict[str, Any] = {
            "ilink_user_id": user_id,
            "base_info": base_info(),
        }
        if context_token:
            body["context_token"] = context_token
        config = await self._post(
            "ilink/bot/getconfig", body, timeout=_T.timeouts.transport.wechat_config
        )
        ticket = str(config.get("typing_ticket") or "")
        if ticket and config.get("ret") in (None, 0):
            self._typing_tickets[user_id] = (ticket, time.monotonic())
        else:
            logger.warning(
                "typing_ticket_unavailable peer=%s ret=%s errmsg=%s",
                user_id,
                config.get("ret"),
                config.get("errmsg") or "",
            )
            return ""
        return ticket

    # ── The wire ─────────────────────────────────────────────────────────

    async def _get(
        self, path: str, base_url: str = "", *, timeout: float | None = None
    ) -> dict[str, Any]:
        return await self._call("GET", path, None, base_url, timeout=timeout)

    async def _post(
        self,
        path: str,
        body: Mapping[str, Any],
        base_url: str = "",
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return await self._call("POST", path, body, base_url, timeout=timeout)

    async def _call(
        self,
        method: str,
        path: str,
        body: Mapping[str, Any] | None,
        base_url: str,
        *,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        """One call: build the URL, hand it to the seam, decode what comes back.

        A body that is not JSON **raises** (`UnreadableAnswer`) rather than
        decoding to `{}`, which is what it used to do.  The two ways to fail
        named there — "the bridge said no" and "there is nothing here to read" —
        missed the third, and the third is the one that matters: something that
        is not the bridge answering `200` with HTML.  Read as `{}` it was a
        healthy empty poll, so a dead link reported itself online.
        """
        url = f"{base_url or self._base_url}/{path}"
        answer = await self._http(
            method,
            url,
            headers=headers(self._bot_token),
            body=body,
            timeout=timeout or _T.timeouts.transport.wechat_request,
        )
        return _decoded(answer, path)
