"""The organization document: one home's profiles, shared across a mosquitto domain.

**The third level of configuration is a broker's, not a file's.**  A home's
`slife2.yaml` describes the home and `machine.yaml` the machine; the
organization — which posts exist, what each is, whom it answers to and what
needs a person — belongs to the *domain* all its homes meet on.  So one home
publishes it as a retained MQTT message under the peer network's namespace, and
every home there reads the same document instead of keeping a copy that drifts.

The topic is ``$slife2/v1/organization/{org}/{unit}``.  **Not under `$a2a/v1`**:
that prefix is the published A2A profile's own topic space with exactly four
categories, and a configuration document is a slife2 extension rather than a
second kind of task traffic.  It still rides the same broker and the same
`{org}/{unit}` the mesh meets in, which is what makes it the domain's document.

**A retained message is the distribution, and a file is the durable copy.**  The
publisher's `slife2.yaml` holds the profiles; this module's cache holds what the
broker last said, one file per **domain** — the broker address *and* the
`{org}/{unit}` namespace on it — under the machine's runtime directory.  The
address is part of the key because `a2a_peer_agent:` is a home's section: two homes
on one machine may meet on two brokers, and the same namespace there is two
different domains.  The cache is reconstructible: deleting it costs one fetch,
never the document.

**A document is validated here only structurally.**  What a profile or a post
means is `slife2.libs.host.config`'s question and is asked with the same reader a
local `organization:` section gets, so a shared profile cannot be a shape the
file would have refused.  This module cannot import that one — the loader imports
this module to read the cache — so the two halves are split: bytes and schema
here, profile semantics there.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import slife2.helpers.timeouts as _T
from slife2.libs.host.paths import digest, replace_file, runtime_dir, stage

logger = logging.getLogger(__name__)

#: The one schema this build writes and reads.  A document from a later build is
#: refused by name rather than read as this one's.
SCHEMA = 1

#: Where a domain's document lives: `$slife2/v1/organization/{org}/{unit}`.
TOPIC_PREFIX = "$slife2/v1/organization"

#: What a subscriber watches to hear every domain on one broker.  A publisher
#: needs one topic; the cache is kept from all of them, because a daemon serves
#: whichever homes this machine has registered.
WILDCARD = f"{TOPIC_PREFIX}/+/+"

#: What a document may say at the top level, and the only keys this build reads.
_DOCUMENT_KEYS = ("schema", "publisher", "updated_at", "profiles")


class DocumentError(ValueError):
    """The retained document, or its cached copy, is not one this build reads.

    **Damage is named, not defaulted.**  The caller's answer to this is a refusal
    at the point of use — a config that cannot load, a document that is not
    overwritten — never an empty profile set read as "classic" (SDD Appendix C).
    """


def topic(org: str, unit: str) -> str:
    """The retained topic one domain's organization document lives on."""
    return f"{TOPIC_PREFIX}/{org}/{unit}"


def namespace(topic_name: str) -> tuple[str, str] | None:
    """The `(org, unit)` a document topic names, or None for another topic.

    The profile's org and unit are single topic segments (`A2AMesh`'s identifier
    alphabet), so a document topic has exactly two segments after the prefix and
    anything else is not one this module wrote.
    """
    prefix = TOPIC_PREFIX + "/"
    if not topic_name.startswith(prefix):
        return None
    parts = topic_name[len(prefix) :].split("/")
    if len(parts) != 2 or not all(parts):
        return None
    return parts[0], parts[1]


def cache_path(host: str, port: int, org: str, unit: str) -> Path:
    """Where the last document for one domain was cached on this machine.

    **One file per domain under the machine's runtime**, because the document
    is the domain's and not any one home's: two homes on this machine that meet
    on the same broker in the same namespace read the same bytes, and a home in
    another domain reads another.  The namespace alone is not the domain —
    `a2a_peer_agent:` is a home's section, so two homes may meet in the same
    `{org}/{unit}` on two different brokers.  The name is a digest — a broker
    address and two topic segments rather than a path — and the directory is
    `runtime/`, which `slife2.libs.host.paths` already calls reconstructible.
    """
    return (
        runtime_dir()
        / "organization"
        / f"{digest(f'{host}\x00{port}\x00{org}\x00{unit}')}.json"
    )


def encode(profiles: Mapping[str, Any], publisher: str) -> bytes:
    """One document as this build publishes it, canonical for comparison.

    **Sorted keys and no ASCII escaping**: the publisher compares the bytes it
    would send with the bytes it last sent to decide whether an edit happened,
    and two renderings of one document must be equal or every poll republishes.
    `ensure_ascii=False` keeps a Chinese description readable in a broker's log
    and in the cache file a person opens.
    """
    document = {
        "schema": SCHEMA,
        "publisher": publisher,
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "profiles": profiles,
    }
    return json.dumps(
        document, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def decode(payload: bytes, where: str) -> dict[str, Any]:
    """A document's mapping, or the `DocumentError` naming what it is not.

    Only the envelope is judged here: the schema, the two facts the publisher
    adds, and that `profiles` is a mapping.  Each profile is
    `slife2.libs.host.config._profile`'s to refuse, with the same words a file
    gets.
    """
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, ValueError) as exc:
        raise DocumentError(f"{where}: not a JSON document: {exc}") from exc
    if not isinstance(document, dict):
        raise DocumentError(f"{where}: expected a mapping at the top level")
    unknown = sorted(set(document) - set(_DOCUMENT_KEYS))
    if unknown:
        raise DocumentError(
            f"{where}: unknown key(s) {', '.join(unknown)} — known keys are "
            f"{', '.join(_DOCUMENT_KEYS)}"
        )
    schema = document.get("schema")
    if schema != SCHEMA:
        raise DocumentError(
            f"{where}: schema {schema!r} is not the one this build reads ({SCHEMA})"
        )
    for key in ("publisher", "updated_at"):
        value = document.get(key)
        if not isinstance(value, str) or not value.strip():
            raise DocumentError(f"{where}: `{key}` must be a non-empty string")
    if not isinstance(document.get("profiles"), dict):
        raise DocumentError(f"{where}: `profiles` must be a mapping")
    return document


def read_cache(host: str, port: int, org: str, unit: str) -> dict[str, Any] | None:
    """The cached document for one domain, or None when nothing is cached.

    A missing cache is the ordinary first read — the CLI fetches once and the
    plugin's subscription keeps it — not damage.  A cache that is *there* and
    cannot be decoded is damage and raises, because answering None would send
    the caller to the broker for a document this machine already has a broken
    copy of.
    """
    path = cache_path(host, port, org, unit)
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise DocumentError(f"{path}: cannot be read: {exc}") from exc
    return decode(
        payload,
        f"{path} (the organization document for {org}/{unit} on {host}:{port})",
    )


def write_cache(host: str, port: int, org: str, unit: str, payload: bytes) -> Path:
    """Publish *payload* as one domain's cached document, atomically.

    A reader is another process — the agent server, the CLI — so this is the
    same write-beside-and-rename the home registry uses, and for the same
    reason: a truncating write leaves a zero-length file for as long as the
    bytes take, and the loader refuses what it cannot read rather than
    defaulting it.
    """
    path = cache_path(host, port, org, unit)
    tmp = stage(path, payload.decode("utf-8"))
    try:
        replace_file(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def clear_cache(host: str, port: int, org: str, unit: str) -> bool:
    """Drop one domain's cached document; True when one was there.

    What a cleared retained message means: the domain has no organization any
    more, so the next reader must fail naming the topic rather than keep
    serving the last document somebody published.
    """
    path = cache_path(host, port, org, unit)
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


# ── the live staffing snapshot ─────────────────────────────────────────────
#
# The organization document says which posts *exist*; the roster says which of
# them somebody is on duty for.  The peer plugin holds the mesh, the agent
# server renders the prompt, and the two are different processes — so the
# plugin writes this small snapshot beside the document cache and the prompt
# reads it.  It is a hint with a timestamp, not configuration: a missing or
# damaged file is "not known yet", never a refusal.

ROSTER_SCHEMA = 1
_ROSTER_KEYS = ("schema", "org", "unit", "profile", "updated_at", "posts")


def roster_path(host: str, port: int, org: str, unit: str, profile: str) -> Path:
    """Where one organization's current staffing is written.

    Keyed by the whole domain for `cache_path`'s reason: the cards the snapshot
    is built from are the ones that arrived on *this broker*, and two homes on
    one machine may meet on two brokers.
    """
    return (
        runtime_dir()
        / "organization"
        / f"{digest(f'{host}\x00{port}\x00{org}\x00{unit}\x00{profile}')}-roster.json"
    )


def write_roster(
    host: str,
    port: int,
    org: str,
    unit: str,
    profile: str,
    posts: Mapping[str, Mapping[str, str]],
) -> Path:
    """Write the staffing snapshot atomically.

    `posts` is the profile's whole catalog: a post with no online card is
    `{"agent": "", "status": "unfilled"}`.  The prompt renders it directly, so
    the shape is the reader's and the writer does not add keys the reader does
    not use.
    """
    document = {
        "schema": ROSTER_SCHEMA,
        "org": org,
        "unit": unit,
        "profile": profile,
        "updated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "posts": posts,
    }
    payload = json.dumps(
        document, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    path = roster_path(host, port, org, unit, profile)
    tmp = stage(path, payload.decode("utf-8"))
    try:
        replace_file(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def read_roster(
    host: str, port: int, org: str, unit: str, profile: str
) -> dict[str, Any] | None:
    """The staffing snapshot, or None when the plugin has not written one."""
    path = roster_path(host, port, org, unit, profile)
    try:
        payload = path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise DocumentError(f"{path}: cannot be read: {exc}") from exc
    where = (
        f"{path} (the staffing snapshot for {org}/{unit} profile {profile} "
        f"on {host}:{port})"
    )
    try:
        document = json.loads(payload)
    except (UnicodeDecodeError, ValueError) as exc:
        raise DocumentError(f"{where}: not a JSON document: {exc}") from exc
    if not isinstance(document, dict):
        raise DocumentError(f"{where}: expected a mapping at the top level")
    unknown = sorted(set(document) - set(_ROSTER_KEYS))
    if unknown:
        raise DocumentError(
            f"{where}: unknown key(s) {', '.join(unknown)} — known keys are "
            f"{', '.join(_ROSTER_KEYS)}"
        )
    if document.get("schema") != ROSTER_SCHEMA:
        raise DocumentError(
            f"{where}: schema {document.get('schema')!r} is not the one this "
            f"build reads ({ROSTER_SCHEMA})"
        )
    if not isinstance(document.get("posts"), dict):
        raise DocumentError(f"{where}: `posts` must be a mapping")
    return document


def roster_stamp(
    host: str, port: int, org: str, unit: str, profile: str
) -> tuple[int, int] | None:
    """The snapshot's `(mtime_ns, size)`, or None when it is not there.

    The agent server's prompt re-render is keyed on this: the plugin rewrites
    the file when a card changes, and the next turn renders the staffing
    sentence again without the model asking for it.
    """
    try:
        stat = roster_path(host, port, org, unit, profile).stat()
    except FileNotFoundError:
        return None
    return (stat.st_mtime_ns, stat.st_size)


def fetch_retained(
    host: str, port: int, topic_name: str, *, timeout: float
) -> bytes | None:
    """Read one retained document from *host*:*port*, or None when there is none.

    **A bounded, synchronous read, and that is the bootstrap's need**: a consumer
    home with no cache has to learn the domain's organization before the config
    it is loading can even name the posts, and the CLI is synchronous at that
    point.  The plugin's ongoing subscription is `asyncio`'s and lives in
    `slife2.plugins.a2a.server`; this is only the one ask.

    **A failed read is not an absent document.**  A broker that refused, a
    connect that timed out and a topic nobody retained each have their own
    answer: the first two raise, the third returns None, and the caller's
    refusal says which it got.  Reading a refused connection as "the domain has
    no organization" would send the operator to fix the wrong thing.
    """
    import paho.mqtt.client as mqtt
    from paho.mqtt.enums import CallbackAPIVersion, MQTTProtocolVersion

    result: dict[str, bytes] = {}
    refused: list[str] = []

    def on_connect(client, userdata, flags, reason_code, properties=None) -> None:
        if reason_code.is_failure:
            refused.append(str(reason_code))
            return
        client.subscribe(topic_name, qos=1)

    def on_message(client, userdata, message) -> None:
        result["payload"] = bytes(message.payload)
        client.disconnect()

    client = mqtt.Client(
        CallbackAPIVersion.VERSION2,
        client_id=f"slife2-org-fetch-{uuid.uuid4().hex[:8]}",
        protocol=MQTTProtocolVersion.MQTTv5,
    )
    client.on_connect = on_connect
    client.on_message = on_message
    try:
        client.connect(host, port, keepalive=max(1, int(timeout)))
    except (OSError, ValueError) as exc:
        raise DocumentError(
            f"the broker {host}:{port} could not be reached: {exc}"
        ) from exc
    deadline = time.monotonic() + timeout
    try:
        while not result and not refused and time.monotonic() < deadline:
            client.loop(timeout=_T.timeouts.pacing.broker_poll)
    finally:
        client.disconnect()
    if refused:
        raise DocumentError(f"the broker {host}:{port} refused the read: {refused[0]}")
    return result.get("payload")


def publish_retained(
    host: str,
    port: int,
    topic_name: str,
    payload: bytes,
    *,
    timeout: float,
) -> None:
    """Publish *payload* retained on *topic_name*, and wait for the broker.

    **Synchronous, and that is the tool's need.**  The write tools run on a
    server's event loop; a paho publish driven from a worker thread is the one
    shape that does not depend on which loop that is (Windows' Proactor has no
    `add_reader`, and the mesh's own connections are built where the loop is
    known).  The caller awaits this through `asyncio.to_thread`.

    A refused connection and a publish that never acknowledged are both
    failures: the caller's file now says this home publishes, so a broker that
    did not take the document is a state the plugin retries — not a success the
    model is told.
    """
    import paho.mqtt.client as mqtt
    from paho.mqtt.enums import CallbackAPIVersion, MQTTProtocolVersion

    refused: list[str] = []

    def on_connect(client, userdata, flags, reason_code, properties=None) -> None:
        if reason_code.is_failure:
            refused.append(str(reason_code))

    client = mqtt.Client(
        CallbackAPIVersion.VERSION2,
        client_id=f"slife2-org-pub-{uuid.uuid4().hex[:8]}",
        protocol=MQTTProtocolVersion.MQTTv5,
    )
    client.on_connect = on_connect
    try:
        client.connect(host, port, keepalive=max(1, int(timeout)))
    except (OSError, ValueError) as exc:
        raise DocumentError(
            f"the broker {host}:{port} could not be reached: {exc}"
        ) from exc
    client.loop_start()
    try:
        message = client.publish(topic_name, payload, qos=1, retain=True)
        message.wait_for_publish(timeout)
        if refused:
            raise DocumentError(
                f"the broker {host}:{port} refused the publish: {refused[0]}"
            )
        if not message.is_published():
            raise DocumentError(
                f"the broker {host}:{port} did not acknowledge the publish of "
                f"{topic_name} within {timeout:.0f}s"
            )
    finally:
        client.loop_stop()
        client.disconnect()


def fetch_timeout() -> float:
    """The registry's bound on one retained read, read at the call."""
    return _T.timeouts.ready.organization_document


def publish_check_timeout() -> float:
    """How long a publisher waits to learn whether another home published.

    **Shorter than a consumer's first read.**  A retained message arrives right
    after the subscription is acknowledged, so this only bounds "the topic is
    empty" — and a first publish waiting the consumer's full budget is a create
    that sits for seconds before doing anything.  The consumer's own timeout
    (`fetch_timeout`) stays generous because it bounds a broker that may be a
    network away.
    """
    return _T.timeouts.deliver.name_probe
