"""The organization document: one home publishes, every home in the domain reads.

**The broker is the e2e suite's stub**, not mosquitto: it keeps retained
messages, which is the whole mechanism — a document published before a reader
subscribes is still what that reader gets.  What is under test is the harness
around that fact: the retained read the CLI's first run uses, and the tool that
writes the publisher's file and sends the document.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace

import pytest
from fastmcp import Client

from slife2.libs.host import configfile, organization_doc
from slife2.libs.host.config import (
    ORGANIZATION_CREATE,
    ORGANIZATION_REMOVE,
    ORGANIZATION_SET,
    REMOTE,
    TAKE_POST,
    A2ASettings,
    default_config,
    load,
    post_for,
)
from slife2.libs.host.paths import home
from slife2.libs.host.runtime import AgentClaim, read_claim, write_claim
from slife2.libs.plugin.audience import conversation_meta
from slife2.plugins.a2a.mesh import A2AMesh
from slife2.plugins.a2a.server import build_server
from tests.e2e.edges import MqttBroker
from tests.fakes import A_HOME_CONFIG, config_file

AGENT = "jack"

PROFILES = {
    "dev": {
        "mode": "org",
        "posts": {
            "finance": {
                "description": "the finance post",
                "principal": "ceo",
                "approvals": {"default": "human", "expense": "machine"},
            }
        },
    }
}


@pytest.fixture
def broker():
    server = MqttBroker()
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.mark.asyncio
async def test_a_retained_document_is_read_and_absence_is_none(broker) -> None:
    """The first read a consumer's `slife2 run` makes, before any plugin starts.

    A document that was published retained reaches a subscriber that was not
    there when it was published; a topic nobody retained answers None, and that
    is the difference the refusal at config load names.
    """
    topic_name = organization_doc.topic("acme", "eng")
    payload = organization_doc.encode(PROFILES, "/admin/home")
    await asyncio.to_thread(
        organization_doc.publish_retained,
        "127.0.0.1",
        broker.port,
        topic_name,
        payload,
        timeout=2.0,
    )

    found = await asyncio.to_thread(
        organization_doc.fetch_retained,
        "127.0.0.1",
        broker.port,
        topic_name,
        timeout=2.0,
    )
    assert found == payload
    assert organization_doc.decode(found, topic_name)["profiles"] == PROFILES

    missing = await asyncio.to_thread(
        organization_doc.fetch_retained,
        "127.0.0.1",
        broker.port,
        organization_doc.topic("other", "eng"),
        timeout=0.5,
    )
    assert missing is None


@pytest.mark.asyncio
async def test_organization_create_writes_publishes_and_caches(broker) -> None:
    """One call: validate, write this home's publisher copy, publish, cache.

    **The file is the durable copy and the broker is the distribution.**  What
    the tool promises is both — the next start republishes from the file, and a
    home that was never told anything reads the retained document.
    """
    data = home()
    config_file(
        data,
        A_HOME_CONFIG
        + "a2a_peer_agent:\n"
        + "  provider: mosquitto\n"
        + "  host: 127.0.0.1\n"
        + f"  port: {broker.port}\n"
        + "  org: acme\n"
        + "  unit: eng\n",
    )
    config = replace(
        default_config(),
        peer_agent=A2ASettings(
            configured=True,
            broker_host="127.0.0.1",
            broker_port=broker.port,
            org="acme",
            unit="eng",
        ),
    )
    server = build_server(source=lambda: config, connecting=False)

    async with Client(server) as client:
        answer = (
            await client.call_tool(
                ORGANIZATION_CREATE,
                {"profiles": PROFILES},
            )
        ).data

    topic_name = organization_doc.topic("acme", "eng")
    assert answer["topic"] == topic_name
    assert answer["publisher"] == str(data.resolve())
    assert answer["posts"] == {"dev": ["finance"]}

    # The publisher's own file is the durable copy; the config it writes is one
    # the loader accepts, with no `source: broker` left behind.
    written = load(configfile.config_path())
    assert written.organization.publish is True
    assert written.organization.source == "file"
    post = post_for(written, "finance", "dev")
    assert post is not None and post.description == "the finance post"

    # The broker now carries the document, and this machine's cache has it.
    payload = await asyncio.to_thread(
        organization_doc.fetch_retained,
        "127.0.0.1",
        broker.port,
        topic_name,
        timeout=2.0,
    )
    assert payload is not None
    document = organization_doc.decode(payload, topic_name)
    assert document["publisher"] == str(data.resolve())
    assert document["profiles"] == PROFILES
    cached = organization_doc.read_cache("127.0.0.1", broker.port, "acme", "eng")
    assert cached is not None and cached["profiles"] == PROFILES


@pytest.mark.asyncio
async def test_organization_create_refuses_another_homes_document(broker) -> None:
    """A second publisher is refused by name unless it asks to take over."""
    data = home()
    config_file(
        data,
        A_HOME_CONFIG
        + "a2a_peer_agent:\n"
        + "  provider: mosquitto\n"
        + "  host: 127.0.0.1\n"
        + f"  port: {broker.port}\n"
        + "  org: acme\n"
        + "  unit: eng\n",
    )
    topic_name = organization_doc.topic("acme", "eng")
    await asyncio.to_thread(
        organization_doc.publish_retained,
        "127.0.0.1",
        broker.port,
        topic_name,
        organization_doc.encode(PROFILES, "/somebody/else"),
        timeout=2.0,
    )
    config = replace(
        default_config(),
        peer_agent=A2ASettings(
            configured=True,
            broker_host="127.0.0.1",
            broker_port=broker.port,
            org="acme",
            unit="eng",
        ),
    )
    server = build_server(source=lambda: config, connecting=False)

    from fastmcp.exceptions import ToolError

    async with Client(server) as client:
        with pytest.raises(ToolError, match="published by '/somebody/else'"):
            await client.call_tool(
                ORGANIZATION_CREATE,
                {"profiles": PROFILES},
            )
        answer = (
            await client.call_tool(
                ORGANIZATION_CREATE,
                {"profiles": PROFILES, "replace": True},
            )
        ).data
    assert answer["publisher"] == str(data.resolve())


@pytest.mark.asyncio
async def test_the_organization_family_sets_removes_and_clocks_in_and_out(
    broker, monkeypatch
) -> None:
    """The `organization_*` tools, and the run's own clock-in/clock-off.

    A home can hold several organizations at once — one profile each — and the
    run picks one by `--post post.profile`.  `organization_set` and
    `organization_remove` change one post and republish; `peer_agent_take_post`
    and `peer_agent_leave_post` are the run's own binding, recorded in the
    claim the prompt and the card read.
    """
    data = home()
    config_file(
        data,
        A_HOME_CONFIG
        + "a2a_peer_agent:\n"
        + "  provider: mosquitto\n"
        + "  host: 127.0.0.1\n"
        + f"  port: {broker.port}\n"
        + "  org: acme\n"
        + "  unit: eng\n",
    )
    write_claim(AgentClaim.now(AGENT))
    meshes: list[A2AMesh] = []

    async def connect(self) -> None:
        self._connected = True
        meshes.append(self)

    # The clock-in/clock-off tools connect the member so the card can be
    # republished; the mesh's own transport is not this test's subject.
    monkeypatch.setattr(A2AMesh, "connect", connect)
    server = build_server(connecting=False)

    async with Client(server) as client:
        created = (
            await client.call_tool(ORGANIZATION_CREATE, {"profiles": PROFILES})
        ).data
        listed = (
            await client.call_tool(
                "organization_list", {}, meta=conversation_meta(AGENT)
            )
        ).data
        await client.call_tool(
            ORGANIZATION_SET,
            {
                "profile": "dev",
                "post": "reviewer",
                "description": "reads the patch",
                "principal": "coder",
            },
            meta=conversation_meta(AGENT),
        )
        after_set = load(configfile.config_path())
        taken = (
            await client.call_tool(
                REMOTE.tool(TAKE_POST),
                {"post": "finance.dev"},
                meta=conversation_meta(AGENT),
            )
        ).data
        taken_mesh = meshes[-1]
        taken_claim = read_claim(AGENT)
        listed_after = (
            await client.call_tool(
                "organization_list", {}, meta=conversation_meta(AGENT)
            )
        ).data
        left = (
            await client.call_tool(
                "peer_agent_leave_post", {}, meta=conversation_meta(AGENT)
            )
        ).data
        left_mesh = meshes[-1]
        await client.call_tool(
            ORGANIZATION_REMOVE,
            {"profile": "dev", "post": "reviewer"},
            meta=conversation_meta(AGENT),
        )
        after_remove = load(configfile.config_path())

    assert created["profiles"] == ["dev"]
    assert sorted(listed["profiles"]) == ["dev"]
    assert listed["profiles"]["dev"]["posts"] == ["finance"]
    assert listed["post"] == ""

    posts = after_set.organization.profiles["dev"].posts
    assert "reviewer" in posts
    assert posts["reviewer"].description == "reads the patch"

    # **Which posts are filled, and by whom.**  The taken post maps to this
    # agent's own card; the one nobody took is `unfilled`, not absent.
    assert listed_after["holders"]["finance"] == {
        "agent": AGENT,
        "status": "online",
    }
    assert listed_after["holders"]["reviewer"] == {
        "agent": "",
        "status": "unfilled",
    }
    # The leader's question in one field: not everybody is on duty yet.
    assert listed_after["staffed"] is False
    assert listed_after["waiting_for"] == ["reviewer"]

    # The plugin wrote the snapshot the agent server's prompt reads: this
    # run's post is online, the other one is waiting.
    roster = organization_doc.read_roster(
        "127.0.0.1", broker.port, "acme", "eng", "dev"
    )
    assert roster is not None
    assert roster["posts"]["finance"] == {"agent": AGENT, "status": "online"}
    assert roster["posts"]["reviewer"] == {"agent": "", "status": "unfilled"}

    assert taken == {
        "agent": AGENT,
        "post": "finance",
        "profile": "dev",
        "description": "the finance post",
        "principal": "ceo",
        "approvals": {"default": "human", "expense": "machine"},
    }
    # The claim is the binding: take writes it, leave clears it.
    assert taken_claim is not None
    assert (taken_claim.post, taken_claim.post_profile) == ("finance", "dev")
    assert left["post"] == ""
    assert read_claim(AGENT).post == ""

    # **A role taken at runtime is the one `--post` would have taken.**  The
    # mesh that comes with it is the post's: the broker session persists and
    # approvals have their durable inbox.  Clocking off is the classic mesh
    # again — the crossing is a constructor fact, so it is a new mesh.
    assert taken_mesh.session_persistent
    assert taken_mesh.durable is not None
    assert not left_mesh.session_persistent
    assert left_mesh.durable is None
    assert "reviewer" not in after_remove.organization.profiles["dev"].posts


@pytest.mark.asyncio
async def test_a_subagent_cannot_take_or_leave_a_post(broker, monkeypatch) -> None:
    """**A post is the maker's run role, and a subagent is not a post.**

    On the remote network a subagent's call speaks as its maker (`speaker`), so
    the post tools read the whole pair first: a worker's turn must not rewrite
    the maker's claim — its prompt, card and approval rules.
    """
    from fastmcp.exceptions import ToolError

    data = home()
    config_file(
        data,
        A_HOME_CONFIG
        + "a2a_peer_agent:\n"
        + "  provider: mosquitto\n"
        + "  host: 127.0.0.1\n"
        + f"  port: {broker.port}\n"
        + "  org: acme\n"
        + "  unit: eng\n",
    )
    write_claim(AgentClaim.now(AGENT))

    async def connect(self) -> None:
        self._connected = True

    monkeypatch.setattr(A2AMesh, "connect", connect)
    server = build_server(connecting=False)

    async with Client(server) as client:
        await client.call_tool(ORGANIZATION_CREATE, {"profiles": PROFILES})
        with pytest.raises(ToolError, match="a subagent cannot take a post"):
            await client.call_tool(
                REMOTE.tool(TAKE_POST),
                {"post": "finance.dev"},
                meta=conversation_meta(AGENT, "helper"),
            )
        with pytest.raises(ToolError, match="a subagent cannot leave a post"):
            await client.call_tool(
                "peer_agent_leave_post",
                {},
                meta=conversation_meta(AGENT, "helper"),
            )

    claim = read_claim(AGENT)
    assert claim is not None and (claim.post, claim.post_profile) == ("", "")
