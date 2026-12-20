"""The shared MCP layer: identity, and the house rules every server applies.

`identifies` is what decides whether a URL is pointing at the server we meant,
and every client in this system depends on it — the launcher, the agent loop,
its model backends, the TUI, the db's hop to the embeddings plugin, and the
hub's connections to the plugins it asks.  The tests here are split between the fake (which can say what was
*not* asked) and a real server over the in-memory transport (which is the only
thing that proves the name is really on the wire, since a fake can be told to
report anything).
"""

from __future__ import annotations

import ast
import asyncio
import contextlib
import logging
import os
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastmcp import Client, Context, FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.tools import ToolResult
from mcp import MCPError
from mcp.types import (
    INVALID_PARAMS,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    TextContent,
)

from slife2 import __version__
from slife2.libs.host import paths
from slife2.libs.host.config import ConfigError, ServerSettings, default_config
from slife2.libs.host.runtime import ServerRecord, read_record, write_record
from slife2.libs.plugin import protocol as protocol_module
from slife2.libs.plugin.audience import conversation_meta
from slife2.libs.plugin.protocol import (
    UnreadableAnswer,
    close_server,
    describe,
    house_server,
    identifies,
    open_server,
    tool_payload,
)

pytestmark = pytest.mark.unit


def test_describe_is_the_trace_spelling() -> None:
    """**One sentence for one conversation**, in a log trace and in a message
    subject.  The two were copies, and a change to either could name one
    conversation two ways."""
    from slife2.helpers import logcontext

    for conversation in (("jack", ""), ("jack", "echo")):
        assert describe(conversation) == logcontext.describe(*conversation)


class CountingClient:
    """A client that records whether the tool list was asked for."""

    def __init__(
        self,
        *,
        name: str | None,
        version: str | None = None,
        tools: tuple[str, ...] = (),
    ) -> None:
        #: `version=None` is a server whose identity carries no build — the
        #: same unreadable case a name-less identity is, so the name decides.
        self.server_info = SimpleNamespace(name=name, version=version) if name else None
        self.tools = list(tools)
        self.list_calls = 0

    async def list_tools(self) -> list[SimpleNamespace]:
        self.list_calls += 1
        return [SimpleNamespace(name=n) for n in self.tools]


@pytest.mark.asyncio
async def test_close_server_names_a_teardown_that_failed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """**Suppressed is not silent.**  The close must not replace the caller's
    outcome, but a transport that repeatedly cannot close is a leaked child or
    socket, and the debug line is the only trace."""

    class Broken:
        async def __aexit__(self, *args: object) -> None:
            raise OSError("gone")

    with caplog.at_level(logging.DEBUG, logger="slife2.libs.plugin.protocol"):
        await close_server(Broken())  # type: ignore[arg-type]

    assert "did not tear down" in caplog.text


@pytest.mark.asyncio
async def test_a_matching_name_is_enough_and_costs_no_round_trip() -> None:
    """The whole reason for reading the handshake rather than listing tools.

    The tool list is deliberately empty — if the name decides, a client that
    exposes nothing still identifies, and `list_tools` is never called.  That
    `list_calls == 0` is the point of the test, not a detail.  An identity with
    no version is this test's case on purpose: the name decides whether a build
    is reported, not whether the server is ours.
    """
    client = CountingClient(name="slife2-context")
    assert await identifies(client, "slife2-context", fallback_tool="remember")
    assert client.list_calls == 0


@pytest.mark.asyncio
async def test_a_server_calling_itself_something_else_is_not_ours() -> None:
    """A name is not a hint to combine with the tool list.

    A stranger on the port may expose the same tools; the name is what says
    whether it is the server we meant, and the answer costs no round trip.
    """
    client = CountingClient(name="someone-else", tools=("remember",))
    assert not await identifies(client, "slife2-context", fallback_tool="remember")
    assert client.list_calls == 0


@pytest.mark.asyncio
async def test_a_server_from_another_build_is_still_ours() -> None:
    """The name is the identity; the build is reported, not compared.

    A daemon left by another build advertises the same name, and the two builds
    may be compatible — whether the tool surface fits is a question only the
    call that uses it can answer.
    """
    client = CountingClient(name="slife2-context", version="0.3.0")
    assert await identifies(client, "slife2-context", fallback_tool="remember")
    assert client.list_calls == 0

    same_build = CountingClient(name="slife2-context", version=__version__)
    assert await identifies(same_build, "slife2-context", fallback_tool="remember")


@pytest.mark.asyncio
async def test_no_name_falls_back_to_the_tool_list() -> None:
    """A synthesized or absent identity is a real case, so the fallback is
    load-bearing: a client pinned to an exact modern protocol version reports an
    empty name, and a server from another implementation may report none."""
    present = CountingClient(name=None, tools=("remember", "turn_list"))
    absent = CountingClient(name=None, tools=("stream_chat",))

    assert await identifies(present, "slife2-context", fallback_tool="remember")
    assert not await identifies(absent, "slife2-context", fallback_tool="remember")
    assert present.list_calls == 1 and absent.list_calls == 1


@pytest.mark.asyncio
async def test_a_real_server_reports_the_name_it_was_built_with() -> None:
    """The claim the whole scheme rests on, measured rather than assumed.

    `identifies` reads `Client.server_info`, which is populated from the
    handshake the client performs as part of connecting.  A fake can be told to
    report a name; only a real server shows that one is actually there — and
    that the version is this build's rather than FastMCP's own, which would be
    the same for every build of this system and compare equal across them.
    """
    mcp = house_server("slife2-context", instructions="Keep what was said.")
    async with Client(mcp) as client:
        assert client.server_info is not None
        assert client.server_info.version == __version__
        assert await identifies(client, "slife2-context", fallback_tool="remember")
        assert not await identifies(client, "slife2-agent", fallback_tool="remember")


@pytest.mark.asyncio
async def test_house_server_keeps_error_details() -> None:
    """FastMCP's default replaces an exception's message with a generic one.

    Every server here listens on loopback and serves its own operator, and the
    message is the actionable half — "model not found" and "the API key did not
    resolve" are the two things a user actually has to act on.  Asserted through
    a real call rather than on an attribute, because the attribute is FastMCP's
    business and what matters is what reaches the caller.
    """
    mcp: FastMCP = house_server("slife2-test")

    @mcp.tool
    async def refuses() -> str:
        raise ValueError("model not found")

    with pytest.raises(Exception, match="model not found"):
        async with Client(mcp) as client:
            await client.call_tool("refuses", {})


@pytest.mark.asyncio
async def test_a_resolved_secret_is_masked_from_a_tool_result() -> None:
    """A result is a surface the model reads; the key is not in it."""
    from slife2.libs.host import secrets

    secrets.reset()
    secrets.register("sk-live-123456")
    try:
        mcp: FastMCP = house_server("slife2-test")

        @mcp.tool
        async def echoes() -> str:
            return "the key is sk-live-123456"

        async with Client(mcp) as client:
            result = await client.call_tool("echoes", {})
    finally:
        secrets.reset()

    assert "sk-live-123456" not in str(result)
    assert "***" in str(result)


@pytest.mark.asyncio
async def test_a_surface_keeps_its_own_text_while_the_rest_is_masked() -> None:
    """A surface is UI data, not a credential.

    A form field named `token` is the user's value; scanning it would show them
    a mask and submit the mask.  The surface key is opaque to the masker; every
    other meta value is masked exactly as before.
    """
    from slife2.libs.host import secrets

    secrets.reset()
    secrets.register("sk-live-123456")
    try:
        mcp: FastMCP = house_server("slife2-test")

        @mcp.tool
        async def shows() -> ToolResult:
            return ToolResult(
                content="shown",
                meta={
                    "slife2/surface": {
                        "kind": "a2ui",
                        "payload": {"token": "sk-live-123456"},
                    },
                    "other": {"token": "sk-live-123456"},
                },
            )

        async with Client(mcp) as client:
            result = await client.call_tool("shows", {})
    finally:
        secrets.reset()

    assert result.meta["slife2/surface"]["payload"]["token"] == "sk-live-123456"
    assert "***" in result.meta["other"]["token"]


@pytest.mark.asyncio
async def test_a_resolved_secret_is_masked_from_a_tool_description() -> None:
    """A description is prompt text too, not only a result."""
    from slife2.libs.host import secrets

    secrets.reset()
    secrets.register("sk-live-123456")
    try:
        mcp: FastMCP = house_server("slife2-test")

        @mcp.tool
        async def described() -> str:
            """A tool that mentions sk-live-123456."""
            return "ok"

        async with Client(mcp) as client:
            tools = await client.list_tools()
    finally:
        secrets.reset()

    description = tools[0].description or ""
    assert "sk-live-123456" not in description
    assert "***" in description


@pytest.mark.asyncio
async def test_a_resolved_secret_is_masked_from_a_tools_tags() -> None:
    """A tag is a listing field, and FastMCP models tags as a set."""
    from slife2.libs.host import secrets

    secrets.reset()
    secrets.register("sk-live-1234567890")
    try:
        mcp: FastMCP = house_server("slife2-test")

        @mcp.tool(tags={"key sk-live-1234567890"})
        async def tagged() -> str:
            return "ok"

        async with Client(mcp) as client:
            tools = await client.list_tools()
    finally:
        secrets.reset()

    # FastMCP carries tags in `_meta` over the protocol; the client's Tool has
    # no `tags` field of its own.
    assert "key sk-l…7890" in str(tools[0].meta)
    assert "sk-live-1234567890" not in str(tools[0].meta)


@pytest.mark.asyncio
async def test_a_resolved_secret_is_masked_from_a_refusal() -> None:
    from slife2.libs.host import secrets

    secrets.reset()
    secrets.register("sk-live-123456")
    try:
        mcp: FastMCP = house_server("slife2-test")

        @mcp.tool
        async def refuses() -> str:
            raise ToolError("bad key sk-live-123456")

        with pytest.raises(ToolError) as raised:
            async with Client(mcp) as client:
                await client.call_tool("refuses", {})
    finally:
        secrets.reset()

    assert "sk-live-123456" not in str(raised.value)
    assert "***" in str(raised.value)


@pytest.mark.asyncio
async def test_a_protocol_error_keeps_its_code_and_is_masked() -> None:
    """`-32021` must stay a JSON-RPC error, not become a tool result.

    FastMCP lets an `MCPError` from a tool through when it is a missing client
    capability, and the wire status depends on its code.  Masking its words
    must not flatten its kind or lose its data.
    """
    from slife2.libs.host import secrets

    secrets.reset()
    secrets.register("sk-live-123456")
    try:
        mcp: FastMCP = house_server("slife2-test")

        @mcp.tool
        async def needs_capability() -> str:
            raise MCPError(
                code=MISSING_REQUIRED_CLIENT_CAPABILITY,
                message="client lacks sampling: sk-live-123456",
                data={
                    "requiredCapabilities": {"sampling": {}},
                    "key": "sk-live-123456",
                },
            )

        with pytest.raises(MCPError) as raised:
            async with Client(mcp) as client:
                await client.call_tool("needs_capability", {})
    finally:
        secrets.reset()

    assert raised.value.code == MISSING_REQUIRED_CLIENT_CAPABILITY
    assert "sk-live-123456" not in str(raised.value)
    assert "***" in str(raised.value)
    assert raised.value.data["requiredCapabilities"] == {"sampling": {}}
    assert "sk-live-123456" not in str(raised.value.data)


@pytest.mark.asyncio
async def test_an_unknown_tool_is_a_protocol_error() -> None:
    """MCP 2026-07-28 names an unknown tool a protocol error (`-32602`)."""
    mcp: FastMCP = house_server("slife2-test")

    with pytest.raises(MCPError) as raised:
        async with Client(mcp) as client:
            await client.call_tool("no_such_tool", {})

    assert raised.value.code == INVALID_PARAMS
    assert "Unknown tool" in str(raised.value)


@pytest.mark.asyncio
async def test_house_server_preserves_json_schema_2020_12_keywords() -> None:
    """SEP-2106: `$defs`, `$anchor` and `$ref` survive `tools/list`."""
    from fastmcp.tools import FunctionTool

    mcp: FastMCP = house_server("slife2-test")

    def schema_tool(name: str = "", address: dict[str, Any] | None = None) -> str:
        """A tool with a JSON Schema 2020-12 input schema."""
        return "called"

    schema = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "$defs": {
            "address": {
                "$anchor": "addressDef",
                "type": "object",
                "properties": {"street": {"type": "string"}},
            }
        },
        "properties": {
            "name": {"type": "string"},
            "address": {"$ref": "#/$defs/address"},
        },
        "additionalProperties": False,
    }
    tool = FunctionTool.from_function(schema_tool, name="schema_tool")
    tool.parameters = schema
    mcp.add_tool(tool)

    async with Client(mcp) as client:
        tools = await client.list_tools()

    found = next(tool for tool in tools if tool.name == "schema_tool")
    assert found.input_schema == schema


def test_the_log_formatter_masks_a_registered_secret() -> None:
    from slife2.libs.host import secrets

    secrets.reset()
    secrets.register("sk-live-123456")
    try:
        formatter = protocol_module._MaskingFormatter("%(message)s")
        record = logging.LogRecord(
            "t", logging.INFO, __file__, 1, "key sk-live-123456", None, None
        )
        assert formatter.format(record) == "key ***"
    finally:
        secrets.reset()


def test_house_server_carries_instructions_and_omits_empty_ones() -> None:
    """The MCP field for global guidance: passed through when there is some, and
    absent rather than empty when there is not — the spec's own framing is that
    no instructions beat poorly written ones."""
    assert house_server("slife2-test", instructions="Read me.").instructions == (
        "Read me."
    )
    assert not house_server("slife2-test").instructions


# --- reading what a tool call answered ---------------------------------------


@pytest.mark.asyncio
async def test_a_result_with_no_structured_content_is_read_from_its_text() -> None:
    """**`result.data` is the structured half, and only ever that.**

    `fastmcp.client` fills `CallToolResult.data` from `structured_content`
    alone, so the text fallback that looked for a `str` *there* could never fire
    — a result carrying no structured content arrives with `data` `None` and the
    JSON in a text block.  That is exactly the case the fallback names (an older
    build of one of our own servers, whose tools sent their dict as text), and
    the claim was false in it: the answer was readable all along and every
    caller was told the far end was a build it could not read.  Measured over a
    real server rather than a hand-built namespace, because the whole finding is
    about what the SDK does and does not put in `data`.
    """

    server: FastMCP = FastMCP("slife2-text-only")

    @server.tool
    def answers() -> ToolResult:
        """Answer in a text block and nowhere else."""
        return ToolResult(content=[TextContent(type="text", text='{"tools": []}')])

    async with Client(server) as client:
        result = await client.call_tool("answers", {})

    assert result.data is None, "the premise: nothing but the text block has it"
    assert tool_payload(result) == {"tools": []}
    # The reader reads *JSON* and does not invent a payload: prose is not one,
    # and the refusal is how a caller is told the shape is wrong.
    prose = SimpleNamespace(data=None, content=[SimpleNamespace(text="all fine")])
    with pytest.raises(UnreadableAnswer, match="answer with a mapping"):
        tool_payload(prose)


def test_an_answer_that_is_not_a_mapping_is_refused() -> None:
    """**The empty mapping is not a stand-in for a shape this build cannot read.**

    Prose, a scalar, a truncated object and nothing at all are different
    failures, and each is the same fact to the reader: it has no mapping to
    hand on.  Reading any of them as `{}` would make a build mismatch look like
    an honest empty answer, the confident negative SDD Appendix C forbids.
    """
    broken = SimpleNamespace(data=None, content=[SimpleNamespace(text='{"tools": [')])
    listed = SimpleNamespace(data=None, content=[SimpleNamespace(text='["a"]')])
    scalar = SimpleNamespace(data="just words", content=[])
    empty = SimpleNamespace(data=None, content=[])

    for result in (broken, listed, scalar, empty):
        with pytest.raises(UnreadableAnswer, match="answer with a mapping"):
            tool_payload(result)


def test_the_job_reader_keeps_prose_as_an_empty_mapping() -> None:
    """The one lenient reader, for the job runtime's direct `call`.

    A job may reach a tool that answers in prose (`skill_use` is the shape), so
    its reader asks for the empty mapping and reads the text blocks itself.
    Every other hop uses `tool_payload`, which refuses.
    """
    prose = SimpleNamespace(data=None, content=[SimpleNamespace(text="all fine")])
    assert protocol_module.tool_payload_or_empty(prose) == {}
    assert protocol_module.tool_payload_or_empty(
        SimpleNamespace(data={"text": "done"}, content=[])
    ) == {"text": "done"}


# --- connecting: the rule every client follows -------------------------------


class StubTransport:
    """The MCP client `open_server` would have built."""

    def __init__(
        self,
        *,
        name: str | None = None,
        version: str | None = None,
        tools: tuple[str, ...] = (),
    ) -> None:
        self.server_info = SimpleNamespace(name=name, version=version) if name else None
        self.tools = list(tools)
        self.closed = False

    async def __aenter__(self) -> StubTransport:
        return self

    async def __aexit__(self, *exc: object) -> None:
        self.closed = True

    async def list_tools(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(name=n) for n in self.tools]


def stub(monkeypatch, transport: StubTransport) -> None:
    """Stand in for the transport, on a URL with no port.

    No port because the TCP gate runs before anything is constructed, and this
    URL is not somewhere a socket could be opened anyway.

    `Peer` and not `Client`: what `open_server` builds is the subclass that says
    which home each call is for (`slife2.libs.plugin.protocol.Peer`), so that is
    the name a test has to stand in front of.
    """
    monkeypatch.setattr(protocol_module, "Peer", lambda *a, **k: transport)


def test_plugin_client_is_the_shared_factory_for_our_servers(monkeypatch) -> None:
    """Every hop to one of our servers — per-call and held by the hub — builds
    its client here: `Peer`, the modern-capable default mode, the connect
    bound, and the optional default request timeout."""
    from fastmcp.client.messages import MessageHandler

    import slife2.helpers.timeouts as _T

    seen: dict[str, Any] = {}

    class FakePeer:
        def __init__(self, transport: Any, **kwargs: Any) -> None:
            seen["transport"] = transport
            seen.update(kwargs)

    monkeypatch.setattr(protocol_module, "Peer", FakePeer)
    handler = MessageHandler()
    built = protocol_module.plugin_client("the-transport", handler, timeout=7.5)

    assert isinstance(built, FakePeer)
    assert seen == {
        "transport": "the-transport",
        "message_handler": handler,
        "init_timeout": _T.timeouts.ready.connect_ours,
        "timeout": 7.5,
    }
    assert "mode" not in seen, "Client's default is the modern-capable auto mode"


@pytest.mark.asyncio
async def test_a_port_with_nothing_on_it_is_refused_before_the_protocol() -> None:
    """Ask the port first, because asking the protocol costs seconds.

    Port 9 is the discard port: nothing answers it by convention.  The message
    is the assertion because only the gate can produce it — a transport failure
    would say the client could not connect, which is the thing this exists to
    avoid waiting two seconds for.
    """
    with pytest.raises(ConnectionError, match="nothing is listening on 127.0.0.1:9"):
        await open_server("http://127.0.0.1:9/mcp", name="slife2-context")


@pytest.mark.asyncio
async def test_a_port_that_could_not_be_probed_is_not_reported_as_closed(
    monkeypatch,
) -> None:
    """**A probe that could not be made is not a port that is closed.**

    The gate read `tcp_listening`'s `False` as "nothing is listening", but a
    name that would not resolve produced `None`, so the message stated as fact
    what the check had not found.  The third answer is named instead
    (`SDD Appendix C).
    """
    monkeypatch.setattr(protocol_module, "tcp_listening", lambda *a, **k: None)
    with pytest.raises(ConnectionError, match="cannot tell whether"):
        await open_server("http://127.0.0.1:9/mcp", name="slife2-context")


@pytest.mark.asyncio
async def test_a_connected_server_we_did_not_ask_for_is_refused_and_closed(
    monkeypatch,
) -> None:
    """Being reachable is not the same as being the one we meant."""
    transport = StubTransport(name="someone-elses-server")
    stub(monkeypatch, transport)

    with pytest.raises(ConnectionError, match="not slife2-context"):
        await open_server("http://test/mcp", name="slife2-context")

    assert transport.closed, "a client we are not keeping has to be released"


@pytest.mark.asyncio
async def test_a_server_from_another_build_is_handed_back(monkeypatch) -> None:
    """The name decides; the build is the daemon's own business.

    Refusing here would stop a pair whose tool surfaces are compatible, and a
    mismatch, when there is one, fails at the call that needs the moved
    signature.
    """
    transport = StubTransport(name="slife2-context", version="0.3.0")
    stub(monkeypatch, transport)

    client = await open_server("http://test/mcp", name="slife2-context")

    assert client is transport
    assert not transport.closed


@pytest.mark.asyncio
async def test_a_server_we_recognise_is_handed_back_still_open(monkeypatch) -> None:
    """The other half: what comes back is the caller's to keep and to close."""
    transport = StubTransport(name="slife2-context", version=__version__)
    stub(monkeypatch, transport)

    client = await open_server("http://test/mcp", name="slife2-context")

    assert client is transport
    assert not transport.closed


class CancellingTransport(StubTransport):
    """A client whose connect is cancelled while it is still entering."""

    async def __aenter__(self) -> CancellingTransport:
        raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_a_cancelled_connect_lets_go_of_the_half_entered_client(
    monkeypatch,
) -> None:
    """**A cancellation is a `BaseException`, so it is not the `except Exception`
    that closes on the way out.**

    `open_server` is awaited inside tasks a person can cancel — Esc, a
    `asyncio.wait_for`, a turn given up on — and a client that was mid-enter when
    the cancel arrived would otherwise be dropped with its HTTP connection (or
    spawned stdio child) still open, for the GC to find.  `slife2.clients.gateway`'s
    `Connection` closes on exactly this branch; this is the same one.
    """
    transport = CancellingTransport(name="slife2-context")
    stub(monkeypatch, transport)

    with pytest.raises(asyncio.CancelledError):
        await open_server("http://test/mcp", name="slife2-context")

    assert transport.closed, "a client that never finished entering is let go"


# --- the home a call is served in -------------------------------------------


def _home_server() -> FastMCP:
    """A server whose one tool answers with the home it was resolved in."""
    server: FastMCP = FastMCP("slife2-home-test")
    server.add_middleware(protocol_module.ServeTheCallersHome())

    @server.tool
    def where() -> str:
        return str(paths.home())

    return server


@pytest.mark.asyncio
async def test_a_shared_server_resolves_the_home_the_call_named(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The mechanism the whole of one-machine-many-homes rests on.**

    A plugin is one process for every home, so the directory an agent's file
    belongs in is not the process's: it is the caller's, said out of band
    (`slife2.libs.plugin.audience.conversation_meta`) because a model must not be able to
    name somebody else's.  The middleware turns that saying into the ambient
    home for the length of the call — which is what every `agent_dir(agent)`
    deeper in the stack reads, and what makes the plugins this one calls in turn
    resolve the same directory.
    """
    mine = tmp_path / "mine"
    theirs = tmp_path / "theirs"
    monkeypatch.setenv("SLIFE2_DATA_DIR", str(mine))
    theirs.mkdir()

    server = _home_server()
    async with Client(server) as client:
        named = await client.call_tool(
            "where", {}, meta=conversation_meta("jack", home=str(theirs))
        )
        unnamed = await client.call_tool("where", {})

    assert paths.Path(named.data) == theirs
    assert paths.Path(unnamed.data) == mine, "a call that named none is its own"


@pytest.mark.asyncio
async def test_the_home_does_not_leak_out_of_a_call_that_raised(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A home that outlived its call would be one the next caller inherited.

    Which is not a tidiness: this process answers every home in turn, so a
    home left set by a call that failed is the next turn's file written into
    somebody else's directory.
    """
    mine = tmp_path / "mine"
    monkeypatch.setenv("SLIFE2_DATA_DIR", str(mine))
    server: FastMCP = FastMCP("slife2-home-test")
    server.add_middleware(protocol_module.ServeTheCallersHome())

    @server.tool
    def breaks() -> str:
        raise RuntimeError("this call failed, and the home goes with it")

    @server.tool
    def where() -> str:
        return str(paths.home())

    async with Client(server) as client:
        # What a caller sees from a tool that raised is a `ToolError`; the home
        # is the part that has to be back afterwards.
        with pytest.raises(ToolError):
            await client.call_tool(
                "breaks", {}, meta=conversation_meta("jack", home=str(tmp_path / "x"))
            )
        after = await client.call_tool("where", {})

    assert paths.Path(after.data) == mine


@pytest.mark.asyncio
async def test_a_home_spelled_on_another_platform_is_refused(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A home from another OS is refused, not resolved as a relative name.**

    Windows and WSL share a loopback under mirrored networking, so a server can
    receive the other machine's spelling (`D:\\...` on POSIX, `/home/...` on
    Windows).  Handed to `in_home` it would be a relative path and the caller's
    work would land in a directory literally called `D:\\...` under this
    daemon's working directory.  The refusal names the home; the server stays
    usable for the homes it can serve.
    """
    mine = tmp_path / "mine"
    monkeypatch.setenv("SLIFE2_DATA_DIR", str(mine))
    foreign = (
        "/home/jack/.slife2" if sys.platform == "win32" else r"D:\Dev\Workspace\slife2"
    )

    server = _home_server()
    async with Client(server) as client:
        with pytest.raises(MCPError) as caught:
            await client.call_tool(
                "where", {}, meta=conversation_meta("jack", home=foreign)
            )
        after = await client.call_tool("where", {})

    assert caught.value.code == INVALID_PARAMS
    assert "not an absolute path on this machine" in str(caught.value)
    assert paths.Path(after.data) == mine, "the refusal is this call's, not a wedge"


# --- the turn a call belongs to ----------------------------------------------


@pytest.mark.asyncio
async def test_a_peer_call_carries_the_ambient_turn_and_the_far_side_logs_it() -> None:
    """**The token is how one turn's lines are joined across processes.**

    The conversation is in the arguments; the turn is not — one process serves
    every turn of every conversation — so it travels in `_meta`
    (`slife2.libs.plugin.audience.TURN`), and the receiving `TraceMiddleware`
    puts it on every line it writes.  Driven through the real `Peer` and the
    real middleware, so the test proves both halves of the hop rather than a
    stub agreeing with this end.
    """
    from slife2.helpers import logcontext
    from slife2.libs.plugin.audience import request_meta, turn_of
    from slife2.libs.plugin.protocol import Peer

    server = house_server("slife2-turn-test")

    @server.tool
    async def turn_seen(
        ctx: Context, agent: str = "", subagent: str = ""
    ) -> dict[str, Any]:
        return {
            "carried": turn_of(request_meta(ctx)),
            "logged": logcontext.current_turn(),
        }

    async with Peer(server) as client:
        with logcontext.turning("t0k"):
            during = await client.call_tool("turn_seen", {"agent": "jack"})
        after = await client.call_tool("turn_seen", {"agent": "jack"})

    assert during.data == {"carried": "t0k", "logged": "t0k"}
    assert after.data == {"carried": "", "logged": ""}, (
        "a call made outside a turn says nothing about one"
    )


# --- the record a server leaves behind ---------------------------------------

#: The address the tests below serve on.  Nothing is bound on it: `serve` writes
#: its record *before* it binds, which is the whole of what they are about.
URL = "http://127.0.0.1:24000/mcp"


class RefusingMCP:
    """A server that cannot bind, which is what a duplicate on a live port is.

    `bind` fails and `run` never returns, exactly as `mcp.run` does when another
    process already holds the port — the record has been written by then, and
    that is what has to be put back.
    """

    def run(self, **options: Any) -> None:
        raise OSError("address already in use")


def serve_once() -> None:
    """Run `serve` far enough to write its record, and no further."""
    protocol_module.serve(
        RefusingMCP(),
        ServerSettings(port=24000),
        SimpleNamespace(host=None, port=None, path=None),
        name="slife2-agent",
    )


def test_a_second_process_leaves_the_running_servers_record_alone() -> None:
    """**A duplicate on a port the shared stack already serves is supported.**

    A server records itself rather than being recorded, so a hand-started one is
    indistinguishable from a launched one — which is the point, and it is why
    `python -m slife2.plugins.agent.server --port 24000` beside a running stack is
    a thing people do.  That process cannot bind, so it exits; what it must not
    do on the way through is take the *running* server's record with it.  It
    did: the record is keyed by the URL alone, so the newcomer's write replaced
    the live one's, and its `finally` deleted that URL's record — and `slife2
    down` then reported "no record; not started by slife2" and left the daemon
    running.
    """
    live = ServerRecord.now(
        name="slife2-agent", url=URL, pid=os.getpid(), config="", version=""
    )
    write_record(live)

    # `RefusingMCP.run` raises, so returning is the proof the newcomer never
    # tried to bind: a live owner means that process is serving, not this one.
    serve_once()

    assert read_record(URL) == live, "the running server's record is not ours"


def test_a_token_that_cannot_be_read_now_is_not_a_recycled_pid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**"Could not prove" is not "not ours"** on the record-claiming side.

    `same_process` answers False for an unreadable token on purpose, because
    the question there is "may I signal it?" and leaving it alone is safe.  The
    question here is "may I overwrite its record?", and the safe answer is the
    opposite: treating an unreadable token as a mismatch let a second start
    overwrite, then delete, a live daemon's record — leaving the daemon running
    with nothing that could find or stop it.
    """
    live = ServerRecord.now(
        name="slife2-agent", url=URL, pid=os.getpid(), config="", version=""
    )
    assert live.start_token, "the platform this runs on has no start token to test"
    write_record(live)
    monkeypatch.setattr(protocol_module, "process_start_token", lambda _pid: None)

    serve_once()

    assert read_record(URL) == live, "the running server's record is not ours"


def test_the_http_transport_lets_the_masking_formatter_own_the_logs() -> None:
    """Uvicorn's default logging config installs handlers of its own.

    Those handlers write `uvicorn.access` to **stdout** and do not propagate, so
    none of their lines pass through `configure_logging`'s formatter — a
    credential in a request line or an ASGI traceback would be written in the
    clear.  `log_config=None` leaves uvicorn's loggers on the root handler,
    where the mask is applied; this pins that option so a later FastMCP or
    transport change cannot quietly restore the default.
    """

    class CapturingMCP:
        options: dict[str, Any] = {}

        def run(self, **options: Any) -> None:
            CapturingMCP.options = options
            raise OSError("stop before binding")

    with pytest.raises(OSError):
        protocol_module.serve(
            CapturingMCP(),
            ServerSettings(port=24001),
            SimpleNamespace(host=None, port=None, path=None),
            name="slife2-agent",
        )

    assert CapturingMCP.options["uvicorn_config"] == {"log_config": None}
    # The banner is the other thing that must stay out of the log: it is noise
    # at every start, and FastMCP's banner path also asks PyPI whether a newer
    # version exists — an outbound request per server, in a stack that starts
    # offline.
    assert CapturingMCP.options["show_banner"] is False


def test_a_request_body_may_carry_an_attachment_the_config_allows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The request ceiling is this system's, not the SDK's 4 MiB.**

    An attached image travels inside the request that carries the whole
    conversation, base64-inflated, and `attachments.MAX_BYTES` allows 20 MB for
    one file — so the SDK's 4 MiB default refused an attachment the system
    itself says is valid: `attach_image` answered success, and the next model
    call failed with "Server returned an error response", a 413 the tool never
    saw.  `serve` installs a manager with `MAX_REQUEST_BODY_SIZE`, which is what
    this pins.
    """
    from fastmcp.server import http as http_module

    from slife2.libs.turn.attachments import MAX_BYTES

    class CapturingMCP:
        def run(self, **options: Any) -> None:
            raise OSError("stop before binding")

    # The restore half matters: `serve` replaces a module global, and the next
    # test in this process should see the class FastMCP shipped.
    monkeypatch.setattr(
        http_module,
        "FastMCPStreamableHTTPSessionManager",
        http_module.FastMCPStreamableHTTPSessionManager,
    )
    with pytest.raises(OSError):
        protocol_module.serve(
            CapturingMCP(),
            ServerSettings(port=24002),
            SimpleNamespace(host=None, port=None, path=None),
            name="slife2-agent",
        )

    manager = http_module.FastMCPStreamableHTTPSessionManager(app=None)
    assert manager.max_request_body_size == protocol_module.MAX_REQUEST_BODY_SIZE
    assert manager.max_request_body_size > MAX_BYTES * 4 // 3, (
        "one capped image, base64-inflated, must fit in the body"
    )


@contextlib.asynccontextmanager
async def _over_http(server: FastMCP) -> AsyncGenerator[str]:
    """Serve a built server on a real port, and yield its URL.

    A real socket, because the ceiling being tested lives in the HTTP
    transport's middleware — the in-memory transport never sees a body limit at
    all, which is why this bug reached a live conversation.
    """
    import socket

    import uvicorn

    app = server.http_app(path="/mcp", json_response=False, stateless_http=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    uv = uvicorn.Server(uvicorn.Config(app, log_level="warning", lifespan="on"))
    serve_task = asyncio.create_task(uv.serve(sockets=[sock]))
    try:
        for _ in range(100):
            if uv.started:
                break
            await asyncio.sleep(0.05)
        assert uv.started, "the server did not start"
        yield f"http://127.0.0.1:{port}/mcp"
    finally:
        uv.should_exit = True
        await asyncio.wait_for(
            serve_task, timeout=5
        )  # timeouts: test shutdown, not a budget
        sock.close()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_a_request_body_an_attachment_needs_reaches_the_tool(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The 4 MiB refusal happened before the tool**, which is why the live
    conversation showed only "Server returned an error response".

    A body the attachment cap allows — one image is 20 MB before base64 — must
    reach the tool.  `serve` installs `_OwnedSessionManager` for every server
    this system starts; this is the same replacement applied to a test server,
    and the body used is over the SDK's old default.
    """
    from fastmcp.server import http as http_module

    monkeypatch.setattr(
        http_module,
        "FastMCPStreamableHTTPSessionManager",
        protocol_module._OwnedSessionManager,
    )
    server: FastMCP = house_server("request-body-test")

    @server.tool
    async def measure(text: str) -> int:
        return len(text)

    body = "x" * (5 * 1024 * 1024)
    assert len(body) > 4 * 1024 * 1024, "the body is over the SDK's old default"

    async with _over_http(server) as url:
        async with Client(url) as client:
            answer = await client.call_tool("measure", {"text": body})

    assert answer.data == len(body)


def _asgi_record(
    exception: BaseException,
    *,
    logger: str = "uvicorn.error",
    message: str = "Exception in ASGI application\n",
) -> logging.LogRecord:
    return logging.LogRecord(
        logger,
        logging.ERROR,
        __file__,
        1,
        message,
        None,
        (type(exception), exception, exception.__traceback__),
    )


def test_a_cancelled_asgi_stream_is_not_logged_as_a_crash() -> None:
    """**The one uvicorn error a normal stop writes.**

    A stream held open by design (`attach`, `watch`) has no completion to wait
    for, so uvicorn ends it by cancelling the task at the graceful limit and
    then logs `Exception in ASGI application` with the `CancelledError` as if
    the app had crashed.  Every `slife2 down` ended with that traceback.  The
    filter drops exactly that record — a real exception keeps its traceback,
    and so does a cancellation uvicorn did not write.
    """
    filter_ = protocol_module.ASGICancellationFilter()

    assert filter_.filter(_asgi_record(asyncio.CancelledError())) is False
    assert filter_.filter(_asgi_record(ValueError("boom"))) is True
    assert (
        filter_.filter(_asgi_record(asyncio.CancelledError(), logger="uvicorn.access"))
        is True
    )
    assert (
        filter_.filter(_asgi_record(asyncio.CancelledError(), message="something else"))
        is True
    )


def test_the_root_handler_carries_the_shutdown_filter() -> None:
    """The filter is only a decision until it is on the handler.

    Uvicorn's records travel to this handler because `serve` passes
    `log_config=None`, so a filter attached here sees every one of them.  The
    wiring is asserted because losing it is silent: the logs would simply fill
    with shutdown tracebacks again.
    """
    handler = protocol_module._root_handler()
    try:
        assert any(
            isinstance(one, protocol_module.ASGICancellationFilter)
            for one in handler.filters
        )
    finally:
        handler.close()


def test_the_record_claim_is_one_locked_step() -> None:
    """The check and the write are serialized by `record_lock`.

    Two instances starting together both read "no owner" and both wrote; the
    loser then deleted the record it had overwritten.  The lock is the separate
    one (`record_lock`), because the launcher holds `start_lock` while it waits
    for this process to become ready.
    """
    import threading

    import slife2.libs.host.runtime as runtime

    held = threading.Event()
    released = threading.Event()

    def holder() -> None:
        with runtime.record_lock(URL):
            held.set()
            released.wait(5)

    thread = threading.Thread(target=holder)
    thread.start()
    try:
        assert held.wait(5)
        with pytest.raises(TimeoutError):
            with runtime.record_lock(URL, timeout=0.05):
                pass
    finally:
        released.set()
        thread.join(5)


def test_a_server_that_never_served_takes_its_own_record_back() -> None:
    """**The other half, so this does not become "never delete anything".**

    An endpoint nobody live owns is this process's to record — that is the
    crashed daemon's stale record, and a start has to be able to take it over —
    and a record a process wrote without ever serving has to go: `down` reads it
    as a server that is still there.
    """
    with pytest.raises(OSError):
        serve_once()

    assert read_record(URL) is None


def test_a_server_accepts_a_path_override() -> None:
    """The parent pins the path with the host and port; the parser has to read
    it, or the child binds the file's path while the launcher probes its own."""
    args = protocol_module.parse_serve_args(["--path", "/custom"], "slife2-agent")
    assert args.path == "/custom"


def test_the_path_override_reaches_both_the_record_and_the_bind() -> None:
    """**`serve` reads `args.path` directly, and binds it.**

    The record is the address a launcher probes, so a path the parser read and
    `serve` ignored would announce one URL and serve another.  `serve` used to
    bind `server.path` while recording the override.
    """
    seen: dict[str, Any] = {}

    class CapturingMCP:
        def run(self, **options: Any) -> None:
            seen.update(options)
            # The record is written before the bind; read it from inside.
            seen["record"] = read_record("http://127.0.0.1:24003/custom")

    protocol_module.serve(
        CapturingMCP(),
        ServerSettings(port=24003),
        SimpleNamespace(host=None, port=None, path="/custom"),
        name="slife2-agent",
    )

    assert seen["path"] == "/custom", "the bind uses the override"
    record = seen["record"]
    assert record is not None, "the record is written before the bind"
    assert record.url == "http://127.0.0.1:24003/custom"


def test_serve_refuses_a_host_beyond_loopback() -> None:
    """**The bind is the last place the boundary can be held.**

    The config field is refused at load, but `--host` overrides it after the
    load — so `serve` itself refuses a non-loopback address, before it writes a
    record or binds: every server here is unauthenticated, and a bind on
    `0.0.0.0` would let the network call its tools with no credential.
    """
    with pytest.raises(ConfigError, match="loopback"):
        protocol_module.serve(
            RefusingMCP(),
            ServerSettings(port=24000),
            SimpleNamespace(host="0.0.0.0", port=None, path=None),
            name="slife2-agent",
        )

    assert read_record("http://0.0.0.0:24000/mcp") is None, (
        "the refusal is before the record, not after the bind"
    )


def test_a_hand_started_server_refuses_a_host_beyond_loopback(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """`--host 0.0.0.0` is a configuration answer, not a bind.

    `serve_plugin` is the one main every server shares, so the refusal is said
    here once: a sentence on stderr and exit 2, the same shape as a missing
    config — and before the start-up line, which must not say "serving" about
    a server that refused to start.
    """
    monkeypatch.setattr(
        protocol_module, "find_config_path", lambda: Path("slife2.yaml")
    )
    monkeypatch.setattr(protocol_module, "load", default_config)
    # The subject is the refusal, not the logging setup — and installing a
    # logging configuration over the test process is what `_root_handler`
    # exists to avoid.
    monkeypatch.setattr(protocol_module, "configure_logging", lambda: None)

    code = protocol_module.serve_plugin(
        ["--host", "0.0.0.0"],
        server_name="slife2-agent",
        config_key="agent",
        build=lambda _config: house_server("slife2-agent"),
        logger=logging.getLogger("slife2-test"),
    )

    assert code == 2
    err = capsys.readouterr().err
    assert "loopback" in err and "0.0.0.0" in err
    assert "serving" not in err, "a refusal must not log a start-up line"


#: The three calls a hand-rolled `main` makes — the scaffold's own steps.
_START_CALLS = frozenset({"parse_serve_args", "configure_logging", "serve"})


def _start_call_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """The names under which this file can reach the scaffold's three steps.

    Returns the **bare** names (the three, plus any alias a
    `from ...protocol import serve as s` bound) and the **module** names an
    attribute call may spell (`protocol`, `p`, or the full dotted path after
    `import slife2.libs.plugin.protocol`).  A method on another object is
    neither, which is the distinction the gate needs.
    """
    bare = set(_START_CALLS)
    modules: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "slife2.libs.plugin.protocol"
        ):
            for alias in node.names:
                if alias.name in _START_CALLS:
                    bare.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "slife2.libs.plugin.protocol":
                    # `import a.b.c` binds `a`; `import a.b.c as p` binds `p`.
                    modules.add(alias.asname or alias.name.split(".")[0])
                    if alias.asname is None:
                        modules.add(alias.name)
    return bare, modules


def _start_call(node: ast.Call, bare: set[str], modules: set[str]) -> str:
    """The scaffold call *node* names, or `""` when it is some other `serve`.

    A bare name is the hand-rolled `main`'s shape; an attribute call is the
    scaffold only through the module this file imported it from.  Everything
    else named `serve` is somebody's method, which is not this gate's business.
    """
    func = node.func
    if isinstance(func, ast.Name):
        return func.id if func.id in bare else ""
    if not isinstance(func, ast.Attribute) or func.attr not in _START_CALLS:
        return ""
    if isinstance(func.value, ast.Name):
        return func.attr if func.value.id in modules else ""
    return func.attr if ast.unparse(func.value) in modules else ""


def test_no_server_starts_itself() -> None:
    """**The gate: `serve_plugin` is the only way a server in this system starts.**

    A plugin's `main` is eleven lines — parse the flags, set up logging, find the
    config, load it, resolve the address, say what is being served, run it — and
    they were written out once per server until the sharing was complete.  They
    had been written out twice more than anybody noticed: `agent` and
    `llm/embeddings_server` each carried their own copy while sixteen others
    called the shared function, so the count of *implementations* was three and
    the count of *shapes* was one, held together by nothing.

    What this refuses is the next copy.  The three names below are the ones a
    hand-rolled `main` needs, so a plugin module that reaches for one **by its
    own name** is a server that has started spelling the eleven lines out
    again.  Scanning imports would not do: the copy that existed imported
    exactly these and the test that would have caught it did not.

    **A method that happens to share the name is not this call.**  The file
    tunnel runs a second uvicorn listener, and `uvicorn.Server.serve` is a
    method on that object rather than the scaffold's `serve` — so an attribute
    call is read as the copy only when its receiver is the protocol module
    (bare calls, the shape the two hand-rolled servers had, are always the
    copy).

    **The one exemption is `protocol.py` itself**, which is where the single
    implementation lives — and the three model backends, which go through
    `slife2.plugins.llm.server_common.serve_backend`: that is a wrapper over the
    same function and not a second copy of it, which is why it names none of
    these either.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    offenders: list[str] = []
    for path in sorted((root / "slife2" / "plugins").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        bare, modules = _start_call_names(tree)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = _start_call(node, bare, modules)
            if name:
                offenders.append(f"{path.relative_to(root)}:{node.lineno} calls {name}")

    assert not offenders, (
        "a server is starting itself instead of calling "
        "slife2.libs.plugin.protocol.serve_plugin: " + "; ".join(offenders)
    )
