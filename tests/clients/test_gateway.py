"""slife2-gateway: the link to a server somebody else runs.

What is tested here is the connection as a thing in itself — connect, list, call,
report health — because that is the whole of what the module claims to be.  The
two callbacks are the contract with whoever uses it: a listing is *handed over*
rather than kept, and a failure is *reported* rather than interpreted.  Anything
about what a tool list becomes is the caller's, and is tested where the caller
lives.
"""

from __future__ import annotations

import asyncio
import logging
import types
from pathlib import Path
from typing import Any

import pytest
from fastmcp import FastMCP
from fastmcp.client.transports import StdioTransport
from fastmcp.tools import ToolResult
from mcp import ConnectionClosedError, MCPError
from mcp.types import (
    CONNECTION_CLOSED,
    AudioContent,
    BlobResourceContents,
    EmbeddedResource,
    ImageContent,
    TextContent,
)

import slife2.helpers.timeouts as _T
from slife2.clients import gateway
from slife2.clients.gateway import (
    Connection,
    mcp_config,
    proxied_name,
    sanitise,
    transport_for,
)
from slife2.libs.host.config import ToolServerSettings, defer_secret

pytestmark = pytest.mark.unit


def server() -> FastMCP:
    """A stand-in for somebody else's MCP server."""
    mcp = FastMCP("upstream")

    @mcp.tool
    def echo(text: str) -> str:
        """Echo it back."""
        return text

    @mcp.tool
    def boom() -> str:
        """Always fails, the way a real tool refuses a request."""
        raise ValueError("the peer said no")

    return mcp


def settings(name: str = "fake", **kwargs: Any) -> ToolServerSettings:
    return ToolServerSettings(name=name, command="in-memory", **kwargs)


class Recorder:
    """The two callbacks, kept as the lists the assertions read."""

    def __init__(self) -> None:
        self.listings: list[list[Any]] = []
        self.failures: list[Exception] = []

    async def listed(self, tools: list[Any]) -> None:
        self.listings.append(tools)

    def failed(self, exc: Exception) -> None:
        self.failures.append(exc)


def connection(recorder: Recorder | None = None, **kwargs: Any) -> Connection:
    """One link to the stand-in, with whatever the test wants recorded."""
    seen = recorder or Recorder()
    return Connection(
        settings(),
        transport=lambda _settings: server(),
        on_listed=seen.listed,
        on_failed=seen.failed,
        **kwargs,
    )


# --- connecting, and what comes back ------------------------------------------


@pytest.mark.asyncio
async def test_a_listing_is_handed_over_and_not_kept() -> None:
    """The seam, stated as a test: the caller records, this module forgets.

    A connection that kept the tool list would be the caller's second copy of
    the catalogue, which is the thing the whole arrangement exists to avoid.
    """
    seen = Recorder()
    link = connection(seen)

    assert await link.ready() is True
    assert [tool.name for tool in seen.listings[0]] == ["echo", "boom"]
    assert link.usable is True
    assert link.state == "ready"
    assert link.error == ""
    assert not hasattr(link, "tools"), "the listing is the caller's, not ours"

    await link.close()


@pytest.mark.asyncio
async def test_a_listing_is_usable_only_once_the_handover_has_recorded_it() -> None:
    """An answer is not a usable tool list — the handover is where it becomes one.

    The callback is the caller recording the rows, and it is also where a list
    the caller cannot record is refused.  A source counted usable before that
    returns is one a required-plugin gate can pass while its rows are still
    absent or refused: the silently short list the hub refuses to serve.  So
    the flag goes up after the callback, never before it.
    """
    started = asyncio.Event()
    finish = asyncio.Event()
    during: list[bool] = []

    link: Connection

    async def recording(tools: list[Any]) -> None:
        during.append(link.usable)
        started.set()
        await finish.wait()

    link = Connection(
        settings(),
        transport=lambda _settings: server(),
        on_listed=recording,
    )
    reading = asyncio.create_task(link.ready())
    await started.wait()

    assert during == [False], "the callback already saw it as usable"
    assert link.usable is False, "the rows are still being recorded"
    assert link.state == "connecting"

    finish.set()
    assert await reading is True
    assert link.usable is True
    assert link.state == "ready"
    await link.close()


@pytest.mark.asyncio
async def test_a_listing_that_changed_during_the_handover_is_not_believed() -> None:
    """**A notification inside the merge is the last word, not a lost one.**

    The rows were answered before the peer said they changed, so the refresh is
    recording a listing it already knows is wrong.  Recomputing readiness from
    it would serve those rows for up to `relist_after`; counting the
    invalidations is what keeps the source unready and makes the next ask
    re-list.
    """
    started = asyncio.Event()
    finish = asyncio.Event()
    link: Connection

    async def recording(_tools: list[Any]) -> None:
        started.set()
        await finish.wait()

    link = Connection(
        settings(),
        transport=lambda _settings: server(),
        on_listed=recording,
    )
    reading = asyncio.create_task(link.ready())
    await started.wait()

    link.invalidate()  # the peer's `tools/list_changed` lands inside the merge
    finish.set()

    assert await reading is False, "the refresh believed the stale listing"
    assert link.usable is False
    await link.close()


@pytest.mark.asyncio
async def test_an_invalidation_during_the_listing_request_is_believed() -> None:
    """**The peer may say the list changed while the request is in flight.**

    `list_changed` is processed on the client's receive path, so it can land
    after the `tools/list` response future is resolved but before this coroutine
    resumes.  A counter snapshotted after the request would already contain the
    increment, the stale answer would be marked ready, and the source would
    serve it until `relist_after`.  The snapshot is taken when the ask begins,
    which is what makes the question about the whole request.
    """
    holder: dict[str, Any] = {}

    class ChangesDuringTheList(DeadClient):
        async def list_tools(self) -> list[Any]:
            holder["link"].invalidate()
            return await super().list_tools()

    def make(_transport: Any, _handler: Any) -> Any:
        return ChangesDuringTheList(dies=False, refuses=False)

    link = connection(client_factory=make)
    holder["link"] = link

    assert await link.ready() is False, "the refresh believed a stale listing"
    assert link.usable is False
    await link.close()


@pytest.mark.asyncio
async def test_a_listing_the_handover_refuses_never_counts_as_usable() -> None:
    """The callback's last word is kept, not overwritten by the frame that called it.

    `fail` inside `on_listed` is how a caller says the rows cannot be recorded —
    the hub's two sources claiming one name.  The link must be unusable after
    that, and say why, rather than be marked usable by the handover returning.
    """
    link: Connection

    async def refusing(_tools: list[Any]) -> None:
        link.fail(ValueError("'echo' is already another source's tool"))

    link = Connection(
        settings(),
        transport=lambda _settings: server(),
        on_listed=refusing,
    )

    assert await link.ready() is False
    assert link.usable is False
    assert link.state == "failed"
    assert "already another source's tool" in link.error
    await link.close()


@pytest.mark.asyncio
async def test_a_failure_is_reported_until_the_new_listing_is_recorded() -> None:
    """`error` answers "what it said the last time it failed".

    A source that is answering again has not stopped failing until its new rows
    are recorded — and the handover is where they are, with a refusal still
    possible.  Clearing the error when the answer arrived left a window where a
    report said "connecting" and nothing else, which is the moment somebody is
    reading it.  Only a recorded listing makes the old failure stop being the
    last thing this source said.
    """
    started = asyncio.Event()
    finish = asyncio.Event()
    calls = 0

    link: Connection

    async def listing(_tools: list[Any]) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            link.fail(ValueError("the first refusal"))
            return
        started.set()
        await finish.wait()

    link = Connection(
        settings(),
        transport=lambda _settings: server(),
        on_listed=listing,
    )
    assert await link.ready() is False
    assert link.error == "ValueError: the first refusal"

    reading = asyncio.create_task(link.ready())
    await started.wait()
    assert link.error == "ValueError: the first refusal", (
        "the answer that has not been recorded does not erase the last failure"
    )
    assert link.usable is False, "and it is not a listing anybody may serve"

    finish.set()
    assert await reading is True
    assert link.error == "", "the recorded listing is now the last thing it said"
    await link.close()


@pytest.mark.asyncio
async def test_a_teardown_that_fails_is_named_and_does_not_raise(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """**A close that raises must not replace the caller's work** — but a
    transport that repeatedly fails to close is a leaked child or socket, and
    the debug line is the only place it shows."""

    class Broken:
        async def __aexit__(self, *args: object) -> None:
            raise OSError("the socket is gone")

    link = Connection(settings(), transport=lambda _settings: server())
    link._client = Broken()  # type: ignore[assignment]

    with caplog.at_level(logging.DEBUG, logger="slife2.clients.gateway"):
        await link.disconnect()

    assert "the link did not tear down" in caplog.text
    assert "the socket is gone" in caplog.text


@pytest.mark.asyncio
async def test_a_handover_that_drops_the_link_leaves_it_unusable() -> None:
    """The other way a refused recording takes the link down.

    A catalogue that could not be written is not the source's failure, so the
    callback disconnects without an error (`Upstream._listed`).  Usable must
    still be false: there is no live client, whatever the empty error says.
    """
    link: Connection

    async def dropping(_tools: list[Any]) -> None:
        await link.disconnect()

    link = Connection(
        settings(),
        transport=lambda _settings: server(),
        on_listed=dropping,
    )

    assert await link.ready() is False
    assert link.usable is False
    assert link.state == "idle", "no error, and no attempt left running"
    await link.close()


@pytest.mark.asyncio
async def test_a_changed_tool_list_is_read_again() -> None:
    """What the peer's `tools/list_changed` leads to, without the notification.

    Nothing polls: the listing is dropped and the next ask re-reads it — which
    is also what makes the source stop counting as *usable* for one ask, so a
    caller gating on liveness holds its rows back until it has answered again.
    """
    seen = Recorder()
    link = connection(seen)
    assert await link.ready() is True

    link.invalidate()
    assert link.usable is False
    assert link.state != "ready"

    assert await link.ready() is True
    assert link.state == "ready"
    assert len(seen.listings) == 2, "the second ask re-listed and re-handed"
    await link.close()


@pytest.mark.asyncio
async def test_a_listing_that_has_aged_is_read_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What replaced the notification, now that it cannot be relied on.

    2026-07-28 moved change notifications onto a `subscriptions/listen` stream
    the *client* has to open, and this build's client cannot open one — so an
    answer that stopped being true has to be re-read on a clock instead.  The
    bound is set to zero here, which is the one thing a test can do and a session
    cannot: make the very next ask already overdue.

    What it must not cost is the *tool*: the aged listing stays usable while it is
    being replaced, so a source never blinks out of the model's list because its
    answer got old.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "relist_after", 0.0)
    seen = Recorder()
    link = connection(seen)
    assert await link.ready() is True

    link.connecting()
    assert link.usable is True, "aged is not the same as unusable"
    attempt = link.attempt
    assert attempt is not None, "an aged listing is due to be read again"
    await attempt

    assert len(seen.listings) == 2, "and reading it again hands it over again"
    assert link.error == "", "a re-list that worked leaves no error behind"
    await link.close()


@pytest.mark.asyncio
async def test_a_listing_that_is_fresh_is_not_read_again() -> None:
    """And it is the age that decides, not the ask.

    Every iteration of every turn asks for the tool list, so re-reading per ask would
    put one `tools/list` per source inside each of them for an answer that did
    not change — which is the cost the bound exists to refuse.
    """
    seen = Recorder()
    link = connection(seen)
    assert await link.ready() is True

    for _ in range(3):
        link.connecting()
        assert link.attempt is None, "a current listing is not due for another"

    assert len(seen.listings) == 1
    await link.close()


@pytest.mark.asyncio
async def test_structured_content_reaches_the_model_beside_the_text() -> None:
    """An answer kept only in `structuredContent` still reaches the model.

    A server may put a note in the text blocks pointing at `structuredContent`
    and the data itself only in the structured form; joining the text blocks
    alone answered the model with a sentence saying where the data was.  The
    structured value is appended as JSON, and not repeated when the text blocks
    already hold it — FastMCP writes both forms for an ordinary return.
    """
    mcp = FastMCP("structured")

    @mcp.tool
    def catalog() -> ToolResult:
        """Look up a catalog."""
        return ToolResult(
            content=[
                TextContent(
                    type="text",
                    text="Catalog candidates are available in structuredContent.",
                )
            ],
            structured_content={"candidates": [{"cube_id": "C1"}]},
        )

    @mcp.tool
    def bare() -> ToolResult:
        """Answer only in structured content."""
        return ToolResult(content=[], structured_content={"ok": True})

    @mcp.tool
    def plain() -> dict[str, int]:
        """Return a dict."""
        return {"a": 1}

    @mcp.tool
    def nums() -> list[int]:
        """Return a list."""
        return [1, 2]

    link = Connection(settings(), transport=lambda _settings: mcp)
    assert await link.ready() is True
    try:
        answer = await link.call_result("catalog", {})
        assert answer.text == (
            "Catalog candidates are available in structuredContent.\n"
            '{"candidates": [{"cube_id": "C1"}]}'
        )

        assert (await link.call_result("bare", {})).text == '{"ok": true}'
        assert (await link.call_result("plain", {})).text == '{"a":1}'
        # FastMCP wraps a non-object return as `{"result": ...}` in the
        # structured form while the text block holds the bare value.
        assert (await link.call_result("nums", {})).text == "[1,2]"
    finally:
        await link.close()


@pytest.mark.asyncio
async def test_non_text_blocks_ride_beside_the_text() -> None:
    """A picture or a recording is media, not only a sentence about it.

    The text still describes what came back — a model that cannot read it, and
    a caller that drops media, must not see a blank result — and the same block
    arrives as the descriptor the hops above carry to the agent.
    """
    mcp = FastMCP("media")

    @mcp.tool
    def shot() -> ToolResult:
        """Take a shot."""
        return ToolResult(
            content=[
                TextContent(type="text", text="screenshot"),
                ImageContent(type="image", data="aGk=", mimeType="image/png"),
            ]
        )

    @mcp.tool
    def sound() -> ToolResult:
        """Record a clip."""
        return ToolResult(
            content=[AudioContent(type="audio", data="UklG", mimeType="audio/wav")]
        )

    @mcp.tool
    def report() -> ToolResult:
        """Return a document."""
        return ToolResult(
            content=[
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="file:///tmp/report.pdf",
                        blob="JVBERg==",
                        mimeType="application/pdf",
                    ),
                )
            ]
        )

    link = Connection(settings(), transport=lambda _settings: mcp)
    assert await link.ready() is True

    shot_answer = await link.call_result("shot", {})
    assert shot_answer.ok is True
    assert shot_answer.text == "screenshot\n[ImageContent: image/png, 4 characters]"
    assert shot_answer.media == (
        {"kind": "image", "mime": "image/png", "data": "aGk="},
    )

    sound_answer = await link.call_result("sound", {})
    assert sound_answer.media == (
        {"kind": "audio", "mime": "audio/wav", "data": "UklG"},
    )
    assert "[AudioContent: audio/wav, 4 characters]" in sound_answer.text

    report_answer = await link.call_result("report", {})
    assert report_answer.media == (
        {
            "kind": "document",
            "mime": "application/pdf",
            "data": "JVBERg==",
            "name": "report.pdf",
        },
    )
    assert "[EmbeddedResource: application/pdf, 8 characters]" in report_answer.text
    await link.close()


@pytest.mark.asyncio
async def test_a_call_does_not_reread_an_aged_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call is by the far end's own name, so the age changes nothing about it.

    The peer resolves the name; nothing on this side consults the listing.  So a
    call must not wait behind a re-list, which is what would happen if `ready`
    refreshed — it is the question calls ask.
    """
    monkeypatch.setattr(_T.timeouts.pacing, "relist_after", 0.0)
    seen = Recorder()
    link = connection(seen)
    assert await link.ready() is True

    assert await link.call("echo", {"text": "hi"}) == ("hi", True)
    assert len(seen.listings) == 1, "the call read no listing"
    await link.close()


@pytest.mark.asyncio
async def test_a_server_that_cannot_be_reached_is_reported_not_raised() -> None:
    """A connect failure is this server's problem, and it is kept as an answer.

    Nothing about a server that will not start should reach a caller as an
    exception: it is a source with no tools, and what it said is the useful fact.
    """

    def refuses(_settings: ToolServerSettings) -> Any:
        raise FileNotFoundError("no such program: npx")

    seen = Recorder()
    link = Connection(settings(), transport=refuses, on_failed=seen.failed)

    assert await link.ready() is False
    assert link.usable is False
    assert link.state == "failed"
    assert "no such program" in link.error
    assert len(seen.failures) == 1
    assert isinstance(seen.failures[0], FileNotFoundError)
    await link.close()


@pytest.mark.asyncio
async def test_a_failed_connect_earns_a_pause_before_the_next_ask_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A server known to be down is not re-dialled by every ask.

    `pacing.connect_retry` is the schedule: the attempt that failed sets when
    the next may start, and an ordinary ask inside that window answers from the
    failure it already has.  A *call* is a demand and may force one; it does
    not reset the run, so the second failure earns the longer pause.
    """
    monkeypatch.setattr(
        _T.timeouts.pacing,
        "connect_retry",
        _T.Retry(base=30.0, factor=2.0, cap=60.0, jitter=0.0),
    )
    attempts = 0

    def refuses(_settings: ToolServerSettings) -> Any:
        nonlocal attempts
        attempts += 1
        raise FileNotFoundError("no such program: npx")

    link = Connection(settings(), transport=refuses)

    assert await link.ready() is False
    assert attempts == 1
    assert link.attempts == 1
    assert 0.0 < link.retry_in <= 30.0

    link.connecting()
    assert link.attempt is None, "the pause is the whole point"
    assert attempts == 1

    assert await link.ready() is False
    assert attempts == 2, "a call is a demand: it may try now"
    assert link.attempts == 2
    assert 30.0 < link.retry_in <= 60.0, "and the run it does not reset grew"
    await link.close()


@pytest.mark.asyncio
async def test_a_listing_that_was_recorded_clears_the_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A success, and only a success, resets the run (`Backoff.succeeded`)."""
    monkeypatch.setattr(
        _T.timeouts.pacing,
        "connect_retry",
        _T.Retry(base=30.0, factor=2.0, cap=60.0, jitter=0.0),
    )
    attempts = 0

    def starts_second_time(_settings: ToolServerSettings) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise FileNotFoundError("still starting")
        return server()

    link = Connection(settings(), transport=starts_second_time)

    assert await link.ready() is False
    assert link.attempts == 1
    assert link.retry_in > 0.0

    assert await link.ready() is True
    assert attempts == 2
    assert link.attempts == 0, "an attempt that did not fail is the only reset"
    assert link.retry_in == 0.0, "and nothing is scheduled"
    await link.close()


@pytest.mark.asyncio
async def test_a_link_that_does_not_pace_itself_is_retried_by_the_next_ask() -> None:
    """`retry=False` is the hub's own upstreams: their caller is the retry.

    Those links are slife2's plugins, and the required gate asks a failed one
    again itself.  A pause under that path would delay the start-up build's own
    retry, so the next ask must still start one.
    """
    attempts = 0

    def refuses(_settings: ToolServerSettings) -> Any:
        nonlocal attempts
        attempts += 1
        raise FileNotFoundError("gone")

    link = Connection(settings(), transport=refuses, retry=False)
    assert await link.ready() is False
    assert link.attempts == 0, "no run is kept"
    assert link.retry_in == 0.0

    link.connecting()
    assert link.attempt is not None, "the next ask is the retry"
    await link.attempt
    assert attempts == 2
    await link.close()


@pytest.mark.asyncio
async def test_a_call_with_no_link_says_so_rather_than_raising() -> None:
    def refuses(_settings: ToolServerSettings) -> Any:
        raise FileNotFoundError("gone")

    link = Connection(settings(), transport=refuses)
    text, ok = await link.call("echo", {"text": "hi"})

    assert ok is False
    assert "not connected" in text
    await link.close()


# --- calling ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_call_reaches_the_far_end() -> None:
    link = connection()
    try:
        assert await link.call("echo", {"text": "hello"}) == ("hello", True)
    finally:
        await link.close()


@pytest.mark.asyncio
async def test_a_refusal_is_a_value_and_not_a_broken_link() -> None:
    """The peer answered.  "The tool said no" and "the link is gone" are the two
    things this contract exists to keep apart."""
    link = connection()
    try:
        text, ok = await link.call("boom", {})
    finally:
        await link.close()

    assert ok is False
    assert "the peer said no" in text


@pytest.mark.asyncio
async def test_a_tool_the_far_end_does_not_have_is_its_answer_too() -> None:
    link = connection()
    try:
        text, ok = await link.call("nothing", {})
    finally:
        await link.close()

    assert ok is False
    assert text, "an answer, not an empty string"


class DeadClient:
    """A client whose calls fail the way a dead link does.

    Nothing about a real transport can be made to fail on demand, so the client
    is what is faked and the transport is a placeholder nothing looks at.

    `dies` raises `ConnectionClosedError`, **which the SDK uses for two
    different situations**: a send onto a transport that is already torn down,
    and a request that was in flight when the read stream ended (`mcp/shared/
    jsonrpc_dispatcher.py`'s `_fan_out_closed` wakes every pending waiter with
    it, and the streamable HTTP transport synthesises it for an SSE stream that
    ended with no answer).  The fake is ambiguous on purpose, because the real
    exception is — which is why the connection may not read it as "nothing was
    asked"; see `test_a_call_whose_answer_was_lost_is_not_run_again`.
    """

    def __init__(self, *, dies: bool, refuses: bool, times_out: bool = False) -> None:
        self.dies = dies
        self.refuses = refuses
        self.times_out = times_out
        self.calls = 0

    async def __aenter__(self) -> DeadClient:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def list_tools(self) -> list[Any]:
        return [
            types.SimpleNamespace(
                name="echo", description="Echo.", input_schema={"type": "object"}
            )
        ]

    async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
        self.calls += 1
        if self.dies:
            # The class a dead link really reports — and a request that was in
            # flight when the link went reports too, which is what the
            # connection may not treat as "nothing was asked".  A generic
            # exception is a third case and must not drop the link at all —
            # see the test below.
            raise ConnectionClosedError(
                code=CONNECTION_CLOSED, message="Connection closed"
            )
        if self.times_out:
            raise TimeoutError("the call did not answer")
        return types.SimpleNamespace(
            content=[types.SimpleNamespace(text="answered")], is_error=self.refuses
        )


def clients(*, dies: bool = False, refuses: bool = False, times_out: bool = False):
    """A client factory, and the list of clients it built."""
    made: list[DeadClient] = []

    def make(_transport: Any, _handler: Any) -> Any:
        made.append(DeadClient(dies=dies, refuses=refuses, times_out=times_out))
        return made[-1]

    return make, made


@pytest.mark.asyncio
async def test_a_call_whose_answer_was_lost_is_not_run_again() -> None:
    """**The code does not say nothing was asked**, and reading it as if it did
    ran a model's tool twice.

    `ConnectionClosedError` is raised for a send onto a transport that is
    already torn down *and* — with the same class — to wake every request that
    was in flight when the read stream ended (`mcp/shared/
    jsonrpc_dispatcher.py`'s `_fan_out_closed`), and the streamable HTTP
    transport raises it for an SSE stream that ended with no answer.  Both are reachable through a real
    call: an `mcp:` HTTP upstream whose response stream is cut mid-call, and a
    stdio child that dies mid-tool after its output file was written.

    Since the two cannot be told apart, the attempted call is answered as a
    failure and never re-run — the second execution is a second file write, a
    second render, a second message sent — and the dead link is dropped so the
    *next* ask rebuilds it.
    """
    make, made = clients(dies=True)
    link = connection(client_factory=make)

    text, ok = await link.call("echo", {})

    assert ok is False
    assert "Connection closed" in text, "the far end's failure, as a value"
    assert len(made) == 1, "not rebuilt: the request may have reached the far end"
    assert made[0].calls == 1, "and certainly not run a second time"
    await link.close()


@pytest.mark.asyncio
async def test_a_link_that_died_is_rebuilt_for_the_next_call() -> None:
    """The source does not stay broken: what the call dropped, the next ask builds.

    That is what "the source stops counting as usable when a call fails at the
    transport" costs — one call is answered with the failure, and the ask after
    it reconnects and re-lists rather than every call finding the same dead
    client.
    """
    make, made = clients(dies=True)
    link = connection(client_factory=make)

    assert (await link.call("echo", {}))[1] is False
    assert link.usable is False, "the source stopped counting as usable"

    assert (await link.call("echo", {}))[1] is False
    assert len(made) == 2, "the second call reconnected, on a link that died too"
    await link.close()


@pytest.mark.asyncio
async def test_a_timeout_is_neither_rebuilt_nor_retried() -> None:
    """**A call that timed out was still made**, so it is never tried again.

    The rebuild rule is about a link that was down *before* the call went out —
    that is what makes trying again safe.  A timeout is the other case: the
    request went out and the answer did not come back, so the far end may still
    be running it, and calling again is a second `file_save`, a second video
    render, a second message sent.

    **The sentence is no longer this module's to write**, and that is the change
    the assertion records: there is no clock here any more (`slife2.clients.gateway`'s
    docstring argues why), so a timeout that arrives at this layer is the far
    end's own — the caller's `_timeout` is what produces the "did not answer
    within" sentence, at the layer that owns it.
    """
    make, made = clients(times_out=True)
    link = connection(client_factory=make)

    text, ok = await link.call("echo", {})

    assert ok is False
    assert "TimeoutError" in text, "the far end's failure, as a value"
    assert len(made) == 1, "not rebuilt: the call may have run"
    assert made[0].calls == 1, "and certainly not called again"


@pytest.mark.asyncio
async def test_a_failure_that_is_not_the_link_is_not_retried() -> None:
    """**The narrow branch is the whole point of the rule.**

    A generic exception — something the far end threw, a wrapper this process
    does not recognise — may have been produced *after* the call ran, so trying
    again is a second execution of something that already happened.  It is
    answered instead, and the connection is left alone: the call that finds the
    dispatcher refusing a send is the one that earns the rebuild.
    """

    class Throws(DeadClient):
        """A client that connects and lists, and then fails in its call."""

        #: Counted on the class so the test can read it after the factory has
        #: built and dropped the instance.
        calls = 0

        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            Throws.calls += 1
            raise RuntimeError("the far end threw somewhere in the middle")

    link = connection(
        client_factory=lambda _transport, _handler: Throws(dies=False, refuses=False)
    )

    text, ok = await link.call("echo", {})

    assert ok is False
    assert "the far end threw" in text
    assert Throws.calls == 1, "not called again: it may already have run"
    await link.close()


@pytest.mark.asyncio
async def test_a_refusal_does_not_rebuild_the_link() -> None:
    """The peer answered.  Rebuilding would only be told the same thing again."""
    make, made = clients(refuses=True)
    link = connection(client_factory=make)

    _text, ok = await link.call("echo", {})

    assert ok is False
    assert len(made) == 1, "a peer-reported error is not a transport failure"
    assert made[0].calls == 1
    await link.close()


@pytest.mark.asyncio
async def test_a_peer_error_with_the_closed_code_does_not_drop_the_link() -> None:
    """The code is not the verdict: only `ConnectionClosedError` is a death."""

    class PeerClosed(DeadClient):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            self.calls += 1
            raise MCPError(code=CONNECTION_CLOSED, message="the peer said closed")

    link = connection(
        client_factory=lambda _transport, _handler: PeerClosed(
            dies=False, refuses=False
        )
    )

    text, ok = await link.call("echo", {})

    assert ok is False
    assert "the peer said closed" in text
    assert link.usable is True, "a peer's answer leaves the link standing"
    await link.close()


# --- the two translations -----------------------------------------------------


def test_a_name_a_provider_would_reject_is_made_legal() -> None:
    """A provider rejects the whole request over one illegal tool name, with a
    message about the tool list that names no server."""
    assert sanitise("read.file") == "read_file"
    assert sanitise("a-b_c") == "a-b_c"
    assert proxied_name("my.server", "read.file") == "my_server__read_file"
    assert proxied_name("arxiv", "search") == "arxiv__search"


def test_the_legal_alphabet_is_ascii() -> None:
    """**`isalnum` is not the rule a provider implements.**

    It is Unicode-aware, so `搜索` passed through untouched and 400'd every
    request in that conversation — the exact failure `sanitise` exists to
    prevent, and one the punctuation cases above never reached.
    """
    assert sanitise("搜索") == "__"
    assert sanitise("café") == "caf_", "a letter outside ASCII is still outside"
    assert sanitise("read_file-2") == "read_file-2", "and the legal set survives"


def test_a_stdio_child_is_stopped_with_its_session(tmp_path: Path) -> None:
    """A kept child is a leaked install, and this is where thirteen came from.

    FastMCP's `StdioTransport` defaults to `keep_alive=True`, which leaves the
    subprocess running when the session closes so the same transport can be
    re-entered.  Nothing here re-enters one: every connection builds its own
    transport, so a connect that timed out at `ready.connect_tools` (a cold
    `uvx`) left its install running and the retry began a second beside it.  The
    choice is read off the transport `transport_for` builds, because that is the
    one place it is made.
    """
    built = transport_for(settings(), cwd=str(tmp_path))
    assert isinstance(built, StdioTransport)
    assert built.keep_alive is False


def test_the_config_document_carries_whichever_transport_the_entry_uses() -> None:
    """The ecosystem's own `mcpServers` shape, built from either kind of entry."""
    stdio = mcp_config(
        ToolServerSettings(
            name="stdio-one", command="npx", args=("-y", "x"), env={"K": "v"}
        ),
        cwd="/data",
    )
    assert stdio["mcpServers"]["stdio-one"] == {
        "command": "npx",
        "args": ["-y", "x"],
        "transport": "stdio",
        "cwd": "/data",
        "env": {"K": "v"},
    }

    http = mcp_config(
        ToolServerSettings(name="http-one", url="https://x.test/mcp"),
        cwd="/data",
    )
    assert http["mcpServers"]["http-one"] == {
        "url": "https://x.test/mcp",
        "transport": "http",
    }


def test_an_entry_with_no_cwd_of_its_own_gets_the_one_it_was_given() -> None:
    """`cwd` matters because an entry is likely to name a path, and `.` has to
    mean something — never the daemon's own runtime folder."""
    built = mcp_config(ToolServerSettings(name="x", command="x"), cwd="/data")
    assert built["mcpServers"]["x"]["cwd"] == "/data"

    own = mcp_config(
        ToolServerSettings(name="x", command="x", cwd="/somewhere"), cwd="/data"
    )
    assert own["mcpServers"]["x"]["cwd"] == "/somewhere"


def test_a_reference_becomes_a_value_only_when_the_entry_is_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The config keeps `${VAR}`; the connection is where it is resolved.

    `defer_secret` is what the loader writes into these mappings, and resolving
    it here is the whole point: every server process loads the config, and only
    the one that dials this upstream should pay the lookup.
    """
    monkeypatch.setenv("SLIFE2_TEST_KEY", "resolved")

    stdio = mcp_config(
        ToolServerSettings(
            name="one", command="npx", env={"K": defer_secret("${SLIFE2_TEST_KEY}")}
        ),
        cwd="/data",
    )
    assert stdio["mcpServers"]["one"]["env"] == {"K": "resolved"}

    http = mcp_config(
        ToolServerSettings(
            name="two",
            url="https://x.test/mcp",
            headers={"Authorization": defer_secret("Bearer ${SLIFE2_TEST_KEY}")},
        ),
        cwd="/data",
    )
    assert http["mcpServers"]["two"]["headers"] == {"Authorization": "Bearer resolved"}


def test_the_gateway_holds_no_catalogue_and_no_database() -> None:
    """The module's claim, read off the module rather than off its text.

    What a tool list *means* is the caller's, so a `sqlite3` binding here — or a
    catalogue — would be the first sign that the connection and the catalogue
    had started to overlap half way.  An import binds a name in the module's own
    namespace, so that is what is read: the names an import of either would
    leave, not a spelling in the source.
    """
    held = vars(gateway)

    assert "sqlite3" not in held
    assert "slife2" not in held, "nor the package the db and its catalogue sit in"
    assert not [name for name in held if "Catalogue" in name]


def test_the_gateway_names_no_time_value_that_does_not_exist() -> None:
    """The docstring told a reader to look up a symbol defined nowhere.

    A name in prose is read as a thing to go and find, so `LIST_SETTLE_SECONDS`
    — which the prose claimed `list_tools` waited on — sent the reader on an
    errand and hid what actually bounds the wait (the asker's brief patience for
    the attempts it started, `_T.timeouts.ready.list_settle`).  The registry is
    the one seat for a time value; a name that lives only in a sentence is a
    second seat for a number nobody can find.

    **The text is the thing under test here**, which is the one place in this
    file where that is true: a symbol named in a *sentence* has no namespace to
    be read off, and the errand the reader was sent on is the whole failure.  A
    module-level constant would be caught by importing it.
    """

    source = Path(gateway.__file__).read_text(encoding="utf-8")
    assert "LIST_SETTLE_SECONDS" not in source
    assert "CALL_TIMEOUT_SECONDS" not in source


def test_the_connect_budget_is_not_a_deadline_on_a_call(monkeypatch) -> None:
    """**A connect budget is not a client's patience**, and it was read as one.

    `Client(timeout=…)` is not this module's to set: FastMCP turns it into the
    session's read timeout, which the SDK applies as a **total deadline on every
    request made over that connection** — so pinning it to the 60 s connect
    budget capped every call to somebody else's server at a minute, whatever the
    caller had asked for.  A twenty-minute render called with the model's
    `_timeout: 600` died at 60 s as an ordinary-looking `ok=False`, with the tool
    still running at the far end, and the module's own prose ("no clock lives
    here") was what it contradicted.

    Asserted at construction, where the two bounds are decided: the handshake
    keeps `init_timeout` from the registry, and the session is handed no
    `read_timeout_seconds` — the field FastMCP derives from `timeout=`.  The
    first form of this test shrank `connect_tools` and then connected, so the
    handshake read the same shrunken value; under `-n auto` a loaded machine
    could expire the connect before the call ever ran.
    """
    monkeypatch.setattr(_T.timeouts.ready, "connect_tools", 0.2)

    client = gateway.make_client(server(), lambda _message: None)

    assert client._init_timeout == 0.2
    assert client._session_kwargs["read_timeout_seconds"] is None


def test_the_client_speaks_the_handshake_era() -> None:
    """**The modern probe is a 60 s hang against an old server, not a fallback.**

    FastMCP 4.1's `mode="auto"` sends `server/discover` first and falls back to
    `initialize` only when the probe comes back as an MCP error.  A server built
    on an older SDK drops the request silently — it logs a pydantic validation
    warning and never answers — so the fallback cannot fire and the connect
    expires at `connect_tools`, reported as `Failed to initialize server
    session`.  That is what took every stdio `mcp:` entry down (2026-10-21)
    while the two HTTP entries, which answer the probe with a 400, connected.

    Asserted on the client's own mode rather than by connecting: a test server
    here is a FastMCP 4.1 one and answers both eras, so it cannot reproduce the
    old peer's silence.  What can be asserted is the decision this module makes
    before any transport starts: this hop never probes.
    """
    client = gateway.make_client(server(), lambda _message: None)
    assert client.mode == "legacy"


@pytest.mark.asyncio
async def test_a_shared_attempt_cancelled_by_management_does_not_cancel_the_waiter() -> (
    None
):
    """**A reconfigure must not cancel somebody's tool call.**  `ready` waits on
    one attempt every caller shares; `close` cancels it, and `asyncio.shield`
    raises that cancellation in each waiter.  The waiter did not ask to stop, so
    the answer is the unready link — while a waiter that *is* being cancelled
    still propagates, which the second half asserts.
    """
    link = connection()
    started = asyncio.Event()

    async def hang() -> None:
        started.set()
        await asyncio.sleep(60)

    link._attempt = asyncio.create_task(hang())
    await started.wait()
    reading = asyncio.create_task(link.ready())
    await asyncio.sleep(0)
    link._attempt.cancel()

    assert await asyncio.wait_for(reading, 2) is False

    link._attempt = asyncio.create_task(hang())
    await started.wait()
    reading = asyncio.create_task(link.ready())
    await asyncio.sleep(0)
    reading.cancel()
    with pytest.raises(asyncio.CancelledError):
        await reading
    assert link._attempt is not None
    link._attempt.cancel()
    try:
        await link._attempt
    except asyncio.CancelledError:
        pass
