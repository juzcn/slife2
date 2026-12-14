"""The agent's half of the toolhub hop: a listed tool becomes a runnable one.

Two contracts meet here — the payload the hub sends and the shape the loop
expects — so this file tests both ends of the same round trip: mostly against a
client that answers the way the hub does, and once against the real hub, which
is what keeps the two halves from drifting apart.
"""

from __future__ import annotations

import json
import types
from dataclasses import replace
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

import slife2.helpers.timeouts as _T
from slife2.clients.toolclient import (
    CALL_TOOL,
    FUNC_TOOL_UNLOAD,
    LIST_TOOLS,
    TOOL_EXISTS,
    TOOL_LOAD,
    ServerCounts,
    UpstreamTool,
    acquire_tool,
    load_tool,
    remote_catalogue,
    remote_tools,
    tool_lookup,
    trim_answer,
    unload_tools,
)
from slife2.libs.host.config import Config, ToolServerSettings, default_config
from slife2.libs.host.paths import DATA_ENV_VAR, catalogue_db
from slife2.libs.plugin.protocol import UnreadableAnswer
from slife2.libs.turn.messages import ToolCall
from slife2.libs.turn.tools import ToolAnswer, ToolRegistry
from slife2.plugins.context.server import build_server as build_context
from slife2.plugins.toolhub.server import build_server as build_hub
from tests.fakes import StubEmbedder, plugin_transports

pytestmark = pytest.mark.unit


def answer(payload: Any) -> Any:
    """What `Client.call_tool` hands back for a tool that returned a mapping."""
    return types.SimpleNamespace(data=payload, content=[], is_error=False)


class FakeHub:
    """A client that answers the way the hub does, and records what it was asked.

    The client half only ever calls `call_tool`, so this is the whole of the
    surface it needs — and it lets one case be expressed exactly: a hub that
    answers with something this build cannot read.
    """

    def __init__(
        self,
        *,
        tools: list[dict[str, Any]] | None = None,
        junk: Any = None,
        catalogue: dict[str, dict[str, Any]] | None = None,
        refuse_load: set[str] | None = None,
    ):
        self.tools = (
            tools
            if tools is not None
            else [
                UpstreamTool(
                    name="fake__echo",
                    server="fake",
                    tool="echo",
                    description="[fake] Echo it back.",
                    parameters={
                        "type": "object",
                        "properties": {"text": {"type": "string"}},
                    },
                ).to_wire()
            ]
        )
        self.junk = junk
        #: What `tool_exists` answers, by name.  Absent means "no row".
        self.catalogue = catalogue or {}
        self.refuse_load = refuse_load or set()
        self.loaded: list[str] = []
        self.calls: list[tuple[str, dict[str, Any]]] = []
        #: The patience each call was made with, in order.  `None` is the
        #: fake's own signature default; the tests that read this pass one.
        self.timeouts: list[float | None] = []

    async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
        self.calls.append((name, arguments or {}))
        self.timeouts.append(_.get("timeout"))
        if name == LIST_TOOLS:
            return answer(
                self.junk
                if self.junk is not None
                # The loaded list and the catalogue's size are different facts;
                # the fake keeps them equal only because this module is about
                # reading the answer, not about the difference.
                else {"tools": self.tools, "total": len(self.tools)}
            )
        if name == CALL_TOOL:
            return answer({"text": "answered", "ok": True})
        if name == TOOL_EXISTS:
            target = str((arguments or {}).get("name") or "")
            return answer(
                self.catalogue.get(
                    target, {"exists": False, "starting": False, "tool": None}
                )
            )
        if name == TOOL_LOAD:
            target = str((arguments or {}).get("name") or "")
            if target in self.refuse_load:
                return answer(
                    {"loaded": [], "refused": [{"name": target, "reason": "no"}]}
                )
            self.loaded.append(target)
            return answer({"loaded": [target], "refused": []})
        raise AssertionError(f"the agent asked for {name!r}")


# --- the list becomes tools ---------------------------------------------------


@pytest.mark.asyncio
async def test_a_listed_tool_becomes_a_tool_the_loop_can_run() -> None:
    hub = FakeHub()
    tools = await remote_tools(hub)

    assert [tool.spec.name for tool in tools] == ["fake__echo"]
    assert tools[0].spec.description == "[fake] Echo it back."
    assert "text" in tools[0].spec.parameters["properties"]
    assert hub.calls == [(LIST_TOOLS, {"wait": False})]


@pytest.mark.asyncio
async def test_the_catalogue_s_size_is_read_beside_the_list() -> None:
    """Two numbers, one answer, and they are not the same fact.

    The list is what the model holds; the total is every row the catalogue has,
    skills and CLI entries included.  The agent server shows the second in the
    status bar and the first goes to the model, so reading them from one payload
    is what keeps them from being two asks that could disagree.
    """
    hub = FakeHub()
    listed = await remote_catalogue(hub)

    assert [tool.spec.name for tool in listed.tools] == ["fake__echo"]
    assert listed.total == 1
    assert hub.calls == [(LIST_TOOLS, {"wait": True})]


@pytest.mark.asyncio
async def test_the_ask_that_builds_a_home_gets_the_building_budget(
    tmp_path, monkeypatch
) -> None:
    """A turn's ask is bounded by `work.hub` only once the catalogue exists.

    **The ask that finds no file is the one that builds it.**  A home nobody
    has asked about has no store in the hub, so this call pays the open — the
    machine's whole held set seeded into the file and embedded — and that is
    the cold work `work.catalogue` is sized for.  Bounded by `work.hub`
    instead, a loaded machine can time the *turn* out before the build
    finishes: `test_a_turn_summarize_call_annotates_the_turn_being_saved` did
    exactly that on the Windows runner, 20 seconds in, before its first turn
    had started.

    Once the file is there the same ask is a round trip, and an asker that
    states its own patience keeps it either way (`open_catalogue` does).
    """
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    hub = FakeHub()

    await remote_catalogue(hub)
    assert hub.timeouts == [_T.timeouts.work.catalogue]

    catalogue_db().write_bytes(b"")
    await remote_catalogue(hub)
    assert hub.timeouts[-1] == _T.timeouts.work.hub

    await remote_catalogue(hub, timeout=7.0)
    assert hub.timeouts[-1] == 7.0


@pytest.mark.asyncio
async def test_running_one_calls_back_through_the_same_connection() -> None:
    hub = FakeHub()
    registry = ToolRegistry(await remote_tools(hub))

    text, ok = await registry.execute(
        ToolCall(id="c1", name="fake__echo", arguments={"text": "hi"})
    )

    assert (text, ok) == ("answered", True)
    assert hub.calls[-1] == (
        CALL_TOOL,
        {"name": "fake__echo", "arguments": {"text": "hi"}},
    )


@pytest.mark.asyncio
async def test_a_failed_call_is_a_failure_not_a_success_with_bad_news() -> None:
    """The distinction the `ok` flag carries, all the way to the transcript.

    A tool that returned "Error: ..." as an ordinary result would render as a
    call that worked, with a discouraging message under it.
    """

    class Refusing(FakeHub):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            if name == CALL_TOOL:
                return answer({"text": "the peer said no", "ok": False})
            return await super().call_tool(name, arguments)

    registry = ToolRegistry(await remote_tools(Refusing()))
    text, ok = await registry.execute(ToolCall(id="c1", name="fake__echo"))

    # Rendered bare — no exception class in front of a message that is already
    # the whole story.  See `slife2.libs.turn.tools.ToolFailed`.
    assert (text, ok) == ("Error: the peer said no", False)


@pytest.mark.asyncio
async def test_a_refusal_with_no_text_still_says_which_tool() -> None:
    class Silent(FakeHub):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            if name == CALL_TOOL:
                return answer({"text": "", "ok": False})
            return await super().call_tool(name, arguments)

    registry = ToolRegistry(await remote_tools(Silent()))
    text, ok = await registry.execute(ToolCall(id="c1", name="fake__echo"))

    assert ok is False
    assert "fake__echo" in text


# --- a hub this build cannot read ---------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "junk",
    [
        {},
        {"tools": "not a list"},
        {"something": "else"},
        # **The shape inside the list, and not only the list.**  A hub from
        # another build may answer with a list of the right length and the wrong
        # contents, and letting one through fails two frames down in `from_wire`
        # — `AttributeError: 'str' object has no attribute 'get'` — which is a
        # traceback about a dict where the deliberate message about a *build*
        # belongs.
        {"tools": ["fake__echo"]},
        {"tools": [None]},
        # **And the count is part of the shape.**  A missing one read as zero
        # would put "no tools" on the bar of a catalogue that is full; a
        # non-integer is the same wrong build the cases above name.
        {"tools": []},
        {"tools": [], "total": "many"},
        {"tools": [], "total": None},
    ],
)
async def test_a_payload_this_build_cannot_read_is_loud(junk: Any) -> None:
    """Never an empty tool list.

    The likely cause is a hub daemon left over from a previous build, and
    quietly handing the model a short list turns a version mismatch into a model
    that has lost its abilities without anyone being told.
    """
    with pytest.raises(ConnectionError, match="slife2 down"):
        await remote_tools(FakeHub(junk=junk))


def test_a_listed_tool_tolerates_what_it_does_not_understand() -> None:
    """`parameters` is the one field with a shape; the rest is text.

    `name` is the exception, and it is not tested here because it is not
    `from_wire`'s to enforce: a nameless element is refused where the list is
    (`remote_tools`), the way a wrongly-typed element is.
    """
    tool = UpstreamTool.from_wire({"name": "a__b", "parameters": "nonsense"})
    assert tool.parameters == {}
    assert (tool.server, tool.tool) == ("", "")


@pytest.mark.asyncio
async def test_a_listed_tool_without_a_name_fails_the_list() -> None:
    """**A nameless tool is one the model can never call, so the list is refused.**

    `UpstreamTool.from_wire` fills every missing field with `""` or `{}`, which
    is a tolerance for text and a silent hole for the one field that is an
    identity: a hub daemon from another build answering `{"tools": [{}]}` used to
    arrive as a tool whose name was the empty string.  The element that broke the
    shape is the evidence of the wrong build, so it is the element that is quoted
    (SDD Appendix C).
    """
    with pytest.raises(ConnectionError, match="slife2 down"):
        await remote_tools(FakeHub(junk={"tools": [{}]}))
    with pytest.raises(ConnectionError, match="slife2 down"):
        await remote_tools(FakeHub(junk={"tools": [{"description": "no name here"}]}))


@pytest.mark.asyncio
@pytest.mark.parametrize("junk", [{}, {"text": "answered"}])
async def test_a_call_this_build_cannot_read_is_a_version_mismatch(junk: Any) -> None:
    """**The call path says what the list path says, and not "the tool said no".**

    An answer `tool_payload` cannot read is `UnreadableAnswer`, the same
    sentence `remote_tools` raises, naming the build and `slife2 down`.  The
    registry re-raises it rather than rendering "fake__echo failed without
    saying why" — a hub from another build is a harness failure, not a tool that
    refused, and it must fail the turn (SDD Appendix C).
    """

    class Unreadable(FakeHub):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            if name == CALL_TOOL:
                return answer(junk)
            return await super().call_tool(name, arguments)

    tool = (await remote_tools(Unreadable()))[0]
    with pytest.raises(UnreadableAnswer, match="slife2 down"):
        await tool.run({})

    with pytest.raises(UnreadableAnswer, match="slife2 down"):
        await ToolRegistry(await remote_tools(Unreadable())).execute(
            ToolCall(id="c1", name="fake__echo")
        )


# --- the two halves, against each other --------------------------------------


def hub_with_upstream() -> FastMCP:
    """A real hub over a real (in-memory) upstream server."""
    upstream = FastMCP("upstream")

    @upstream.tool
    def echo(text: str) -> str:
        """Echo it back."""
        return text

    base = default_config()
    config: Config = replace(
        base,
        # The fake tool is on `tool_load.autoload` because this is a test about
        # the hop, not about the load gate: it is in the list from the start.
        # `skill_list` is there so the second half can call a *plugin's* tool
        # through the same hundred metres.
        tool_load=replace(
            base.tool_load,
            autoload=(*base.tool_load.autoload, "fake__echo", "skill_list"),
        ),
        mcp={"fake": ToolServerSettings(name="fake", command="in-memory")},
    )
    return build_hub(
        config,
        transports=plugin_transports(config, {"fake": lambda settings: upstream}),
        embedder=StubEmbedder(),
    )


@pytest.mark.asyncio
async def test_the_two_halves_agree_over_a_real_hop() -> None:
    """One turn's round trip, both contracts: the hub's payload and the loop's tools.

    The names, the schemas and the dispatch are all crossing MCP here rather
    than being read off a dict this file wrote itself.  The start-up ask below
    is the setup a real start does before the window opens; the turn-path ask
    that follows is what the loop actually sees.
    """
    async with Client(hub_with_upstream()) as hub:
        # **The start-up ask first, because a turn's ask is not the one that
        # builds the catalogue.**  `slife2` makes this `wait=True` call before
        # the window opens (`open_catalogue`); the turn-path `remote_tools`
        # below reads what it built and only starts a refresh in the background.
        # Entering the hub runs the same pass in its lifespan, but that pass's
        # settle is bounded and can miss a plugin on a loaded machine — which
        # left the declared `fake__echo` out of the first answer and made this
        # test flaky under a full-suite run.  Asking as start-up does is the
        # ordering every real turn sees.
        await remote_catalogue(hub, wait=True)
        registry = ToolRegistry(await remote_tools(hub))
        # In the catalogue's order, which is the name's.  **Ours are bare** —
        # a plugin's tools read the same as the hub's own, because there is one
        # set of tools here — and `fake__echo`, an entry under `mcp:`, is the
        # one name that says whose it is.  What is here is what the config
        # starts loaded: the required names, plus the two this test put on the
        # list.  The plugin admin tools are on demand now, which is the whole
        # of what changed about a plugin's set.
        assert [spec.name for spec in registry.specs] == [
            "_func_tool_unload",
            "fake__echo",
            "func_tool_load",
            "skill_list",
            "skill_use",
            "tool_list",
            "tool_search",
        ]
        text, ok = await registry.execute(
            ToolCall(id="c1", name="fake__echo", arguments={"text": "through"})
        )
        assert (text, ok) == ("through", True)

        # One of ours, through the hub, through the plugin that serves it: two
        # hops and the same answer, which is what makes ours not a special case.
        text, ok = await registry.execute(
            ToolCall(id="c2", name="skill_list", arguments={})
        )
        assert ok is True and json.loads(text)["skills"] == []


@pytest.mark.asyncio
async def test_a_hub_that_is_the_wrong_build_says_so() -> None:
    """The same loudness, reached through a real connection rather than a fake."""
    hub = FastMCP("not the hub")

    @hub.tool
    def list_tools(wait: bool = True) -> str:
        """Answers, but not with what the agent expects."""
        return "hello"

    async with Client(hub) as client:
        with pytest.raises(ConnectionError, match="slife2 down"):
            await remote_tools(client)


@pytest.mark.asyncio
async def test_the_identity_reaches_the_db_through_the_hub(
    tmp_path, monkeypatch
) -> None:
    """Two hops, and the conversation survives both.

    This is the whole point of the arrangement: the model is handed
    `turn_list` with no `agent` argument to fill in, the loop binds the
    conversation it was built for to the call, the hub forwards it without
    reading it, and the db server answers with *that* conversation's turns.
    Every hop would be individually plausible with the identity dropped — the
    call would still succeed — and the result would be a model reading a
    history that is not its own, or none at all.
    """
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    store = build_context(default_config(), embedder=StubEmbedder())

    async with Client(store) as seed:
        for agent, said in (("jack", "jack asked"), ("jill", "jill asked")):
            await seed.call_tool(
                "remember",
                {
                    "agent": agent,
                    "messages": [
                        {"role": "user", "content": said},
                        {"role": "assistant", "content": "…"},
                    ],
                },
            )

    config = default_config()
    config = replace(
        config,
        # The two this test reads are on the list, so the registry has them.
        tool_load=replace(
            config.tool_load,
            autoload=(*config.tool_load.autoload, "turn_list", "turn_read"),
        ),
    )
    hub = build_hub(
        config,
        transports=plugin_transports(config, {"context": lambda settings: store}),
        embedder=StubEmbedder(),
    )

    async with Client(hub) as hub_client:
        offered = await remote_tools(hub_client, ("jack", ""))
        by_name = {tool.spec.name: tool for tool in offered}
        # What the db has that the model may not call never left the hub, and
        # what it may call arrived under the name the db's own code gives it.
        assert "turn_list" in by_name
        assert "turn_read" in by_name
        assert "remember" not in by_name

        payload = json.loads(await by_name["turn_list"].run({}))

    assert [entry["user_message"] for entry in payload["entries"]] == ["jack asked"]


@pytest.mark.asyncio
async def test_the_trim_is_one_tool_with_two_callers() -> None:
    """`_func_tool_unload` is on the hub's API *and* in the model's list.

    Both halves are deliberate.  The agent server calls it before it saves a
    turn — on the API, not through `call_tool`, so a trim never depends on the
    catalogue or the routing being in some particular state — and what it gets
    back is the point: the names of the tools the model has just lost.

    The model has it too, and that is what makes the trim *recordable*: the pair
    the harness writes into the conversation names this tool, and a name the
    request does not declare is a 400 from the Responses and Messages backends.
    So this is the one `_`-prefixed name in the list this hop returns, and the
    model can call it with the names it is done with.
    """
    async with Client(hub_with_upstream()) as hub:
        registry = ToolRegistry(await remote_tools(hub))
        assert "_func_tool_unload" in [spec.name for spec in registry.specs]

        trimmed = await unload_tools(hub)

        # The model's own call, through the registry, like any other tool.
        text, ok = await registry.execute(
            ToolCall(id="c1", name="_func_tool_unload", arguments={})
        )

    assert ok is True, "the budget is within its limit, so nothing was refused"
    assert json.loads(text)["unloaded"] == [], "said, not silent"

    assert trimmed["unloaded"] == [], "a hundred is room for everything here"
    assert json.loads(trimmed["text"])["unloaded"] == []


@pytest.mark.asyncio
async def test_a_trim_that_cannot_happen_is_the_callers_to_report() -> None:
    """**The helper does not decide the log level.**  Bookkeeping runs after the
    answer, so it cannot be what fails the turn — but the agent server's next
    request re-lists and a task has no next request, so one caller warns and the
    other errors.  Swallowing here made both paths a warning and defeated the
    task's error."""

    class Refuses:
        async def call_tool(self, *_: object, **__: object) -> object:
            raise ToolError("Unknown tool: '_func_tool_unload'")

    with pytest.raises(ToolError, match="Unknown tool"):
        await unload_tools(Refuses())


@pytest.mark.asyncio
async def test_an_unreadable_trim_answer_is_not_a_trim_that_took_nothing() -> None:
    """**A hub that answered, and unreadably, is not a hub that unloaded none.**

    `return payload or empty` turned the one answer this pair of functions is
    built to refuse — a body `tool_payload` cannot read, which used to arrive
    as `{}` — into the well-formed "nothing was unloaded, no sentence" the
    `except` above is for.  `trim_answer` then saw an honest no-op, wrote no
    pair, and the caller logged nothing: the model went on believing it held
    the tools that had gone, which is the confusion `trim_answer` was written
    to remove and the sibling paths pin with a test.  A call that could not be
    *made* is still the empty answer; an answer that arrived and cannot be
    *read* is damage, and damage is the caller's to refuse.  The shared reader
    now refuses the body, and `trim_answer` refuses the key-level holes.
    """

    class Unreadable(FakeHub):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            if name == FUNC_TOOL_UNLOAD:
                # A hub from another build answering in prose: no payload this
                # build can read out of it.
                return answer("the tool list is within its budget")
            return await super().call_tool(name, arguments)

    with pytest.raises(UnreadableAnswer, match="answer with a mapping"):
        await unload_tools(Unreadable())

    # The key-level half still refuses a mapping that arrived with holes.
    with pytest.raises(ConnectionError, match="names it unloaded"):
        trim_answer({})


def test_the_hub_reaches_the_store_and_nothing_below_it() -> None:
    """各司其职, as a property of the import graph rather than a promise.

    This guard used to be its own opposite — "the hub holds no database", when
    the catalogue was served by a plugin and the hub asked for it over MCP.  The
    catalogue is a *file this process opens* now, so the hub holds one, and what
    is worth guarding is where the line moved to rather than that it moved:
    `slife2.libs.store.catalogue` is a store, and the hub imports the store and not the
    machinery under it.  A `sqlite3` import here would be the hub writing SQL of
    its own, which is the overlap this test exists to catch — the same failure
    it always caught, one level down.

    **Read off the module, not off its text**, which is what the guard used to
    do: "no sqlite3" read off a source file is as true of a comment as of an
    import, and "the store, not the module" was a claim about a spelling rather
    than about what the hub reaches.  An import is a name bound in the module's
    own namespace and a class shared with the rest of the build, so those are
    what is asserted — and a `ToolStore` that stopped being the catalogue's own
    would be a second catalogue, which is the drift this is really about.
    """
    import slife2.libs.store.catalogue as catalogue
    import slife2.plugins.toolhub.server as hub

    assert "sqlite3" not in vars(hub), "no SQL of the hub's own"
    assert "slife2" not in vars(hub), "the store, and not the package around it"
    assert hub.ToolStore is catalogue.ToolStore, "the one store, and this process's"


# --- the catalogue lookup and the harness's load ------------------------------


def a_row() -> dict[str, Any]:
    """A catalogue answer for one present tool, in the hub's wire shape."""
    return {
        "exists": True,
        "starting": False,
        "tool": UpstreamTool(
            name="fake__late",
            server="fake",
            tool="late",
            description="[fake] Late.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        ).to_wire(),
    }


@pytest.mark.asyncio
async def test_tool_lookup_reads_the_definition_beside_the_answer() -> None:
    hub = FakeHub(catalogue={"fake__late": a_row()})

    found = await tool_lookup(hub, "fake__late")

    assert found.answer == "present"
    assert found.tool is not None
    assert found.tool.name == "fake__late"
    assert found.tool.parameters["required"] == ["text"]


@pytest.mark.asyncio
async def test_a_row_with_no_definition_key_is_unreadable() -> None:
    """The hub always writes `tool`, `null` included; a hole is another build."""
    hub = FakeHub(catalogue={"fake__late": {"exists": True, "starting": False}})

    with pytest.raises(ConnectionError, match="another build"):
        await tool_lookup(hub, "fake__late")


@pytest.mark.asyncio
async def test_a_malformed_definition_is_damage_not_a_missing_tool() -> None:
    hub = FakeHub(
        catalogue={"fake__late": {"exists": True, "starting": False, "tool": "junk"}}
    )

    with pytest.raises(UnreadableAnswer):
        await tool_lookup(hub, "fake__late")


@pytest.mark.asyncio
async def test_a_definition_for_another_tool_is_damage() -> None:
    row = a_row()
    row["tool"]["name"] = "fake__other"
    hub = FakeHub(catalogue={"fake__late": row})

    with pytest.raises(UnreadableAnswer):
        await tool_lookup(hub, "fake__late")


@pytest.mark.asyncio
async def test_a_definition_whose_parameters_are_not_a_mapping_is_damage() -> None:
    """`{}` means "nothing to declare"; a string is not that, and reading it as
    one would let a call run unchecked."""
    row = a_row()
    row["tool"]["parameters"] = "junk"
    hub = FakeHub(catalogue={"fake__late": row})

    with pytest.raises(UnreadableAnswer):
        await tool_lookup(hub, "fake__late")


@pytest.mark.asyncio
async def test_acquire_loads_and_returns_the_catalogued_tool() -> None:
    hub = FakeHub(catalogue={"fake__late": a_row()})

    tool = await acquire_tool(hub, "fake__late")

    assert tool is not None
    assert tool.spec.name == "fake__late"
    assert hub.loaded == ["fake__late"]
    assert [name for name, _ in hub.calls] == [TOOL_EXISTS, TOOL_LOAD]
    text, ok = await ToolRegistry([tool]).execute(
        ToolCall(id="c1", name="fake__late", arguments={"text": "hi"})
    )
    assert (text, ok) == ("answered", True)


@pytest.mark.asyncio
async def test_acquire_does_not_dispatch_when_the_hub_refuses_the_load() -> None:
    hub = FakeHub(catalogue={"fake__late": a_row()}, refuse_load={"fake__late"})

    tool = await acquire_tool(hub, "fake__late")

    assert tool is None
    assert hub.loaded == []


@pytest.mark.asyncio
async def test_an_empty_schema_is_nothing_to_declare() -> None:
    entry = UpstreamTool(
        name="fake__late", server="fake", tool="late", description="", parameters={}
    ).to_wire()
    hub = FakeHub(
        catalogue={"fake__late": {"exists": True, "starting": False, "tool": entry}}
    )

    tool = await acquire_tool(hub, "fake__late")

    assert tool is not None
    assert hub.loaded == ["fake__late"]


@pytest.mark.asyncio
async def test_load_tool_reads_the_hub_s_verdict() -> None:
    hub = FakeHub()

    assert await load_tool(hub, "fake__late") is True
    assert hub.calls == [(TOOL_LOAD, {"name": "fake__late"})]


# --- the servers' states, for the status bar ---------------------------------


def test_server_counts_read_the_hub_s_states() -> None:
    """The bar's fraction, reduced from the hub's own rows.

    `off` is out of the denominator: somebody switched the entry off, and a
    server that is not supposed to be up must not read as a fault.  An unknown
    state is `connecting` — not up, and not a failure this build invented —
    which is what lets a newer hub add a word without turning the bar red.
    **Only `mcp` and `rest` rows count**: the plugins and the jobs folder are
    machinery, and counting them made the fraction read like twice the number
    of servers in the config.
    """
    counts = ServerCounts.from_rows(
        [
            {"name": "serper", "kind": "mcp", "state": "ready"},
            {"name": "desktop-commander", "kind": "mcp", "state": "failed"},
            {"name": "excel", "kind": "mcp", "state": "off"},
            {"name": "github", "kind": "rest", "state": "ready"},
            {
                "name": "future",
                "kind": "mcp",
                "state": "a-word-this-build-does-not-know",
            },
            {"name": "context", "kind": "plugin", "state": "ready"},
            {"name": "job", "kind": "job", "state": "ready"},
        ]
    )

    assert counts.ready == 2
    assert counts.failed == 1
    assert counts.connecting == 1
    assert counts.off == 1
    assert counts.total == 5, "the plugin and job rows are not servers"
    assert counts.wanted == 4
    assert counts.failed_names == ("desktop-commander",)


def test_a_server_row_this_build_cannot_read_is_refused() -> None:
    """A hole is not a zero.  The bar must not fill one with its own number."""
    with pytest.raises(UnreadableAnswer):
        ServerCounts.from_rows([{"name": "serper", "kind": "mcp"}])
    with pytest.raises(UnreadableAnswer):
        ServerCounts.from_rows([{"name": "serper", "state": "ready"}])
    with pytest.raises(UnreadableAnswer):
        ServerCounts.from_rows(["serper"])


@pytest.mark.asyncio
async def test_a_tool_result_carries_its_surface_to_the_registry() -> None:
    """The hub's `surface` and `blocking` are the out-of-band half of a call.

    `execute` keeps its two-value contract; `execute_answer` is where the loop
    reads the surface it will hand to the window.
    """

    class Surfaced(FakeHub):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            if name == CALL_TOOL:
                self.calls.append((name, arguments or {}))
                return answer(
                    {
                        "text": "shown",
                        "ok": True,
                        "surface": {"kind": "test", "payload": {"x": 1}},
                        "blocking": True,
                    }
                )
            return await super().call_tool(name, arguments)

    registry = ToolRegistry(await remote_tools(Surfaced()))
    whole = await registry.execute_answer(ToolCall(id="c1", name="fake__echo"))
    text, ok = await registry.execute(ToolCall(id="c2", name="fake__echo"))

    assert isinstance(whole, ToolAnswer)
    assert whole.surface == {"kind": "test", "payload": {"x": 1}}
    assert whole.blocking is True
    assert (text, ok) == ("shown", True)


@pytest.mark.asyncio
async def test_a_tool_result_carries_its_media_to_the_registry() -> None:
    """The hub's `media` rides beside the text into `ToolAnswer.media`."""
    item = {"kind": "image", "mime": "image/png", "data": "aGk="}

    class MediaHub(FakeHub):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            if name == CALL_TOOL:
                self.calls.append((name, arguments or {}))
                return answer({"text": "taken", "ok": True, "media": [item]})
            return await super().call_tool(name, arguments)

    registry = ToolRegistry(await remote_tools(MediaHub()))
    whole = await registry.execute_answer(ToolCall(id="c1", name="fake__echo"))

    assert isinstance(whole, ToolAnswer)
    assert whole.text == "taken"
    assert whole.media == (item,)
    assert (await registry.execute(ToolCall(id="c2", name="fake__echo"))) == (
        "taken",
        True,
    )

    class BrokenMedia(FakeHub):
        async def call_tool(self, name: str, arguments: Any = None, **_: Any) -> Any:
            if name == CALL_TOOL:
                return answer({"text": "taken", "ok": True, "media": "not-a-list"})
            return await super().call_tool(name, arguments)

    broken = ToolRegistry(await remote_tools(BrokenMedia()))
    with pytest.raises(UnreadableAnswer):
        await broken.execute_answer(ToolCall(id="c3", name="fake__echo"))
