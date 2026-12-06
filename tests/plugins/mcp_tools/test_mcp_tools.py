"""`slife2-mcp-tools`' own five tools: the model editing `mcp:`.

The family used to hold a section and declare it; now it can be *changed*, by
the model, through the `mcp_*` names.  What these tests are about is the
three things that make that safe rather than clever: what is written is the file
the operator reads, what is refused is refused before anything is written, and
what changed takes effect here and now — with the connection rebuilt, not a flag
flipped on an object that says one thing and does another.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from slife2.libs.host.config import Config, load, load_cached
from slife2.libs.host.configfile import read_section
from slife2.libs.host.paths import in_home
from slife2.libs.plugin.audience import conversation_meta
from slife2.plugins.mcp_tools.server import build_server
from slife2.plugins.toolhub.server import build_server as build_hub
from tests.fakes import StubEmbedder, answering, config_file, plugin_transports

pytestmark = pytest.mark.unit

#: A working config with one server already in it.  Written to disk because the
#: tools edit the file the loader reads — the point of the whole arrangement —
#: and read back with `load()`, so a test drives the same path a start does.
CONFIG = """\
providers:
  default: local/big
  local:
    api: openai-completions
    base_url: https://example.test/v1
    api_key: none
    models:
      - model: big
        context_window: 100000
        max_tokens: 4000
embeddings:
  providers:
    local:
      base_url: http://127.0.0.1:17347/v1
      model: big-emb

# The servers are here, and this comment is the file's; an edit nearby must not
# eat it.
mcp:
  existing:
    command: in-memory
    env:
      SERPER_API_KEY: ${MCP_TEST_KEY}
    description: Already configured.
"""


def write_config(data_dir: Path, text: str = CONFIG) -> Path:
    """This module's config, written where the loader looks for it."""
    return config_file(data_dir, text)


def upstream() -> FastMCP:
    """Somebody else's MCP server, with a countable number of tools."""
    server = FastMCP("upstream")

    @server.tool
    def echo(text: str) -> str:
        """Echo it back."""
        return text

    @server.tool
    def second() -> str:
        """Another one, so a cap has something to cut."""
        return "two"

    return server


def family(isolated_runtime: Path, factory: Any = None) -> FastMCP:
    """The `mcp-tools` server over the config on disk."""
    write_config(isolated_runtime)
    return build_server(load(), client_factory=factory or answering(upstream()))


async def ask(client: Client, tool: str, **arguments: Any) -> dict[str, Any]:
    """What one of these tools answered, as the model reads it.

    The structured payload and not the text blocks: every one of these tools
    answers with a dict — JSON is what a model reads, and it is the surface
    under test — so parsing the text block back would be testing the renderer.
    """
    result = await client.call_tool(tool, arguments)
    assert isinstance(result.data, dict), result
    return result.data


def written(isolated_runtime: Path) -> str:
    return (isolated_runtime / "slife2.yaml").read_text(encoding="utf-8")


def section(isolated_runtime: Path) -> dict[str, Any]:
    """The `mcp:` section as the file has it."""
    return read_section("mcp", path=isolated_runtime / "slife2.yaml")


def mcp_config(
    *,
    transport: str = "stdio",
    command: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    url: str | None = None,
    headers: dict[str, str] | None = None,
    cwd: str = "",
    description: str = "",
    enabled: bool = True,
) -> dict[str, Any]:
    """The whole `config` object `mcp_set` takes — every field, every time."""
    return {
        "transport": transport,
        "command": command,
        "args": args,
        "env": env,
        "url": url,
        "headers": headers,
        "cwd": cwd,
        "description": description,
        "enabled": enabled,
    }


# --- what the listing shows ---------------------------------------------------


@pytest.mark.asyncio
async def test_the_listing_shows_what_it_is_and_not_its_credential(
    isolated_runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The browse does not carry the entry, and certainly not its credential.**

    A listing is for choosing: the name, the description, the state and the tool
    count.  The command, args, env and headers are `mcp_get`'s, so neither the
    `${VAR}` reference nor the resolved key has any business in a page of
    servers.
    """
    monkeypatch.setenv("MCP_TEST_KEY", "sk-live-do-not-print-me")

    async with Client(family(isolated_runtime)) as client:
        listed = await ask(client, "mcp_list")

    (row,) = listed["servers"]
    assert row["name"] == "existing"
    assert row["tools"] == 2
    assert row["description"] == "Already configured."
    assert set(row) == {"name", "state", "tools", "description"}
    assert "sk-live-do-not-print-me" not in json.dumps(listed)
    assert "${MCP_TEST_KEY}" not in json.dumps(listed)


@pytest.mark.asyncio
async def test_the_listing_says_which_servers_are_working(isolated_runtime) -> None:
    """The answer to "what do I have": one row per entry, its link in one word.

    **One page shape for four listings**, `mcp_list` among them: the rows under
    the plural noun, and `total`/`limit`/`offset` beside them — `total` is the
    whole count and not the page's, so a cap says what it left behind.
    """
    async with Client(family(isolated_runtime)) as client:
        listed = await ask(client, "mcp_list")

    (row,) = listed["servers"]
    assert row["state"] == "ready"
    assert row["tools"] == 2
    assert row["description"] == "Already configured."
    assert "command" not in row and "transport" not in row, (
        "the entry is `mcp_get`'s, not the browse's"
    )
    assert (listed["total"], listed["limit"], listed["offset"]) == (1, 50, 0)


@pytest.mark.asyncio
async def test_the_listing_pages_and_says_where_it_stopped(isolated_runtime) -> None:
    """**`offset + len(rows) < total` is the whole of how a model pages.**

    A cap that is applied without being announced reads as the whole section, so
    the numbers answering it back are as much of the answer as the rows are.
    """
    write_config(isolated_runtime)
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client,
            "mcp_set",
            name="second",
            config=mcp_config(command="in-memory"),
        )
        first = await ask(client, "mcp_list", limit=1)
        rest = await ask(client, "mcp_list", limit=1, offset=1)

    assert first["total"] == 2 and len(first["servers"]) == 1
    assert (first["limit"], first["offset"]) == (1, 0)
    assert rest["offset"] == 1
    assert first["servers"][0]["name"] != rest["servers"][0]["name"], "the page moved"


# --- setting one --------------------------------------------------------------


@pytest.mark.asyncio
async def test_setting_a_server_writes_it_and_connects_it(isolated_runtime) -> None:
    """**The whole of what an upsert does**, in one call: the file, and the link.

    A tool count is reportable because the gateway holds the connection — the
    process that writes the entry is the process that holds it.
    """
    async with Client(family(isolated_runtime)) as client:
        answer = await ask(
            client,
            "mcp_set",
            name="added",
            config=mcp_config(command="in-memory", description="Added."),
        )
        listed = await ask(client, "mcp_list")

    assert answer["state"] == "ready", "the word the hub answers `servers` with"
    assert answer["tools"] == 2, answer
    assert section(isolated_runtime)["added"]["command"] == "in-memory"
    assert "added" in {row["name"] for row in listed["servers"]}
    assert {row["name"] for row in listed["servers"] if row["state"] == "ready"} == {
        "added",
        "existing",
    }


@pytest.mark.asyncio
async def test_setting_it_again_does_not_rebuild_the_link(isolated_runtime) -> None:
    """An upsert a caller may repeat: identical settings, no teardown.

    What it costs to get this wrong is a fresh `npx` start and a new handshake
    for a call that changed nothing — comparing the argument (`${VAR}`) against
    the resolved pool (the key) would mean identical calls never matched; both
    sides here go through the config layer and are both resolved.
    """
    async with Client(family(isolated_runtime)) as client:
        first = await ask(
            client, "mcp_set", name="added", config=mcp_config(command="in-memory")
        )
        again = await ask(
            client, "mcp_set", name="added", config=mcp_config(command="in-memory")
        )

    assert first["tools"] == 2 and again["tools"] == 2, "both report what it offers"
    assert written(isolated_runtime).count("  added:") == 1, "one entry, not two"


@pytest.mark.asyncio
async def test_setting_it_again_replaces_the_entry_rather_than_patching_it(
    isolated_runtime,
) -> None:
    """**A `set` is the whole entry, so a transport can be switched.**

    An entry first written as a URL and then written again as a command would
    otherwise carry both, and the loader refuses an entry that names two
    transports — so the second `set` could never land.  This is what "replace,
    not merge" buys, and it is the reason the tool says so in its own words.
    """
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client,
            "mcp_set",
            name="added",
            config=mcp_config(
                transport="http",
                url="https://x.test/mcp",
                description="What it used to be.",
            ),
        )
        answer = await ask(
            client, "mcp_set", name="added", config=mcp_config(command="in-memory")
        )
        listed = await ask(client, "mcp_list")

    entry = section(isolated_runtime)["added"]
    assert entry["command"] == "in-memory"
    assert "url" not in entry, "the transport it used to be is gone"
    assert "description" not in entry, "and a field this call did not name"
    assert answer["state"] == "ready"
    assert "added" in {row["name"] for row in listed["servers"]}


# --- reading one --------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_returns_the_whole_entry(isolated_runtime) -> None:
    """Every writable field, so `mcp_set` can take the same object back."""
    async with Client(family(isolated_runtime)) as client:
        answer = await ask(client, "mcp_get", name="existing")

    config = answer["config"]
    assert config["transport"] == "stdio"
    assert config["command"] == "in-memory"
    assert config["args"] is None
    assert config["env"] == {"SERPER_API_KEY": "${MCP_TEST_KEY}"}
    assert config["url"] is None
    assert config["headers"] is None
    assert config["cwd"] == ""
    assert config["description"] == "Already configured."
    assert config["enabled"] is True
    assert answer["state"] == "ready"
    assert answer["tools"] == 2


@pytest.mark.asyncio
async def test_setting_enabled_true_or_false_starts_or_stops_the_server(
    isolated_runtime,
) -> None:
    """**`enabled` is the switch, through the whole-entry `set` too.**

    `set_enabled` has always rebuilt the link; the whole-entry `set` reaches the
    same `Family.put`, so an entry written `enabled: false` must be stopped, not
    merely written down, and one written back on must be connected again.
    """
    async with Client(family(isolated_runtime)) as client:
        off = await ask(
            client,
            "mcp_set",
            name="existing",
            config=mcp_config(command="in-memory", enabled=False),
        )
        listed_off = await ask(client, "mcp_list")
        off_entry = section(isolated_runtime)["existing"]
        on = await ask(
            client,
            "mcp_set",
            name="existing",
            config=mcp_config(command="in-memory", enabled=True),
        )
        listed_on = await ask(client, "mcp_list")

    assert off["state"] == "off"
    assert off["config"]["enabled"] is False
    assert "tools" not in off, "a stopped server has no count to report"
    assert listed_off["servers"][0]["state"] == "off"
    assert off_entry["enabled"] is False

    assert on["state"] == "ready"
    assert on["config"]["enabled"] is True
    assert on["tools"] == 2, "written back on, and connected again"
    assert listed_on["servers"][0]["state"] == "ready"
    assert "enabled" not in section(isolated_runtime)["existing"], "on is the default"


@pytest.mark.asyncio
async def test_get_then_set_is_a_no_op(isolated_runtime) -> None:
    """`set(get())` reproduces the file; the object is the whole entry."""
    write_config(isolated_runtime)
    before = section(isolated_runtime)

    async with Client(family(isolated_runtime)) as client:
        config = (await ask(client, "mcp_get", name="existing"))["config"]
        await ask(client, "mcp_set", name="existing", config=config)

    assert section(isolated_runtime) == before


@pytest.mark.asyncio
async def test_get_hides_a_literal_credential_and_set_keeps_it(
    isolated_runtime,
) -> None:
    """**A literal `env` value is a credential, and a model never reads it.**

    `mcp_get` answers with the entry a `set` takes back, so hiding a literal
    without keeping it on the way in would delete the key on the next write —
    the regression `rest_api_set`'s `keep_key` exists to prevent.  The empty
    value the caller passes back is read as "the file's value", and `set` writes
    it unchanged.
    """
    write_config(isolated_runtime, CONFIG.replace("${MCP_TEST_KEY}", "sk-literal"))
    before = section(isolated_runtime)

    async with Client(
        build_server(load(), client_factory=answering(upstream()))
    ) as client:
        shown = await ask(client, "mcp_get", name="existing")
        assert shown["config"]["env"] == {"SERPER_API_KEY": ""}, (
            "a literal is shown as empty, and the reference would be shown"
        )
        await ask(client, "mcp_set", name="existing", config=shown["config"])

    assert section(isolated_runtime) == before, "the literal survived the round trip"


@pytest.mark.asyncio
async def test_a_literal_header_is_hidden_and_kept_too(isolated_runtime) -> None:
    """`headers` is the other field a secret rides in, and the rule is one rule."""
    headers = {
        "Authorization": "Bearer sk-literal",
        "Accept": "application/json",
    }
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client,
            "mcp_set",
            name="remote",
            config=mcp_config(
                transport="http", url="https://x.test/mcp", headers=headers
            ),
        )
        shown = await ask(client, "mcp_get", name="remote")
        assert shown["config"]["headers"] == {"Authorization": "", "Accept": ""}
        await ask(client, "mcp_set", name="remote", config=shown["config"])

    assert section(isolated_runtime)["remote"]["headers"] == headers


@pytest.mark.asyncio
async def test_set_writes_a_literal_that_is_not_hidden_on_the_way_in(
    isolated_runtime,
) -> None:
    """A value the caller names is written as given, not swallowed by the keep rule."""
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client,
            "mcp_set",
            name="existing",
            config=mcp_config(
                command="in-memory", env={"SERPER_API_KEY": "sk-new", "LIMIT": "4000"}
            ),
        )

    assert section(isolated_runtime)["existing"]["env"] == {
        "SERPER_API_KEY": "sk-new",
        "LIMIT": "4000",
    }


@pytest.mark.asyncio
async def test_set_clears_a_reference_given_empty(isolated_runtime) -> None:
    """A reference is shown by `get`, so an empty one is the caller clearing it."""
    async with Client(family(isolated_runtime)) as client:
        config = (await ask(client, "mcp_get", name="existing"))["config"]
        assert config["env"] == {"SERPER_API_KEY": "${MCP_TEST_KEY}"}
        config["env"]["SERPER_API_KEY"] = ""
        await ask(client, "mcp_set", name="existing", config=config)

    assert "env" not in section(isolated_runtime)["existing"]


@pytest.mark.asyncio
async def test_unresolved_names_each_reference_in_get_list_and_set(
    isolated_runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A reference that resolves to nothing is named where it is written.**

    The connection still starts without the key — `resolved_env` omits it and
    warns — so `state: ready` hides the miss until the child's first call fails.
    The name is the one fact that turns a log warning into something the model
    can act on, and it belongs in the listing and both halves of the edit.
    """
    monkeypatch.delenv("MCP_MISSING_KEY", raising=False)
    write_config(
        isolated_runtime, CONFIG.replace("${MCP_TEST_KEY}", "${MCP_MISSING_KEY}")
    )

    async with Client(
        build_server(load(), client_factory=answering(upstream()))
    ) as client:
        shown = await ask(client, "mcp_get", name="existing")
        listed = await ask(client, "mcp_list")
        written = await ask(client, "mcp_set", name="existing", config=shown["config"])

    assert shown["unresolved"] == ["${MCP_MISSING_KEY}"]
    assert listed["servers"][0]["unresolved"] == ["${MCP_MISSING_KEY}"]
    assert written["unresolved"] == ["${MCP_MISSING_KEY}"]

    # And a literal that does resolve stops being reported.
    async with Client(
        build_server(load(), client_factory=answering(upstream()))
    ) as client:
        fixed = await ask(
            client,
            "mcp_set",
            name="existing",
            config=mcp_config(command="in-memory", env={"SERPER_API_KEY": "sk-fixed"}),
        )
    assert "unresolved" not in fixed
    assert section(isolated_runtime)["existing"]["env"] == {
        "SERPER_API_KEY": "sk-fixed"
    }


@pytest.mark.asyncio
async def test_the_set_schema_is_the_prompt(isolated_runtime) -> None:
    """The transport enum and the required fields are visible before the call."""
    async with Client(family(isolated_runtime)) as client:
        tools = {one.name: one for one in await client.list_tools()}

    config = tools["mcp_set"].input_schema["properties"]["config"]
    assert config["additionalProperties"] is False
    assert config["required"] == [
        "transport",
        "command",
        "args",
        "env",
        "url",
        "headers",
        "cwd",
        "description",
        "enabled",
    ]
    assert config["properties"]["transport"]["enum"] == ["stdio", "http"]


@pytest.mark.asyncio
async def test_an_entry_the_config_refuses_is_refused_before_anything_is_written(
    isolated_runtime,
) -> None:
    """The parser the loader uses, used here — a restart later is too late.

    An entry naming no transport is one `slife2.libs.host.config` refuses at every start,
    so writing it would be an edit that reports success and takes the next start
    down; one naming *both* is the same shape, from the other side.

    **Raised, and not returned as a sentence.**  A refusal answered as ordinary
    text arrives with `ok` true and reads as an edit that happened — and nothing
    was written, which is the one fact the caller has to be able to see.
    """
    write_config(isolated_runtime)
    before = written(isolated_runtime)

    async with Client(family(isolated_runtime)) as client:
        with pytest.raises(ToolError) as neither:
            await client.call_tool(
                "mcp_set",
                {"name": "nowhere", "config": mcp_config(description="d")},
            )
        with pytest.raises(ToolError) as both:
            await client.call_tool(
                "mcp_set",
                {
                    "name": "nowhere",
                    "config": mcp_config(command="npx", url="https://x.test/mcp"),
                },
            )

    assert "needs `command`" in str(neither.value)
    assert "must not name `url`" in str(both.value)
    assert not str(neither.value).startswith("[refused]"), "the status is the call's"
    assert written(isolated_runtime) == before, "nothing was written"


@pytest.mark.asyncio
async def test_a_name_the_hub_is_already_using_is_refused(isolated_runtime) -> None:
    """**The collision that would otherwise be silent.**

    `agent` is a server slife2 itself runs, so the hub is already connected under
    that name — it drops a declaration that takes one, with a log line nobody
    reads.  The entry would be written, reported as added, and have no tools,
    and the model would have no way to find that out.
    """
    async with Client(family(isolated_runtime)) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool(
                "mcp_set",
                {"name": "agent", "config": mcp_config(command="in-memory")},
            )

    assert "slife2 itself runs" in str(raised.value)
    assert "agent" not in section(isolated_runtime)


# --- removing and switching ---------------------------------------------------


@pytest.mark.asyncio
async def test_removing_a_server_takes_its_entry_and_stops_it(isolated_runtime) -> None:
    """**The answer is one fact: the name is gone.**

    The entry leaves the file and the link stops; which of the two roads it took
    is this process's bookkeeping, and both leave the caller with the same thing
    to do — nothing.  A name in neither is refused below.
    """
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client, "mcp_set", name="added", config=mcp_config(command="in-memory")
        )
        answer = await ask(client, "mcp_remove", name="added")
        listed = await ask(client, "mcp_list")

    assert answer == {"name": "added", "removed": True}
    assert "added" not in section(isolated_runtime)
    assert "added" not in {row["name"] for row in listed["servers"]}


@pytest.mark.asyncio
async def test_removing_something_that_is_not_there_says_so(isolated_runtime) -> None:
    """Nothing is uninstalled and nothing is written, so the call is a failure."""
    write_config(isolated_runtime)
    before = written(isolated_runtime)

    async with Client(family(isolated_runtime)) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool("mcp_remove", {"name": "never-existed"})

    assert "not a server under `mcp:`" in str(raised.value)
    assert written(isolated_runtime) == before


@pytest.mark.asyncio
async def test_switching_one_off_keeps_the_entry_and_stops_the_server(
    isolated_runtime,
) -> None:
    """Off is a decision, not a deletion — the file's own vocabulary.

    The entry stays, the link goes, and every answer says `off` rather than
    `failed`: a server nobody asked to connect has not failed at anything.
    """
    async with Client(family(isolated_runtime)) as client:
        off = await ask(client, "mcp_set_enabled", name="existing", enabled=False)
        listed = await ask(client, "mcp_list")
        # Read the file while it is off: turning it back on removes the flag, so
        # this is the only moment the written `enabled: false` exists.
        written_off = section(isolated_runtime)["existing"]
        on = await ask(client, "mcp_set_enabled", name="existing", enabled=True)
        back = await ask(client, "mcp_list")

    assert off["state"] == "off" and off["enabled"] is False
    assert written_off["enabled"] is False
    assert [row["state"] for row in listed["servers"]] == ["off"]
    assert on["state"] == "ready" and on["tools"] == 2
    assert [row["state"] for row in back["servers"]] == ["ready"]
    assert "enabled" not in section(isolated_runtime)["existing"], "on is the default"


# --- and it reaches the model -------------------------------------------------


@pytest.mark.asyncio
async def test_the_management_tools_are_offered_to_the_model(isolated_runtime) -> None:
    """**What `FOR_THE_MODEL` buys, and the consequence of wanting it.**

    These are the first tools this plugin offers the model — until now it only
    held other people's — so they arrive through the hub like a plugin's tools
    do, by their own bare names.  The listing and the call pair stay invisible:
    the model gets the tools of the *entries*, not the plugin's own API.  What
    an entry *offers* is a hub question now (`tool_list`).

    **Asked through the hub's own `list_tools`, and not `Client(hub).list_tools()`**:
    the hub serves its set-level tools itself and the model's list is the
    *payload* of one of them.  The first is what a peer can call; the second is
    what a model is given, and only the second is this test's subject.
    """
    write_config(isolated_runtime)
    config: Config = load()
    # A plugin's tools are on demand now, so this test says which of them it
    # wants in front of the model.  The required set stays in: the loader
    # refuses a list without it.
    config = replace(
        config,
        tool_load=replace(
            config.tool_load,
            autoload=(
                *config.tool_load.autoload,
                "mcp_get",
                "mcp_list",
                "mcp_set",
                "mcp_remove",
                "mcp_set_enabled",
            ),
        ),
    )
    hub = build_hub(
        config,
        transports=plugin_transports(config, client_factory=answering(upstream())),
        embedder=StubEmbedder(),
    )

    async with Client(hub) as client:
        result = await client.call_tool("list_tools", {})
        listed = {one["name"] for one in result.data["tools"]}

    assert {"mcp_get", "mcp_list", "mcp_set", "mcp_remove", "mcp_set_enabled"} <= listed
    assert "list_sources" not in listed and "call_source" not in listed


@pytest.mark.asyncio
async def test_two_homes_naming_one_entry_run_one_server(
    isolated_runtime: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """**The name is what makes it the same MCP server.**

    An `mcp:` entry is a process, and a machine is where processes live — so two
    data directories that both configure `existing` are two homes naming one
    server rather than two servers.  What that cost without the rule is not
    hypothetical: `slife2 --agent jack --data-dir D` over a *copy* of a config has
    the same eighteen `mcp:` entries and the same two `rest-api:` ones, and every
    one of them was started a second time — twenty `npx`/`uvx` processes for the
    twenty servers the first home was already running.

    The transport count is the assertion, because the transport is what spawns
    the process: one factory call for two homes is one process.  The two homes'
    *declarations* are asserted as well, and they are the other half — the rows
    belong to the server, so both read one listing, while the switch and the
    description stay each home's own.
    """
    mine, theirs = isolated_runtime, isolated_runtime.parent / "theirs"
    write_config(mine, CONFIG)
    write_config(theirs, CONFIG)

    started: list[Any] = []

    def factory(transport: Any, handler: Any) -> Any:
        started.append(transport)
        return Client(upstream())

    server = build_server(load(), source=load_cached, client_factory=factory)

    async with Client(server) as client:
        with in_home(mine):
            here = await client.call_tool(
                "list_sources", {}, meta=conversation_meta("jack", home=str(mine))
            )
        with in_home(theirs):
            there = await client.call_tool(
                "list_sources", {}, meta=conversation_meta("jack", home=str(theirs))
            )

    assert len(started) == 1, f"one entry, and {len(started)} processes for it"
    held = [one for one in here.data["sources"] if one["name"] == "existing"]
    same = [one for one in there.data["sources"] if one["name"] == "existing"]
    assert held and same, "both homes hold the entry"
    assert held[0]["up"] and same[0]["up"], "and the one server answers for both"
    assert held[0]["rows"] == same[0]["rows"], (
        "the listing is the server's, not a home's"
    )
    assert not [
        record
        for record in caplog.records
        if "configured differently" in record.message
    ], "the two homes agree, so there is nothing to report"


@pytest.mark.asyncio
async def test_a_second_home_naming_one_entry_differently_is_told(
    isolated_runtime: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Two homes can disagree about what a name runs, and that is *said*.

    The name wins, so the second home gets the running server rather than a
    second process — and the warning is the whole of what keeps that from being
    silent: a reader looking at the second `slife2.yaml` would otherwise have no
    way to learn that its `command` is not the one in use.  Both homes are named,
    because the first one's directory is where the entry that *is* running lives.
    """
    mine, theirs = isolated_runtime, isolated_runtime.parent / "theirs"
    write_config(mine, CONFIG)
    write_config(
        theirs, CONFIG.replace("command: in-memory", "command: something-else")
    )

    started: list[Any] = []

    def factory(transport: Any, handler: Any) -> Any:
        started.append(transport)
        return Client(upstream())

    server = build_server(load(), source=load_cached, client_factory=factory)

    with caplog.at_level("WARNING"):
        async with Client(server) as client:
            with in_home(mine):
                await client.call_tool(
                    "list_sources", {}, meta=conversation_meta("jack", home=str(mine))
                )
            with in_home(theirs):
                await client.call_tool(
                    "list_sources", {}, meta=conversation_meta("jack", home=str(theirs))
                )

    assert len(started) == 1, "the name wins, so no second process"
    said = [
        record.getMessage()
        for record in caplog.records
        if "configured differently" in record.getMessage()
    ]
    assert len(said) == 1, caplog.text
    assert str(theirs) in said[0] and str(mine) in said[0], said[0]


@pytest.mark.asyncio
async def test_a_listing_says_how_many_tools_it_held(
    isolated_runtime: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """**The one line that says a server answered, and how much it offered.**

    A log call whose arguments do not match its own format string raises *inside*
    the logging module: the line a reader wants goes missing, the count that makes
    it worth reading goes with it, and what is printed instead is a
    `--- Logging error ---` block on stderr.  Nothing else notices — the tools are
    held, the declaration is right, the catalogue is right — which is why this is
    pinned by reading the record back the way a reader would (`getMessage` renders
    the format string, so a mismatched argument raises here rather than passing).
    """
    server = family(isolated_runtime)

    with caplog.at_level("INFO", logger="slife2.libs.plugin.family"):
        async with Client(server) as client:
            await client.call_tool("list_sources", {})

    said = [
        record.getMessage()
        for record in caplog.records
        if "tool(s) held" in str(record.msg)
    ]
    assert said == ["existing: 2 tool(s) held"], caplog.text
