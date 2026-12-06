"""`slife2-restapi-tools`' five tools: the model editing `rest-api:`.

The same set as the MCP family, applied to the other section.  What these tests
are about is the part that is *not* the same: an API is written as a spec and a
base URL and expanded by the config layer into a proxy command, so what the
model writes and what the file holds are the declarative pair, and what follows
from that is a listing that shows a spec rather than `uvx`, a credential stored
as a reference rather than a secret, and one URL check before anything is
fetched.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError

from slife2.libs.host.config import load
from slife2.libs.host.configfile import read_section
from slife2.plugins.restapi.server import build_server
from tests.fakes import answering, config_file

pytestmark = pytest.mark.unit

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

# ── REST APIs ───────────────────────────────────────────────────────────────
rest-api:
  # Already here, and this comment is the file's.
  registry:
    spec: https://registry.example.test/openapi.json
    base_url: https://registry.example.test
    description: A registry.
"""


def write_config(data_dir: Path, text: str = CONFIG) -> Path:
    """This module's config, written where the loader looks for it."""
    return config_file(data_dir, text)


def upstream() -> FastMCP:
    """The proxy's own server, with a countable number of operations."""
    server = FastMCP("proxy")

    @server.tool
    def list_things() -> str:
        """List the things."""
        return "[]"

    @server.tool
    def get_thing(identifier: str) -> str:
        """Fetch one thing."""
        return identifier

    return server


def family(isolated_runtime: Path, text: str = CONFIG) -> FastMCP:
    write_config(isolated_runtime, text)
    return build_server(load(), client_factory=answering(upstream()))


async def ask(client: Client, tool: str, **arguments: Any) -> dict[str, Any]:
    """These tools answer with a dict, which is what the model reads."""
    result = await client.call_tool(tool, arguments)
    assert isinstance(result.data, dict), result
    return result.data


def section(isolated_runtime: Path) -> dict[str, Any]:
    return read_section("rest-api", path=isolated_runtime / "slife2.yaml")


def rest_config(
    *,
    spec: str = "https://api.example.test/openapi.yaml",
    base_url: str = "https://api.example.test",
    api_key: str = "",
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    cwd: str = "",
    description: str = "",
    enabled: bool = True,
) -> dict[str, Any]:
    """The whole `config` object `rest_api_set` takes — every field, every time."""
    return {
        "spec": spec,
        "base_url": base_url,
        "api_key": api_key,
        "args": args,
        "env": env,
        "cwd": cwd,
        "description": description,
        "enabled": enabled,
    }


# --- what is written ----------------------------------------------------------


@pytest.mark.asyncio
async def test_an_api_is_written_as_the_spec_it_is(isolated_runtime) -> None:
    """**The difference from the MCP family next door.**

    The section is declarative: the config layer expands it (`_rest_api`) into
    the proxy command, so the entry a model writes is the pair a person would
    write — which is also the only form that survives the proxy being swapped
    for something else.
    """
    async with Client(family(isolated_runtime)) as client:
        answer = await ask(
            client,
            "rest_api_set",
            name="github",
            config=rest_config(description="Issues and pull requests."),
        )

    entry = section(isolated_runtime)["github"]
    assert entry["spec"] == "https://api.example.test/openapi.yaml"
    assert entry["base_url"] == "https://api.example.test"
    assert "command" not in entry, "the expansion is the config layer's, not the file's"
    assert answer["state"] == "ready", "the one word every answer uses for a live link"
    assert answer["operations"] == 2, answer
    assert "tools" not in answer, "the other family's word for it"


@pytest.mark.asyncio
async def test_the_credential_is_stored_as_a_name_and_never_as_a_value(
    isolated_runtime,
) -> None:
    """**The one place a model could put a secret into a file that gets shared.**

    `api_key` is the *variable name*: the file keeps `${GITHUB_TOKEN}` and the
    value stays in the credential store.  A caller that already knows the syntax
    is not second-guessed.
    """
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client,
            "rest_api_set",
            name="github",
            config=rest_config(api_key="GITHUB_TOKEN"),
        )
        written_as_given = await ask(
            client,
            "rest_api_set",
            name="other",
            config=rest_config(api_key="${SOME_OTHER_TOKEN}"),
        )

    assert section(isolated_runtime)["github"]["api_key"] == "${GITHUB_TOKEN}"
    assert section(isolated_runtime)["other"]["api_key"] == "${SOME_OTHER_TOKEN}"
    assert written_as_given["state"] == "ready"
    assert "connected" not in written_as_given, (
        "the MCP family's word, in an answer about an API"
    )


@pytest.mark.asyncio
async def test_setting_an_api_again_replaces_the_whole_entry(isolated_runtime) -> None:
    """A `set` says what the entry *is*, so a field left out is gone.

    An API added with a credential and then set again without one keeps it no
    more.  `set_enabled` is the operation that changes one field and leaves the
    rest — a merge here would leave "stop using this key" unsayable.
    """
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client,
            "rest_api_set",
            name="github",
            config=rest_config(api_key="GITHUB_TOKEN"),
        )
        await ask(
            client,
            "rest_api_set",
            name="github",
            config=rest_config(),
        )

    entry = section(isolated_runtime)["github"]
    assert entry["spec"] == "https://api.example.test/openapi.yaml"
    assert "api_key" not in entry, "the credential this call did not name is gone"


@pytest.mark.asyncio
async def test_a_key_nothing_resolves_says_so_at_the_moment_it_is_written(
    isolated_runtime,
) -> None:
    """**One field now, or a 401 from somebody else's server one turn later.**

    An unresolved `${VAR}` is not an error — the config keeps the reference and
    the failure surfaces where the value is used — but for an API key the place
    it surfaces names nothing, so the answer carries the reference here instead.
    It is the *name* that a caller acts on (`credstore set` takes it), and the
    old sentence wrapped that name in advice the tool's schema says once.
    """
    async with Client(family(isolated_runtime)) as client:
        answer = await ask(
            client,
            "rest_api_set",
            name="github",
            config=rest_config(api_key="NOBODY_HAS_THIS_ONE"),
        )

    assert answer["unresolved"] == "${NOBODY_HAS_THIS_ONE}"
    assert section(isolated_runtime)["github"]["api_key"] == "${NOBODY_HAS_THIS_ONE}"


@pytest.mark.asyncio
async def test_a_credential_that_resolves_is_not_reported(
    isolated_runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The field is absent when there is nothing to say about it.

    A `${VAR}` the config can resolve is an ordinary credential, and an
    `unresolved: ""` on every answer would be a field a model learns to skip —
    the same reason `readiness` is silent for a skill that declares nothing.
    """
    monkeypatch.setenv("SLIFE2_TEST_KEY", "a-real-value")
    async with Client(family(isolated_runtime)) as client:
        answer = await ask(
            client,
            "rest_api_set",
            name="github",
            config=rest_config(api_key="SLIFE2_TEST_KEY"),
        )

    assert "unresolved" not in answer


@pytest.mark.asyncio
async def test_a_literal_key_is_refused_before_it_is_written(
    isolated_runtime,
) -> None:
    """**The tool writes a reference, never a secret.**

    A value that is neither `${VAR}` nor a bare name is a literal key, and
    writing one into the file would put the operator's secret in a file meant to
    be checked in.  The refusal names the one shape this tool accepts.
    """
    async with Client(family(isolated_runtime)) as client:
        with pytest.raises(ToolError, match=r"\$\{VAR\}"):
            await ask(
                client,
                "rest_api_set",
                name="github",
                config=rest_config(api_key="sk-live-literal"),
            )

    assert "github" not in section(isolated_runtime)


@pytest.mark.asyncio
async def test_a_url_that_is_not_http_is_refused_before_anything_is_fetched(
    isolated_runtime,
) -> None:
    """**The proxy child fetches the spec, so this URL is a request it makes.**

    The check has a reason: a `file://` URL or a scheme-less string handed to
    `spec` is a way to make a slife2 process read something nobody pointed it
    at — and the child does the reading, in a process nobody is watching.
    """
    write_config(isolated_runtime)
    before = (isolated_runtime / "slife2.yaml").read_text(encoding="utf-8")

    async with Client(family(isolated_runtime)) as client:
        with pytest.raises(ToolError) as local:
            await client.call_tool(
                "rest_api_set",
                {
                    "name": "sneaky",
                    "config": rest_config(spec="file:///etc/passwd"),
                },
            )
        with pytest.raises(ToolError):
            await client.call_tool(
                "rest_api_set",
                {
                    "name": "sneaky",
                    "config": rest_config(spec="api.example.test/openapi.yaml"),
                },
            )

    assert "must be an http(s) URL" in str(local.value)
    assert (isolated_runtime / "slife2.yaml").read_text(encoding="utf-8") == before
    assert "sneaky" not in section(isolated_runtime)


@pytest.mark.asyncio
async def test_a_private_address_is_not_refused(isolated_runtime) -> None:
    """**The half of that check that is a decision rather than a guard.**

    Private addresses are allowed on purpose — a local API is a legitimate thing
    to configure — so this pins the allowance rather than leaving it to be
    "hardened" into a block by whoever reads the check next.  A local spec is a
    spec; what is refused is a URL that is not http(s) at all.
    """
    async with Client(family(isolated_runtime)) as client:
        answer = await ask(
            client,
            "rest_api_set",
            name="localapi",
            config=rest_config(
                spec="http://127.0.0.1:8080/openapi.json",
                base_url="http://127.0.0.1:8080",
            ),
        )

    assert answer["name"] == "localapi"
    assert section(isolated_runtime)["localapi"]["spec"] == (
        "http://127.0.0.1:8080/openapi.json"
    )


@pytest.mark.asyncio
async def test_a_name_under_tools_is_refused_by_the_writer(isolated_runtime) -> None:
    """**The cross-section collision, caught by the loader and rolled back.**

    Both sections become `{name}__{tool}` in one tool list, so `slife2.libs.host.config`
    refuses a name in both — and it is the only place both are known.  What
    matters here is that the refusal reaches the caller *and* leaves the file
    alone: the write is validated before it counts.
    """
    text = (
        CONFIG
        + """\
mcp:
  clash:
    command: npx
"""
    )
    write_config(isolated_runtime, text)
    before = (isolated_runtime / "slife2.yaml").read_text(encoding="utf-8")

    async with Client(family(isolated_runtime, text)) as client:
        with pytest.raises(ToolError) as raised:
            await client.call_tool(
                "rest_api_set",
                {
                    "name": "clash",
                    "config": rest_config(),
                },
            )

    assert "already configured under `mcp:`" in str(raised.value)
    assert (isolated_runtime / "slife2.yaml").read_text(encoding="utf-8") == before


# --- reading one --------------------------------------------------------------


@pytest.mark.asyncio
async def test_get_returns_the_whole_entry(isolated_runtime) -> None:
    """Every writable field, so `rest_api_set` can take the same object back."""
    async with Client(family(isolated_runtime)) as client:
        answer = await ask(client, "rest_api_get", name="registry")

    config = answer["config"]
    assert config["spec"] == "https://registry.example.test/openapi.json"
    assert config["base_url"] == "https://registry.example.test"
    assert config["api_key"] == ""
    assert config["args"] is None
    assert config["env"] is None
    assert config["cwd"] == ""
    assert config["description"] == "A registry."
    assert config["enabled"] is True
    assert answer["state"] == "ready"
    assert answer["operations"] == 2


@pytest.mark.asyncio
async def test_setting_enabled_true_or_false_starts_or_stops_the_proxy(
    isolated_runtime,
) -> None:
    """**`enabled` is the switch, through the whole-entry `set` too.**

    The entry is written first and then held; a false switch must release the
    link (stopping the proxy when this is its last home), and a true one must
    acquire and connect it again.
    """
    async with Client(family(isolated_runtime)) as client:
        off = await ask(
            client,
            "rest_api_set",
            name="registry",
            config=rest_config(enabled=False),
        )
        listed_off = await ask(client, "rest_api_list")
        off_entry = section(isolated_runtime)["registry"]
        on = await ask(
            client,
            "rest_api_set",
            name="registry",
            config=rest_config(enabled=True),
        )
        listed_on = await ask(client, "rest_api_list")

    assert off["state"] == "off"
    assert off["config"]["enabled"] is False
    assert "operations" not in off, "a stopped proxy has no count to report"
    assert listed_off["apis"][0]["state"] == "off"
    assert off_entry["enabled"] is False

    assert on["state"] == "ready"
    assert on["config"]["enabled"] is True
    assert on["operations"] == 2, "written back on, and connected again"
    assert listed_on["apis"][0]["state"] == "ready"
    assert "enabled" not in section(isolated_runtime)["registry"], "on is the default"


@pytest.mark.asyncio
async def test_get_then_set_is_a_no_op(isolated_runtime) -> None:
    """`set(get())` reproduces the file; the object is the whole entry."""
    write_config(isolated_runtime)
    before = section(isolated_runtime)

    async with Client(family(isolated_runtime)) as client:
        config = (await ask(client, "rest_api_get", name="registry"))["config"]
        await ask(client, "rest_api_set", name="registry", config=config)

    assert section(isolated_runtime) == before


@pytest.mark.asyncio
async def test_get_masks_a_literal_key_and_set_leaves_it_alone(
    isolated_runtime,
) -> None:
    """A literal key is the operator's secret; `""` is the one field that keeps it."""
    literal = CONFIG.replace(
        "    description: A registry.\n",
        "    api_key: sk-literal-secret\n    description: A registry.\n",
    )
    write_config(isolated_runtime, literal)

    async with Client(family(isolated_runtime, literal)) as client:
        answer = await ask(client, "rest_api_get", name="registry")
        assert answer["config"]["api_key"] == ""
        assert "sk-literal-secret" not in str(answer)
        config = answer["config"]
        config["description"] = "Renamed."
        await ask(client, "rest_api_set", name="registry", config=config)

    entry = section(isolated_runtime)["registry"]
    assert entry["api_key"] == "sk-literal-secret", "the key is untouched"
    assert entry["description"] == "Renamed."


@pytest.mark.asyncio
async def test_get_refuses_the_command_form(isolated_runtime) -> None:
    """A proxy somebody pins has no spec, and this pair edits the spec form."""
    command_form = (
        CONFIG
        + """\
  pinned:
    command: uvx
    args: [--from, my-proxy, run]
"""
    )
    write_config(isolated_runtime, command_form)

    async with Client(family(isolated_runtime, command_form)) as client:
        with pytest.raises(ToolError) as refused:
            await ask(client, "rest_api_get", name="pinned")

    assert "command:" in str(refused.value)
    assert "spec" in str(refused.value)


@pytest.mark.asyncio
async def test_the_set_schema_is_the_prompt(isolated_runtime) -> None:
    """The required fields are visible before the call."""
    async with Client(family(isolated_runtime)) as client:
        tools = {one.name: one for one in await client.list_tools()}

    config = tools["rest_api_set"].input_schema["properties"]["config"]
    assert config["additionalProperties"] is False
    assert config["required"] == [
        "spec",
        "base_url",
        "api_key",
        "args",
        "env",
        "cwd",
        "description",
        "enabled",
    ]


# --- the listing --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_listing_shows_what_it_is_and_not_the_proxy(
    isolated_runtime,
) -> None:
    """A listing is for choosing, not for reading the entry.

    The name, the operator's description, the state and the operation count are
    what a model picks an API with; the spec, base URL and credential are
    `rest_api_get`'s.  A row built from the held settings would say
    `uvx mcp-openapi-proxy`, and one built from the file would spend the browse
    on a document nobody choosing between APIs reads.
    """
    async with Client(family(isolated_runtime)) as client:
        listed = await ask(client, "rest_api_list")

    (row,) = listed["apis"]
    assert row["name"] == "registry"
    assert row["state"] == "ready"
    assert row["operations"] == 2
    assert row["description"] == "A registry."
    assert set(row) == {"name", "state", "operations", "description"}
    assert "mcp-openapi-proxy" not in str(listed)


@pytest.mark.asyncio
async def test_removing_and_switching_behave_as_they_do_next_door(
    isolated_runtime,
) -> None:
    """The two lifecycle answers, over this section's words."""
    async with Client(family(isolated_runtime)) as client:
        off = await ask(client, "rest_api_set_enabled", name="registry", enabled=False)
        listed = await ask(client, "rest_api_list")
        off_entry = section(isolated_runtime)["registry"]
        on = await ask(client, "rest_api_set_enabled", name="registry", enabled=True)
        removed = await ask(client, "rest_api_remove", name="registry")
        gone = await ask(client, "rest_api_list")

    assert off["state"] == "off" and off["enabled"] is False
    assert off_entry["enabled"] is False
    assert [row["state"] for row in listed["apis"]] == ["off"]
    assert on["state"] == "ready" and on["operations"] == 2
    assert removed == {"name": "registry", "removed": True}
    assert gone == {"apis": [], "total": 0, "limit": 50, "offset": 0}, gone


@pytest.mark.asyncio
async def test_both_entry_tools_describe_a_live_api_the_same_way(
    isolated_runtime,
) -> None:
    """**One state, one sentence, this family's words** — and it was two.

    `rest_api_set` and `rest_api_set_enabled` reach a live API by different
    routes, and a model that got two accounts of the same connection would be
    reading two vocabularies for one mechanism — which is the failure
    `slife2.libs.plugin.family.FamilyWords` exists to make impossible, and which had
    happened anyway: the `set` answer was written out by hand with `connected`,
    `tool(s)` and `` `set_enabled` `` hardcoded into it, so this family
    described an API as *connected* with two *tools* and pointed at a tool that
    does not exist (`mcp_set_enabled` is the MCP family's).  The `set_enabled`
    answer went through `FamilyWords` and was right, which is exactly why every
    test that touched only *it* passed.

    Both are asked here in one test, because the defect was their disagreement:
    an assertion about either one alone cannot see it.  The two answers are now
    built once (`entry_report`), so what this pins is that they are the *same*
    dict where it matters and carry this family's word for a row.
    """
    async with Client(family(isolated_runtime)) as client:
        written = await ask(
            client,
            "rest_api_set",
            name="other",
            config=rest_config(),
        )
        switched = await ask(client, "rest_api_set_enabled", name="other", enabled=True)

    for answer in (written, switched):
        assert answer["state"] == "ready", answer
        assert answer["operations"] == 2, answer
        assert "tools" not in answer, answer
        assert "connected" not in answer, answer


@pytest.mark.asyncio
async def test_get_hides_a_literal_env_value_and_set_keeps_it(
    isolated_runtime,
) -> None:
    """**`env` is the same credential in another field.**

    The proxy child is handed it, and `rest_api_get` used to return the literal
    verbatim while the MCP family hid the identical field — the secret reached
    the model's context, the turn record and every provider request.  Hiding it
    needs the set-side half too: the empty value `get` hands back must keep the
    file's literal, or `set(get())` deletes it.
    """
    literal = CONFIG.replace(
        "    description: A registry.\n",
        "    env:\n      PROXY_TOKEN: sk-env-literal\n    description: A registry.\n",
    )
    write_config(isolated_runtime, literal)
    before = section(isolated_runtime)

    async with Client(family(isolated_runtime, literal)) as client:
        shown = await ask(client, "rest_api_get", name="registry")
        assert shown["config"]["env"] == {"PROXY_TOKEN": ""}
        assert "sk-env-literal" not in str(shown)
        written = await ask(
            client, "rest_api_set", name="registry", config=shown["config"]
        )
        assert written["config"]["env"] == {"PROXY_TOKEN": ""}

    assert section(isolated_runtime) == before, "the literal survived the round trip"


@pytest.mark.asyncio
async def test_a_literal_env_value_written_afresh_is_kept(isolated_runtime) -> None:
    """A value the caller names is written as given, not swallowed by the keep rule."""
    async with Client(family(isolated_runtime)) as client:
        await ask(
            client,
            "rest_api_set",
            name="github",
            config=rest_config(env={"PROXY_TOKEN": "sk-new", "LIMIT": "4000"}),
        )

    assert section(isolated_runtime)["github"]["env"] == {
        "PROXY_TOKEN": "sk-new",
        "LIMIT": "4000",
    }


@pytest.mark.asyncio
async def test_unresolved_env_is_named_and_an_empty_one_clears_it(
    isolated_runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reference is shown, so an empty one is the caller clearing it; one that
    resolves to nothing is named instead of leaving the proxy to start without it.
    """
    monkeypatch.delenv("MISSING_REST_KEY", raising=False)
    reference = CONFIG.replace(
        "    description: A registry.\n",
        "    env:\n      PROXY_TOKEN: ${MISSING_REST_KEY}\n    description: A registry.\n",
    )
    write_config(isolated_runtime, reference)

    async with Client(family(isolated_runtime, reference)) as client:
        shown = await ask(client, "rest_api_get", name="registry")
        assert shown["config"]["env"] == {"PROXY_TOKEN": "${MISSING_REST_KEY}"}
        assert shown["unresolved_env"] == ["${MISSING_REST_KEY}"]
        config = shown["config"]
        config["env"]["PROXY_TOKEN"] = ""
        written = await ask(client, "rest_api_set", name="registry", config=config)

    assert "unresolved_env" not in written
    assert "env" not in section(isolated_runtime)["registry"]
