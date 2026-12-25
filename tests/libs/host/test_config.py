"""Config loading: providers, models, and the resolution chain for secrets.

These tests cover the parts the config shape has to get right — several models
per provider, a `provider/model` reference that is unambiguous, and parameters
that are absent rather than defaulted.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import slife2.libs.host.config
from slife2.libs.host import organization_doc
from slife2.libs.host.config import (
    A2A_BROKER_ENV_VAR,
    API_BACKENDS,
    APPROVAL_HUMAN,
    APPROVAL_MACHINE,
    DEFAULT_TOOL_RESULT_BYTES,
    LOCAL,
    MIN_TOOL_RESULT_BYTES,
    PLUGINS,
    REMOTE,
    ConfigError,
    ModelSettings,
    default_config,
    find_config_path,
    first_reference,
    load,
    load_cached,
    net_settings,
    organization_profiles_mapping,
    parse_organization_profiles,
    post_for,
    post_refusal,
    resolve_secret,
)
from slife2.libs.host.paths import DATA_ENV_VAR, machine_config_path

#: The real WSL mode reader, captured at import: the autouse `isolated_runtime`
#: fixture replaces the module attribute with `lambda: False`, and the tests
#: below are about the reader itself.
_real_wsl_mirrored = slife2.libs.host.config._wsl_mirrored

A_PROVIDER = """
providers:
  default: local/small
  local:
    api: openai-completions
    base_url: https://example.test/v1
    api_key: ${SLIFE2_TEST_KEY}
    models:
      - model: big
        context_window: 100000
        max_tokens: 4000
        temperature: 0.3
      - model: small
        context_window: 2000
embeddings:
  providers:
    local:
      base_url: http://127.0.0.1:17347/v1
      model: small-emb
"""


#: The smallest valid `providers:` and `embeddings:` sections.  **A file
#: without either is refused** (SDD §4.1), so a test about another section gets
#: these prepended; none of them asserts on them, and their one row each is
#: named so it cannot be mistaken for a section a test meant to write.
A_MINIMAL_PROVIDER = """
providers:
  test:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - model: test-model
        context_window: 1000
"""

A_MINIMAL_EMBEDDINGS = """
embeddings:
  providers:
    test:
      base_url: http://127.0.0.1:17347/v1
      model: test-emb
"""

#: The policy definitions every test home gets beside its `slife2.yaml`.
A_MINIMAL_CONTEXT = """\
version: 1
policies:
  dual_granularity:
    kind: dual_granularity
    ceiling: 0.8
    recall_page_limit: 80
    min_similarity: 0.52
    keyword_weight: 1.0
    rerank_min_score: 0.3
    compact_at: 0.9
"""


def _dump(mapping: dict) -> str:
    return yaml.safe_dump(mapping, sort_keys=False)


def write(tmp_path, text: str, *, required: bool = True, machine: bool = True):
    """Write *text* where the loader looks, with the sections every file needs.

    **A missing required section is prepended**, because the loader refuses a
    file without one and a test about `tool_load:` would otherwise be a test
    about that refusal.  Pass `required=False` when the file's own subject is
    the absence of a section, or the shape of the top level.

    **Machine-level sections are written to the machine config**, because that
    is where they live now: `servers:`, `file-tunnel:`, `wsl_port_offset:` and
    the local `broker:` are one set per machine, not a home's.  A `broker:`
    nested under `subagent:` moves there too; `peer_agent.broker:` stays in the
    home file, because the global mesh may meet somewhere else.  Pass
    `machine=False` to leave everything in the home file, which is what the
    refusal tests assert.
    """
    if required:
        if not re.search(r"^providers:", text, re.MULTILINE):
            text = A_MINIMAL_PROVIDER + text
        if not re.search(r"^embeddings:", text, re.MULTILINE):
            text = A_MINIMAL_EMBEDDINGS + text
    if machine:
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError:
            parsed = None
        if isinstance(parsed, dict):
            moved: dict = {}
            for key in ("servers", "file-tunnel", "wsl_port_offset", "broker"):
                if key in parsed:
                    moved[key] = parsed.pop(key)
            subagent = parsed.get("subagent")
            if isinstance(subagent, dict):
                if "broker" in subagent:
                    moved["broker"] = subagent.pop("broker")
                if "provider" in subagent:
                    broker = moved.setdefault("broker", {})
                    if isinstance(broker, dict):
                        broker["provider"] = subagent.pop("provider")
            machine_path = machine_config_path()
            if moved:
                machine_path.parent.mkdir(parents=True, exist_ok=True)
                machine_path.write_text(_dump(moved), encoding="utf-8")
                text = _dump(parsed)
            else:
                # A later `write` in one test is a fresh file, not a merge: an
                # earlier case's `servers:` must not leak into this one.
                machine_path.unlink(missing_ok=True)
    path = tmp_path / "slife2.yaml"
    path.write_text(text, encoding="utf-8")
    context = tmp_path / "context.yaml"
    if not context.exists():
        context.write_text(A_MINIMAL_CONTEXT, encoding="utf-8")
    return path


# --- the built-in defaults ---------------------------------------------------


def test_the_defaults_are_one_working_provider() -> None:
    """The base a file is built on carries a provider a test can resolve.

    **No file inherits it** — `providers:` is required (SDD §4.1) — but a test
    that hands `default_config()` to a server needs a model to name, and this
    is it.  Deliberately *not* equal to the checked-in `slife2.yaml`, which
    lists the providers this machine can reach — a config carrying somebody's
    provider table would be wrong for everybody else.
    """
    config = default_config()
    assert list(config.providers) == ["deepseek"]
    assert config.default == "deepseek/deepseek-flash"


def test_the_defaults_resolve() -> None:
    config = default_config()
    name, provider, model = config.resolve()
    assert name == "deepseek"
    assert provider.api in API_BACKENDS
    assert model.model == "deepseek-flash"
    # A provider has no address of its own: it is reached through the server for
    # its protocol, which one process speaks for every provider that uses it.
    assert config.server(provider.api).url.startswith("http://")


def test_every_api_has_a_backend_module() -> None:
    for api, module in API_BACKENDS.items():
        assert module.startswith("slife2.plugins.llm."), api


def test_every_plugin_row_describes_a_real_server() -> None:
    """A row of `PLUGINS` names a module, and that module answers to its name.

    **This used to be fifteen spelled-out assertions**, one per server, because
    each name was written twice — here and as a `SERVER_NAME` literal in the
    server's own module — and something had to notice when one of them drifted.
    The name has one home now, so what is left to check is the half a table
    cannot check about itself: that the module path is a module, and that the
    module agrees about the name it puts on the wire (`FastMCP(name)`), which is
    what a client compares against to prove it reached the server it meant
    (`slife2.libs.plugin.protocol.identifies`), and about the `servers:` key its
    address is filed under.

    Importing a server module is safe *here* and nowhere else in this file's
    neighbourhood: the rule the names exist for is that the TUI and the agent
    loop must not, and this is a test that does nothing else.
    """
    import importlib

    for one in PLUGINS:
        module = importlib.import_module(one.module)
        assert module.SERVER_NAME == one.name, one.key
        # A model backend's wire protocol is also its `servers:` key, so its
        # module binds the same fact as `API` rather than `CONFIG_KEY`.
        key = getattr(module, "CONFIG_KEY", None) or getattr(module, "API", None)
        assert key == one.key, one.key
        assert one.module.startswith("slife2.plugins."), one.key
        assert 0 < one.port < 65536, one.key
    assert len({one.key for one in PLUGINS}) == len(PLUGINS)
    assert len({one.name for one in PLUGINS}) == len(PLUGINS)


def test_every_plugin_that_starts_by_name_has_a_console_script() -> None:
    """The launcher starts a row's module; a person starts the same server by name.

    Every row but the local network's has a console script, because the README
    documents each one as a command a process manager or a person can run.  The
    local network is the one exception, and it is documented as one: its module
    is the second entry point into the a2a process
    (`slife2.plugins.a2a.local_server`), started with `python -m`.  A script
    missing here is a documented command that does not exist — which is how
    `slife2-jobs` was one until this test.
    """
    import tomllib

    root = Path(__file__).resolve().parents[3]
    table = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = table["project"]["scripts"]
    missing = [
        one.name
        for one in PLUGINS
        if one.module != "slife2.plugins.a2a.local_server" and one.name not in scripts
    ]

    assert not missing, f"documented executables that are not installed: {missing}"


def test_a_name_the_model_may_not_unload_is_spelled_on_both_sides() -> None:
    """`skill_use` is served by a plugin and kept in the list by the config.

    The name crosses a process boundary — `slife2-skills` serves the tool, and
    `slife2.libs.host.config.REQUIRED_AUTOLOAD` names it in the list that starts
    loaded and that the model may not empty, because the playbooks are what
    every session is meant to reach for — so it is written twice.  This is what
    notices when one side is renamed and the other is not, and the failure it
    prevents is silent in both directions: a config naming a tool nothing
    serves protects nothing, and a server renamed out from under the list hands
    the model a tool it can throw away.
    """
    from slife2.libs.host.config import REQUIRED_AUTOLOAD
    from slife2.plugins.skills import playbooks as skills
    from slife2.plugins.skills.server import CONFIG_KEY, SOURCE

    assert skills.USE_TOOL in REQUIRED_AUTOLOAD

    # And the two ids a declared row must keep apart: the source is what the
    # catalogue files the rows under and the key is what the launcher starts.
    assert SOURCE != CONFIG_KEY


def test_a_document_source_has_one_spelling() -> None:
    """**One name per source, and no second copy to keep in step.**

    The boot pass needs these without asking anybody (`ToolStore.reset` withdraws
    the verdict on rows whose source the config does not name), the hub files
    rows under them, and the family plugins refuse a name that would collide with
    one — so the protocol, the declaring plugin and the hub each read the same
    word.

    This used to be three copies held together by this test, which is a test
    standing in for a language feature.  Now the copies are *aliases*, and what
    is asserted is that nothing has quietly grown a copy of its own.
    """
    from slife2.libs.plugin.protocol import CLI_SOURCE as CONTRACT_CLI
    from slife2.libs.plugin.protocol import JOB_SOURCE as CONTRACT_JOB
    from slife2.libs.plugin.protocol import SKILLS_SOURCE as CONTRACT_SKILLS
    from slife2.plugins.cli.server import SOURCE as CLI_SOURCE
    from slife2.plugins.jobs.server import SOURCE as JOB_SOURCE
    from slife2.plugins.skills.server import SOURCE as SKILLS_SOURCE
    from slife2.plugins.toolhub.server import CLI_SOURCE as HUB_CLI
    from slife2.plugins.toolhub.server import JOB_SOURCE as HUB_JOB
    from slife2.plugins.toolhub.server import SKILLS_SOURCE as HUB_SKILLS

    assert HUB_SKILLS is SKILLS_SOURCE is CONTRACT_SKILLS
    assert HUB_CLI is CLI_SOURCE is CONTRACT_CLI
    assert HUB_JOB is JOB_SOURCE is CONTRACT_JOB


def test_the_cut_in_name_is_spelled_on_all_four_sides() -> None:
    """`_check_new_input` is written into a conversation, so four things must agree.

    One name crosses more boundaries than `skill_use` does, because this tool is
    not merely refused to the model — it is *called by the harness* and its pair
    is read back by the model:

    * `slife2.plugins.agent.server` declares it and writes the call,
    * `slife2.libs.host.config.REQUIRED_AUTOLOAD` keeps it on the list the model
      cannot unload,
    * `slife2.libs.store.db` is the gate that lets a `_`-prefixed name through at all, and
    * the request's `tools` array has to carry it, or the Responses and Messages
      backends reject every turn that follows the delivery.

    Each of those is a silent failure in a different direction — a pair naming a
    tool that is not declared is a 400, and a name the model can unload is a 400
    one turn later — so the spellings are held together here rather than left to
    a comment.
    """
    from slife2.libs.host.config import REQUIRED_AUTOLOAD
    from slife2.libs.store.catalogue import MODEL_VISIBLE_HARNESS_TOOLS
    from slife2.plugins.agent.server import CHECK_NEW_INPUT

    assert CHECK_NEW_INPUT == "_check_new_input"
    assert CHECK_NEW_INPUT in REQUIRED_AUTOLOAD
    assert CHECK_NEW_INPUT in MODEL_VISIBLE_HARNESS_TOOLS


def test_context_compact_is_held_together_across_the_same_boundaries() -> None:
    """`_context_compact` is written into a conversation, so the same four agree.

    It is the third harness pair: the server declares it and writes the call,
    the autoload keeps it in the model's list, the store's gate lets the
    `_`-prefixed name through, and every request that follows the pair declares
    it.  A rename or a missing gate is a 400 one turn later, with nothing naming
    the tool.
    """
    from slife2.libs.host.config import REQUIRED_AUTOLOAD
    from slife2.libs.store.catalogue import MODEL_VISIBLE_HARNESS_TOOLS
    from slife2.plugins.agent.server import CONTEXT_COMPACT

    assert CONTEXT_COMPACT == "_context_compact"
    assert CONTEXT_COMPACT in REQUIRED_AUTOLOAD
    assert CONTEXT_COMPACT in MODEL_VISIBLE_HARNESS_TOOLS


def test_context_usage_is_loaded_because_the_compaction_reads_it() -> None:
    """The status read is the only way the model sees how close it is to the
    automatic pass.  A load step between the question and the answer is the turn
    model not asking, so the reader starts in the list."""
    from slife2.libs.host.config import REQUIRED_AUTOLOAD
    from slife2.plugins.agent.server import CONTEXT_USAGE

    assert CONTEXT_USAGE == "context_usage"
    assert CONTEXT_USAGE in REQUIRED_AUTOLOAD


# --- providers and models ----------------------------------------------------


def test_a_provider_carries_its_credentials_and_its_models(tmp_path) -> None:
    config = load(write(tmp_path, A_PROVIDER))
    provider = config.provider("local")
    assert provider.api == "openai-completions"
    assert provider.base_url == "https://example.test/v1"
    assert list(provider.models) == ["big", "small"]
    # ...and it is reached through the server for its protocol.
    assert config.server(provider.api).url == config.server("openai-completions").url


def test_a_model_keeps_only_what_was_configured(tmp_path) -> None:
    """Absent is a real value, not a missing one.

    `None` means "send nothing and let the gateway decide".  A gateway that
    rejects a temperature it did not ask for is a real thing, so a default
    quietly substituted here would be a bug in the field most likely to be
    blamed on the gateway.
    """
    provider = load(write(tmp_path, A_PROVIDER)).provider("local")
    big = provider.model("big")
    small = provider.model("small")

    assert (big.temperature, big.top_p, big.max_tokens) == (0.3, None, 4000)
    assert (small.temperature, small.top_p, small.max_tokens) == (None, None, None)
    assert (big.context_window, small.context_window) == (100000, 2000)


@pytest.mark.parametrize("line", ["", "context_window: 0", "context_window: null"])
def test_a_model_without_a_positive_window_is_refused(tmp_path, line: str) -> None:
    """**The window is the one fact a model entry must state.**

    Every bound in a turn is a fraction of it: the recall's token budget, the
    compaction threshold, the status bar.  A window nobody stated used to leave
    the recall bounded by retrieval width alone; now the file is refused where
    it is written.  Zero and `null` are not a window either.
    """
    path = write(
        tmp_path,
        f"""
providers:
  p:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - model: m
        {line}
""",
    )
    with pytest.raises(ConfigError, match="context_window"):
        load(path)


def test_a_model_entry_keeps_its_input(tmp_path) -> None:
    provider = load(write(tmp_path, A_PROVIDER)).provider("local")
    assert provider.model("small").input == ("text",)


def test_vision_is_opted_into_by_listing_image(tmp_path) -> None:
    path = write(
        tmp_path,
        """
providers:
  p:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - model: sees
        input: [text, image]
        context_window: 1000
      - model: blind
        context_window: 1000
""",
    )
    provider = load(path).provider("p")
    assert provider.model("sees").accepts_images is True
    assert provider.model("blind").accepts_images is False


def test_document_and_audio_input_are_declared_the_same_way(tmp_path) -> None:
    path = write(
        tmp_path,
        """
providers:
  p:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - model: reads
        input: [text, document, audio]
        context_window: 1000
""",
    )
    model = load(path).provider("p").model("reads")
    assert model.accepts_documents is True
    assert model.accepts_audio is True
    assert model.accepts_images is False


def test_the_responses_store_flag_is_tri_state(tmp_path) -> None:
    """Absent must stay distinguishable from `false`.

    They are different requests: leaving `compat.store` out sends nothing and
    keeps whatever default the endpoint has — which for this API is to retain
    the response — while `store: false` asks for the opposite.  A `bool(...)` in
    the parser would collapse the two, and the bug would look like a config that
    quietly stopped working.
    """
    path = write(
        tmp_path,
        """
providers:
  p:
    api: openai-responses
    base_url: https://example.test/v1
    models:
      - model: refused
        context_window: 1000
        compat: {store: false}
      - model: asked
        context_window: 1000
        compat: {store: true}
      - model: silent
        context_window: 1000
""",
    )
    provider = load(path).provider("p")
    assert provider.model("refused").store is False
    assert provider.model("asked").store is True
    assert provider.model("silent").store is None


def test_a_store_flag_on_another_protocol_is_carried_but_unused(tmp_path) -> None:
    """The field is on the neutral model, so any provider may set it.

    Nothing rejects it — the backends that do not read it simply ignore it,
    which is what `compat` is for.  What must *not* happen is a crash on a
    config that mentions it under the wrong `api`.
    """
    path = write(
        tmp_path,
        """
providers:
  p:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - model: m
        context_window: 1000
        compat: {store: false}
""",
    )
    assert load(path).provider("p").model("m").store is False


def test_a_cache_control_setting_reaches_the_anthropic_adapter(tmp_path) -> None:
    """The switch is carried on the neutral model, like the other compat keys.

    It is opt-in per model because an Anthropic-compatible gateway need not
    implement the field, so the parser carries the spelling and the adapter
    decides what to send; an absent value leaves it off.
    """
    path = write(
        tmp_path,
        """
providers:
  p:
    api: anthropic-messages
    base_url: https://example.test
    models:
      - model: cached
        context_window: 1000
        compat: {cache_control: 1h}
      - model: silent
        context_window: 1000
""",
    )
    provider = load(path).provider("p")
    assert provider.model("cached").cache_control == "1h"
    assert provider.model("silent").cache_control == ""


def test_the_prompt_budget_is_one_rule() -> None:
    """The server's `ModelSettings` and the TUI's picker compute one figure.

    It was two subtractions (`ModelSettings.prompt_window` and the picker's
    copy of the expression); a reserve or a different clamp added to one would
    leave the picker's bar describing a window the server does not use.
    """
    from slife2.libs.host.config import prompt_budget

    assert prompt_budget(1000, 400) == 600
    assert prompt_budget(1000, None) == 1000
    assert prompt_budget(100, 200) == 0
    assert (
        ModelSettings(model="m", context_window=1000, max_tokens=400).prompt_window
        == 600
    )


def test_a_provider_with_nowhere_to_send_is_refused(tmp_path) -> None:
    """The hole the embedding provider always guarded, closed on the chat side.

    A provider entry carrying a key and no `base_url` makes the SDK fall back
    to its **own** default host — so the key, and every message of every
    conversation, is posted to somebody else's server.  The
    `embeddings.providers:` loader has refused this from the start; the chat
    loader accepted it.
    """
    path = write(
        tmp_path,
        """
providers:
  p:
    api: openai-completions
    api_key: sk-live
    models: [{model: m, context_window: 1000}]
""",
    )
    with pytest.raises(ConfigError, match="needs `base_url`"):
        load(path)


@pytest.mark.parametrize(
    ("section", "entry"),
    [
        ("mcp", "command: npx"),
        ("rest-api", "spec: https://example.test/openapi.json"),
    ],
)
@pytest.mark.parametrize("name", ["skills", "cli", "job"])
def test_an_entry_named_after_a_document_source_is_refused(
    tmp_path, section: str, entry: str, name: str
) -> None:
    """**A source is a name, and one hub source may not take another's.**

    The management tools refuse it, and a hand edit reached the loader: the hub
    then dropped one of the two declarations, and if the document plugin failed
    that refresh the entry's whole-list merge replaced the playbook rows.  The
    ship's own `skills`, `cli` and `job` sources are the names.
    """
    with pytest.raises(ConfigError, match="shadow that source"):
        load(write(tmp_path, f"{section}:\n  {name}:\n    {entry}\n"))


@pytest.mark.parametrize(
    "entry",
    [
        'p:\n    api: ""\n    base_url: https://x/v1\n    models: [{model: m, context_window: 1000}]\n',
        'p:\n    api: openai-completions\n    base_url: ""\n    models: [{model: m, context_window: 1000}]\n',
        "p:\n",
    ],
)
def test_a_required_entry_key_written_empty_is_a_refusal_not_a_traceback(
    tmp_path, entry: str
) -> None:
    """**An empty required key is an absence, and the section owns its sentence.**

    `api: ""` (or a provider entry written as a bare `p:`) used to be left out
    of the mapping the settings object was built from, so the loader raised
    `TypeError: ProviderSettings.__init__() missing 'api'` — past every
    `ConfigError` handler, out of `slife2` as a traceback.
    """
    path = write(tmp_path, "providers:\n  " + entry, required=False)
    with pytest.raises(ConfigError, match="needs `"):
        load(path)


def test_an_explicit_zero_is_not_read_as_absent(tmp_path) -> None:
    """`int(x or default)` reads a written `0` as "not given".

    Two settings fail visibly when that happens: a threshold of zero is the
    configuration the guard exists to refuse, and was silently replaced by the
    default instead; and `port: 0` is a server bound somewhere the launcher
    will never look for it.  `max_iterations: 0` used to fail too — it was read as
    sixteen — and is the one that changed sides: a written zero is now the
    config's "no cap", so this reader keeping it is what makes the setting mean
    what it says.
    """
    path = write(tmp_path, "tool_load:\n  threshold: 0\n")
    with pytest.raises(ConfigError, match="would evict every tool"):
        load(path)

    path = write(tmp_path, "tool_load:\n  threshold: -5\n")
    with pytest.raises(ConfigError, match="would evict every tool"):
        load(path)

    path = write(tmp_path, "agent:\n  max_iterations: 0\n")
    assert load(path).agent.max_iterations == 0, "a written zero is a written zero"

    path = write(tmp_path, "servers:\n  context:\n    port: 0\n")
    with pytest.raises(ConfigError, match="is not a port"):
        load(path)


def test_the_tui_display_mode_defaults_to_classic_and_reads_live(tmp_path) -> None:
    """The window's display mode is a config choice; classic is the default."""
    assert load(write(tmp_path, "tui: {}\n")).tui.display == "classic"
    assert load(write(tmp_path, "tui:\n  display: live\n")).tui.display == "live"
    with pytest.raises(ConfigError, match="not a display mode"):
        load(write(tmp_path, "tui:\n  display: fancy\n"))


def test_the_autoload_list_defaults_to_the_names_the_system_works_by(
    tmp_path,
) -> None:
    """Without a list, the shipped default is the required set — no tools of ours.

    `tool_load.autoload` names the tools that start in the model's list, and a
    plugin's tools are not there by default any more.  What must be there is the
    set the system works by; a config that leaves one out is refused here rather
    than at the first turn whose harness pair names a tool the request does not
    declare.
    """
    from slife2.libs.host.config import REQUIRED_AUTOLOAD

    config = load(write(tmp_path, "tool_load:\n  threshold: 50\n"))
    assert config.tool_load.autoload == REQUIRED_AUTOLOAD
    assert config.tool_load.threshold == 50

    mine = (*REQUIRED_AUTOLOAD, "turn_read", "serper__search")
    text = "tool_load:\n  autoload:\n" + "".join(f"    - {name}\n" for name in mine)
    config = load(write(tmp_path, text))
    assert config.tool_load.autoload == mine, "the operator's names are kept"

    path = write(
        tmp_path,
        "tool_load:\n  autoload:\n    - turn_read\n",
    )
    with pytest.raises(ConfigError, match="missing .*tool_search"):
        load(path)

    path = write(tmp_path, "tool_load:\n  autoload:\n    - ''\n")
    with pytest.raises(ConfigError, match="cannot be blank"):
        load(path)


def test_no_cap_is_spelt_zero_or_not_at_all(tmp_path) -> None:
    """**A cap is something asked for**, so a config that does not ask for one
    does not have one: an absent key and a written `0` are one statement, and
    the loop is handed the same 0 either way.

    A negative is the other side of that.  It is not a number of iterations, and the
    one direction it could be read in — "no cap" — is the setting that never
    stops, so a config that missed a keystroke would get the most expensive of
    the three meanings rather than the one line every other bad value produces.
    """
    assert load(write(tmp_path, "agent: {}\n")).agent.max_iterations == 0
    assert (
        load(write(tmp_path, "agent:\n  max_iterations: 0\n")).agent.max_iterations == 0
    )

    with pytest.raises(ConfigError, match="is not an iteration count"):
        load(write(tmp_path, "agent:\n  max_iterations: -1\n"))


def test_a_server_path_that_is_not_a_path_is_refused(tmp_path) -> None:
    """**A path is the third field of an address, and it was the unchecked one.**

    `path: mcp` — no leading slash — was accepted, and `ServerSettings.url`
    puts the address and the path together with nothing between them, so the
    endpoint became `http://127.0.0.1:8005mcp`.  That is not a URL whose port
    can be read: the first thing to read one (`runtime.normalize_url`'s
    `urlsplit(...).port`, reached from `start_lock` inside the start-up loop)
    raised `ValueError`, after some servers were already up — where every other
    bad field in this file gets one sentence and nothing starts.  `port: 0`, one
    line above, is the same refusal for the same reason.
    """
    for written in ("mcp", "mcp/route"):
        with pytest.raises(ConfigError, match="servers.context.path"):
            load(write(tmp_path, f"servers:\n  context:\n    path: {written}\n"))

    path = write(tmp_path, "servers:\n  context:\n    path: /route\n")
    assert load(path).server("context").path == "/route"
    assert load(path).server("context").url.endswith("/route"), "one address, whole"


def test_a_server_host_that_is_not_a_host_is_refused(tmp_path) -> None:
    """**A host is the first of `_server`'s three fields, and it was the last one
    still unchecked.**

    `host: 0.0.0.0/x` moves the path into the address and the port is gone;
    `example.test:80` is not an address at all.  **An IPv6 loopback is a host**,
    though — SDD §11.1 allows a loopback address, and `::1` is one — so it is
    accepted and bracketed when the URL is written.
    """
    for written in ("0.0.0.0/x", "'example.test:80'"):
        with pytest.raises(ConfigError, match=r"servers\.context\.host"):
            load(write(tmp_path, f"servers:\n  context:\n    host: {written}\n"))

    one = load(write(tmp_path, "servers:\n  context:\n    host: localhost\n"))
    assert one.server("context").host == "localhost"
    assert one.server("context").url.startswith("http://localhost:"), (
        "the address is the host and the port together"
    )

    v6 = load(write(tmp_path, "servers:\n  context:\n    host: '::1'\n"))
    assert v6.server("context").host == "::1"
    assert v6.server("context").url == "http://[::1]:24010/mcp", (
        "an IPv6 literal keeps its brackets in the URL"
    )


def test_a_non_loopback_ipv6_host_is_refused(tmp_path) -> None:
    """The address form is not the security question — loopback is."""
    with pytest.raises(ConfigError, match="is not loopback"):
        load(write(tmp_path, "servers:\n  context:\n    host: '2001:db8::1'\n"))


def test_a_server_host_is_read_without_the_padding(tmp_path) -> None:
    """**A quoted `" localhost "` passed the loopback check and built a bad URL.**

    `is_loopback_host` strips before judging, but the value was stored raw, so
    the address became `http:// localhost :24000/mcp` — a URL whose hostname
    keeps the spaces, which nothing can dial.  The field is stripped where it is
    read, so the judgement and the address are about one string.
    """
    one = load(write(tmp_path, 'servers:\n  context:\n    host: " localhost "\n'))

    assert one.server("context").host == "localhost"
    assert one.server("context").url.startswith("http://localhost:")


def test_a_server_host_beyond_loopback_is_refused(tmp_path) -> None:
    """**Loopback is the security boundary, so a bind beyond it is refused.**

    Every plugin is unauthenticated Streamable HTTP (SDD §3.2): `host: 0.0.0.0`
    reads as "make it reachable" and lets the network call `job_set`, `mcp_set`
    and `model_set` with no credential.  The whole `127.0.0.0/8` is loopback,
    not just its first address; `localhost` is the one name allowed, without a
    resolver — a boundary must not move with the hosts file.
    """
    for written in ("0.0.0.0", "192.168.1.5", "example.com"):
        with pytest.raises(ConfigError, match=r"servers\.context\.host"):
            load(write(tmp_path, f"servers:\n  context:\n    host: {written}\n"))

    for written in ("127.0.0.1", "127.0.0.2", "localhost", "LOCALHOST"):
        one = load(write(tmp_path, f"servers:\n  context:\n    host: {written}\n"))
        assert one.server("context").host == written


def test_a_value_that_is_not_a_number_is_a_config_error(tmp_path) -> None:
    """**A typo has to read like every other typo.**

    The numeric readers were a bare `int()`/`float()`, so `max_iterations: many`
    raised `ValueError` — which nothing above catches, since the whole load path
    reports `ConfigError` and the CLI's one handler is for that.  The user got a
    traceback out of the `slife2` console script instead of the one line naming
    the field.
    """
    for text, expected in [
        ("agent:\n  max_iterations: many\n", "agent.max_iterations"),
        ("tool_load:\n  threshold: lots\n", "tool_load.threshold"),
        ("tool_result:\n  bytes: lots\n", "tool_result.bytes"),
        ("servers:\n  context:\n    port: eight\n", "servers.context.port"),
        # **A value that is a number and not the setting's number is a typo
        # too.**  `int(inf)` raised `OverflowError` past every handler, and
        # `int(2.9)` truncated a count nobody wrote.
        ("agent:\n  max_iterations: .inf\n", "agent.max_iterations"),
        ("agent:\n  max_iterations: 2.9\n", "agent.max_iterations"),
        ("servers:\n  context:\n    port: true\n", "servers.context.port"),
    ]:
        with pytest.raises(ConfigError, match=expected):
            load(write(tmp_path, text))


@pytest.mark.parametrize(
    ("switch", "expected"),
    [
        ("reasoning: no", "reasoning"),
        ("compat: {store: 'false'}", "compat.store"),
    ],
)
def test_a_switch_written_as_a_yaml_1_1_word_is_refused(
    tmp_path, switch: str, expected: str
) -> None:
    """**`no` is a string under YAML 1.2, and `bool()` reads every string true.**

    `reasoning: no` turned thinking *on*, and `compat: {store: 'false'}` asked
    the Responses API to retain a response the operator had tried to forbid —
    a silent inversion in both cases.  `_enabled` refuses the same spelling for
    the same reason; these two fields now do too.
    """
    with pytest.raises(ConfigError, match=re.escape(expected)):
        load(
            write(
                tmp_path,
                f"""
providers:
  p:
    api: openai-responses
    base_url: https://example.test/v1
    models:
      - model: m
        context_window: 1000
        {switch}
""",
            )
        )


def test_context_selects_a_policy_by_name(tmp_path) -> None:
    """`context:` names a `context.yaml` definition; parameters are not here.

    **A key this reader does not take is refused**, not ignored: a parameter
    like `ceiling` belongs to a policy definition in `context.yaml` (beside the
    file), and a silent ignore would let a leftover key look applied while the
    definition's value ran.  A selection no definition carries is refused with
    the defined names, at load.
    """
    config = load(write(tmp_path, "context:\n  policy: dual_granularity\n"))
    assert config.context.policy == "dual_granularity"
    assert config.context_policy.name == "dual_granularity"
    assert config.context_policy.settings.ceiling == 0.8
    assert config.context_policy.settings.compact_at == 0.9

    with pytest.raises(ConfigError, match="unknown key"):
        load(write(tmp_path, "context:\n  ceiling: 0.6\n"))
    with pytest.raises(ConfigError, match="not a defined policy"):
        load(write(tmp_path, "context:\n  policy: nope\n"))
    # The compaction threshold moved into the policy definition beside the
    # rebuild's parameters; a leftover `agent.compact_at` is refused, not
    # ignored.
    with pytest.raises(ConfigError, match="unknown key.*compact_at"):
        load(write(tmp_path, "agent:\n  compact_at: 0.9\n"))


def test_an_embedding_provider_may_name_a_rerank_model(tmp_path) -> None:
    """A capability, not a switch: no `rerank_model` is a provider with none."""
    path = write(
        tmp_path,
        "embeddings:\n"
        "  providers:\n"
        "    sf:\n"
        "      base_url: https://example.invalid/v1\n"
        "      model: BAAI/bge-m3\n"
        "      api_key: k\n"
        "      rerank_model: BAAI/bge-reranker-v2-m3\n",
    )
    assert load(path).embeddings.active_provider().rerank_model == (
        "BAAI/bge-reranker-v2-m3"
    )


def test_the_window_is_one_number_for_both_sides(tmp_path) -> None:
    """A reader and the shortening it must not out-run share one setting.

    Two numbers would be two answers to "how much fits", and the failure they
    produce is a loop with this system's machinery at both ends: a tool of ours
    handing the harness's own shortening more than it shortened away, which the
    harness then shortens again.  So it is a section, and zero is refused for the
    reason `tool_load.threshold: 0` is — a window that holds nothing is not a
    configuration, it is a reader that answers nothing and a shortening that
    keeps nothing.
    """
    assert load(write(tmp_path, "")).tool_result.bytes == DEFAULT_TOOL_RESULT_BYTES
    stated = load(write(tmp_path, "tool_result:\n  bytes: 4000\n")).tool_result
    assert stated.bytes == 4000

    path = write(tmp_path, "tool_result:\n  bytes: 0\n")
    with pytest.raises(ConfigError, match="smaller than the window's own address"):
        load(path)

    # The old spelling is refused with the rename, not read as a missing key.
    with pytest.raises(ConfigError, match="tool_result.bytes"):
        load(write(tmp_path, "tool_result:\n  tokens: 8000\n"))


def test_a_window_smaller_than_its_own_address_is_refused(tmp_path) -> None:
    """**Refused where it is written, not at the turn it would ruin.**

    A window over a shortened result opens with the marker and the sentence
    that say where the whole of it is, and that address costs about 400 bytes
    for the call ids the providers emit and the home-relative path — more than
    a small budget has in total.  `dumps.window` refuses to hand back a window whose
    address it had to cut, so such a budget can only ever fail a turn; the
    config is where that is worth saying, which is the argument this section
    already makes about zero.
    """
    with pytest.raises(ConfigError, match="smaller than the window's own address"):
        load(write(tmp_path, f"tool_result:\n  bytes: {MIN_TOOL_RESULT_BYTES - 1}\n"))

    assert (
        load(
            write(tmp_path, f"tool_result:\n  bytes: {MIN_TOOL_RESULT_BYTES}\n")
        ).tool_result.bytes
        == MIN_TOOL_RESULT_BYTES
    )


def test_the_terminal_is_a_server_now(tmp_path) -> None:
    """`tui` is one of ours, addressed like every other one.

    It used to be a section of its own — an address slife2 never started — so
    this asserts the shape that replaced it: the name is in `LOCAL_SERVERS`
    (which is also what makes `servers.tui` legal to write at all), the default
    address is the port it always had, and a config can move it.
    """
    assert "tui" in slife2.libs.host.config.LOCAL_SERVERS
    assert slife2.libs.host.config.default_config().server("tui").port == 24005

    moved = load(write(tmp_path, "servers:\n  tui:\n    port: 9005\n"))
    assert moved.server("tui").url == "http://127.0.0.1:9005/mcp"


def test_a_file_with_no_providers_is_refused(tmp_path) -> None:
    """**There is no built-in provider to run on** (SDD §4.1).

    An absent section used to run DeepSeek and call api.deepseek.com — a
    machine the file never described.  Empty was always refused, and both are
    now refused for the same reason: a file that names no provider describes a
    machine with no models, and an empty section is simply more explicit about
    it.
    """
    for text in ("providers: {}\n", "# nothing here\n"):
        with pytest.raises(ConfigError, match="at least one provider"):
            load(write(tmp_path, text, required=False))


def test_a_file_with_no_embeddings_is_refused(tmp_path) -> None:
    """**There is no built-in embedder to run on** (SDD §4.1).

    Leaving the section out used to run the built-in local embedder, at an
    address the file never named and on a machine that may not serve it.  A
    store whose turns cannot be searched semantically is not a slife2 home, so
    the section is required exactly as `providers:` is.
    """
    with pytest.raises(ConfigError, match="embeddings: is required"):
        load(write(tmp_path, A_MINIMAL_PROVIDER, required=False))

    # And a section that is there but names no provider is refused for the
    # reason the code comment gives: there is no mode in which it would work.
    with pytest.raises(ConfigError, match="at least one provider"):
        load(write(tmp_path, "embeddings: {}\n", required=False))


def test_an_unknown_api_is_refused(tmp_path) -> None:
    path = write(
        tmp_path,
        "providers:\n  p:\n    api: carrier-pigeon\n    models: [{model: m, context_window: 1000}]\n",
    )
    with pytest.raises(ConfigError, match="carrier-pigeon"):
        load(path)


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("temprature: 0.5", "temprature"),
        ("input: [text, imgae]", "imgae"),
        ("compat: {thinkng: omit}", "thinkng"),
    ],
)
def test_a_model_entry_with_a_key_or_value_this_build_does_not_know_is_refused(
    tmp_path, line: str, expected: str
) -> None:
    """**The canonical object is the truth, so a typo is a load error.**

    The old parser read the keys it knew and ignored the rest: `temprature` was
    silently the default, `imgae` was a modality nothing read, and the file
    started with a model that was not the one written.  The same validation now
    serves the loader and the tools, so the typo stops at the first one.
    """
    path = write(
        tmp_path,
        f"""
providers:
  p:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - model: m
        context_window: 1000
        {line}
""",
    )
    with pytest.raises(ConfigError, match=re.escape(expected)):
        load(path)


@pytest.mark.parametrize(
    ("section", "entry", "expected"),
    [
        ("mcp", "    command: npx\n    envi: {}\n", "envi"),
        (
            "rest-api",
            "    spec: https://example.test/openapi.json\n    base_uri: x\n",
            "base_uri",
        ),
        ("cli", "    command: gh\n    instal: x\n", "instal"),
    ],
)
def test_a_tool_entry_with_a_key_this_build_does_not_know_is_refused(
    tmp_path, section: str, entry: str, expected: str
) -> None:
    """The same canonical-object rule the model entries have, over the other three."""
    path = write(tmp_path, f"{section}:\n  one:\n{entry}")
    with pytest.raises(ConfigError, match=re.escape(expected)):
        load(path)


def test_a_model_listed_twice_is_refused(tmp_path) -> None:
    """Two entries under one id are one model to every reader but the writer."""
    path = write(
        tmp_path,
        """
providers:
  p:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - {model: m, context_window: 1000}
      - {model: m, context_window: 2000}
""",
    )
    with pytest.raises(ConfigError, match="listed twice"):
        load(path)


def test_the_model_schema_names_every_backend() -> None:
    """The literal in the model module and the plugin table are one set."""
    from slife2.libs.host.model_config import API_PROTOCOLS

    assert set(API_PROTOCOLS) == set(API_BACKENDS)


def test_a_provider_without_models_is_refused(tmp_path) -> None:
    path = write(
        tmp_path, "providers:\n  p:\n    api: openai-completions\n    models: []\n"
    )
    with pytest.raises(ConfigError, match="models"):
        load(path)


def test_a_model_entry_without_a_name_is_refused(tmp_path) -> None:
    path = write(
        tmp_path,
        "providers:\n  p:\n    api: openai-completions\n    models: [{name: x}]\n",
    )
    with pytest.raises(ConfigError, match="model"):
        load(path)


# --- references --------------------------------------------------------------


def test_a_reference_is_provider_slash_model(tmp_path) -> None:
    config = load(write(tmp_path, A_PROVIDER))
    name, provider, model = config.resolve("local/big")
    assert (name, model.model) == ("local", "big")
    assert config.server(provider.api).url == config.server("openai-completions").url


def test_a_bare_provider_name_means_its_first_model(tmp_path) -> None:
    """Someone typing `--model deepseek` means the obvious thing."""
    config = load(write(tmp_path, A_PROVIDER))
    assert config.resolve("local")[2].model == "big"


def test_an_unknown_provider_names_the_known_ones(tmp_path) -> None:
    config = load(write(tmp_path, A_PROVIDER))
    with pytest.raises(ConfigError, match="local"):
        config.resolve("nope/x")


def test_an_unknown_model_names_the_known_ones(tmp_path) -> None:
    config = load(write(tmp_path, A_PROVIDER))
    with pytest.raises(ConfigError, match="big"):
        config.resolve("local/nope")


def test_the_default_can_be_a_whole_reference(tmp_path) -> None:
    config = load(write(tmp_path, A_PROVIDER))
    assert config.default == "local/small"
    assert config.resolve()[2].model == "small"


def test_the_default_falls_back_to_the_first_model(tmp_path) -> None:
    """A config that names providers but no default still has to run."""
    path = write(
        tmp_path,
        """
providers:
  p:
    api: openai-completions
    base_url: https://example.test/v1
    models:
      - model: only
        context_window: 1000
""",
    )
    assert load(path).default == "p/only"


def test_first_reference_reads_the_raw_providers_mapping() -> None:
    """The rule the loader's fallback and the agent's model tools both ask.

    A bare provider is its first model, as `Config.resolve` reads one; nothing
    at all is the first model of the first provider that has one.  One function
    over the file's own shape is what keeps those two readers from answering
    differently.
    """
    providers = {
        "empty": {"models": []},
        "local": {"models": [{"model": "big"}, {"model": "small"}]},
    }
    assert first_reference(providers) == "local/big"
    assert first_reference(providers, "local") == "local/big"
    assert first_reference(providers, "local/") == "local/big"
    assert first_reference(providers, "local/small") == "local/small"
    assert first_reference(providers, "unknown") == "unknown"
    assert first_reference({}) == ""


# --- file discovery ----------------------------------------------------------


def test_a_missing_config_is_an_error(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A home without its file is not a home.**  There is no built-in
    configuration to run on (SDD §4.1), so `find_config_path`, `load` and
    `load_cached` all refuse — and the sentence names the directory that was
    searched, because that is what the operator has to fix.
    """
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))

    for find in (find_config_path, load, load_cached):
        with pytest.raises(ConfigError) as raised:
            find()
        assert "no slife2.yaml" in str(raised.value)
        assert str(tmp_path) in str(raised.value)


def test_a_directory_named_like_the_config_is_not_an_absent_one(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A value that cannot be read is not a value that is absent**
    (SDD Appendix C): the thing is there, and it is the wrong kind of thing.
    """
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    (tmp_path / "slife2.yaml").mkdir()

    with pytest.raises(ConfigError, match="not a file"):
        load()


def test_missing_named_config_is_an_error(tmp_path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        load(tmp_path / "absent.yaml")


def test_env_var_names_the_data_directory(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One knob: point it at a folder and the config is looked for inside it."""
    write(tmp_path, A_PROVIDER)
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    assert find_config_path() == tmp_path / "slife2.yaml"
    assert "local" in load().providers


def test_explicit_path_beats_the_env_var(tmp_path, monkeypatch) -> None:
    write(tmp_path, A_PROVIDER)
    other = tmp_path / "other.yaml"
    other.write_text(
        "providers:\n"
        "  elsewhere:\n"
        "    api: openai-completions\n"
        "    base_url: https://other.test/v1\n"
        "    models: [{model: m, context_window: 1000}]\n"
        "embeddings:\n"
        "  providers:\n"
        "    local:\n"
        "      base_url: http://127.0.0.1:17347/v1\n"
        "      model: big-emb\n",
        encoding="utf-8",
    )
    monkeypatch.setenv(DATA_ENV_VAR, str(tmp_path))
    # The two files name different providers — enough to tell them apart.
    assert "local" not in load(other).providers
    assert "elsewhere" in load(other).providers


def test_malformed_yaml_is_fatal(tmp_path) -> None:
    with pytest.raises(ConfigError):
        load(write(tmp_path, "providers: [unclosed\n"))


def test_non_mapping_top_level_is_fatal(tmp_path) -> None:
    with pytest.raises(ConfigError, match="mapping"):
        load(write(tmp_path, "- one\n- two\n", required=False))


@pytest.mark.parametrize("text", ["[]\n", '""\n', "false\n", "0\n"])
def test_a_falsy_non_mapping_top_level_is_refused_too(tmp_path, text: str) -> None:
    """`load(...) or {}` read a list, a string, a boolean and a number as a
    file with no sections, so the refusal that followed blamed `providers:`
    for a file whose top level is not a mapping at all."""
    with pytest.raises(ConfigError, match="mapping at the top level"):
        load(write(tmp_path, text, required=False))


def test_an_empty_document_is_a_file_with_no_sections(tmp_path) -> None:
    """`null` and an empty file are the one falsy shape that really is empty;
    they are refused for the section they lack, not for their top level."""
    with pytest.raises(ConfigError, match="providers:"):
        load(write(tmp_path, "", required=False))


def test_partial_file_keeps_the_other_defaults(tmp_path) -> None:
    """A file that sets one thing must not blank everything else."""
    config = load(write(tmp_path, "agent:\n  max_iterations: 5\n"))
    assert config.agent.max_iterations == 5
    assert config.providers  # the provider table survived
    assert config.agent.server.port == default_config().agent.server.port


# --- secrets -----------------------------------------------------------------


def test_plaintext_passes_through() -> None:
    assert resolve_secret("sk-literal") == "sk-literal"


def test_env_var_resolves(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLIFE2_TEST_KEY", "from-env")
    assert resolve_secret("${SLIFE2_TEST_KEY}") == "from-env"


def test_the_environment_wins_over_the_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The shell is the first half of the chain; the store is the fallback.**

    ``${VAR}`` means "the environment's value, or, when the variable is unset,
    the store's".  The order *is* the precedence: a variable exported for this
    shell is the operator changing the key now, and a value ``credstore set``
    left behind is the one from before.  Swapping the two lookups would keep
    every other secret test green, so this is what makes the order a contract
    rather than an accident of how ``_replace`` was written.
    """
    import credstore

    monkeypatch.setenv("SLIFE2_TEST_KEY", "from-env")

    def consulted(key: str) -> str | None:
        raise AssertionError(f"the store was consulted for a set variable: {key}")

    monkeypatch.setattr(credstore, "get_credential", consulted)

    assert resolve_secret("${SLIFE2_TEST_KEY}") == "from-env"


def test_a_plaintext_value_never_reaches_the_store(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A literal written in the file is an answer, not a reference.**

    The chain exists for `${VAR}` references, and a plaintext value resolves
    by not being looked up at all.  Consulting the store for one would be a
    lookup nobody asked for, and it would make a config whose keys are written
    out depend on a store that holds none of them.
    """
    import credstore

    def consulted(key: str) -> str | None:
        raise AssertionError(f"the store was consulted for a literal: {key}")

    monkeypatch.setattr(credstore, "get_credential", consulted)

    assert resolve_secret("sk-literal") == "sk-literal"


def test_unset_without_default_stays_literal(monkeypatch: pytest.MonkeyPatch) -> None:
    """Leniency is the contract: the failure lands where the value is *used*."""
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    assert resolve_secret("${SLIFE2_TEST_KEY}") == "${SLIFE2_TEST_KEY}"


def test_a_keyring_that_failed_is_not_read_as_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A credential nobody could read is not a credential that is absent.**

    The lookup swallowed *every* credential-store failure into None, so a keyring
    that exists but is locked or corrupt became "not found" and the `${VAR}` text
    then travelled as the secret itself.  The declared degrade is a host with no
    backend at all; a backend that is there and refuses raises, where the secret
    is resolved.
    """
    import credstore

    def locked(key: str) -> str | None:
        raise RuntimeError("the keyring is locked")

    monkeypatch.setattr(credstore, "get_credential", locked)
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    with pytest.raises(RuntimeError, match="locked"):
        resolve_secret("${SLIFE2_TEST_KEY}")


def test_no_keyring_at_all_still_degrades_to_the_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The declared degrade survives: with no backend, credstore answers None and
    the chain steps past it to the reference (SDD Appendix C)."""
    import credstore

    monkeypatch.setattr(credstore, "get_credential", lambda key: None)
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    assert resolve_secret("${SLIFE2_TEST_KEY}") == "${SLIFE2_TEST_KEY}"


def test_a_missing_credstore_is_damage_not_an_absent_keyring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The package is a declared dependency; only its backend may be absent.**

    The lookup used to catch `ImportError` and answer None, so an installation
    missing `credstore` read as "this host has no keyring" and every `${VAR}`
    stayed a literal.  A missing declared package is a damaged installation and
    its ImportError is the resolving operation's failure (SDD Appendix C).
    """
    monkeypatch.setitem(sys.modules, "credstore", None)
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    with pytest.raises(ImportError):
        resolve_secret("${SLIFE2_TEST_KEY}")


def test_reference_embedded_in_a_larger_string(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SLIFE2_TEST_HOST", "example.test")
    assert resolve_secret("https://${SLIFE2_TEST_HOST}/v1") == "https://example.test/v1"


def test_non_string_scalars_become_strings() -> None:
    assert resolve_secret(12345) == "12345"


def test_braces_that_are_not_references_are_untouched() -> None:
    assert resolve_secret("use ${1+1} here") == "use ${1+1} here"


def test_api_key_is_resolved_lazily(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The raw reference is what the config holds; the key is read on demand.

    This is what keeps the TUI process — which never needs a provider key —
    from opening the OS keyring at startup.
    """
    monkeypatch.setenv("SLIFE2_TEST_KEY", "resolved-later")
    provider = load(write(tmp_path, A_PROVIDER)).provider("local")
    assert provider.api_key_ref == "${SLIFE2_TEST_KEY}"
    assert provider.api_key == "resolved-later"


# --- the tool sections --------------------------------------------------------
#
# `mcp:` is other people's MCP servers and `rest-api:` is other people's REST
# APIs, and the second is expanded into the first at load time — so what these
# are about is the expansion, and the refusals that keep an ambiguous entry from
# becoming a silent precedence rule.

MCP = """
mcp:
  filesystem:
    command: npx
    args: [-y, server-filesystem, .]
    description: Files on disk.
  serper:
    command: npx
    args: [-y, serper]
    env:
      SERPER_API_KEY: ${SLIFE2_TEST_KEY}
  arxiv:
    url: https://example.test/mcp
    headers:
      Authorization: Bearer ${SLIFE2_TEST_KEY}
  off:
    command: npx
    args: [-y, slow-thing]
    enabled: false
rest-api:
  registry:
    spec: https://example.test/openapi.json
    base_url: https://api.example.test
    api_key: ${SLIFE2_TEST_KEY}
"""


def test_a_stdio_entry_is_a_command(tmp_path) -> None:
    server = load(write(tmp_path, MCP)).mcp["filesystem"]
    assert (server.transport, server.command) == ("stdio", "npx")
    assert server.args == ("-y", "server-filesystem", ".")
    assert server.description == "Files on disk."


def test_an_entry_with_a_url_is_http(tmp_path) -> None:
    """Which field is set *is* the transport; there is no separate switch."""
    server = load(write(tmp_path, MCP)).mcp["arxiv"]
    assert server.transport == "http"
    assert server.url == "https://example.test/mcp"


NETWORKS = """
subagent:
  broker: {host: localhost, port: 1883}
peer_agent:
  provider: mosquitto
"""


def test_the_broker_provider_key_is_a_constraint_not_a_setting(tmp_path) -> None:
    """**`provider:` validates and is not stored.**

    `mosquitto` is the only broker this build speaks, so the name has nothing to
    select: a stored field would be a value no reader could use (and the
    installer's old comparison was against its only possible value).
    """
    config = load(write(tmp_path, NETWORKS))
    assert config.peer_agent.configured is True
    assert not hasattr(config.peer_agent, "provider")


def test_an_unknown_broker_provider_is_refused(tmp_path) -> None:
    """A name this build does not speak is a config mistake, not a quiet mesh."""
    with pytest.raises(ConfigError, match="not a broker this build speaks"):
        load(write(tmp_path, NETWORKS.replace("mosquitto", "rabbitmq")))


def test_wsl_mirrored_networking_moves_every_server_port(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows is the native side; the WSL instance is the one that moves.

    Mirrored mode makes the two loopbacks one, so a WSL stack on the server
    ports would be visible to — and silently reused by — the Windows launcher.
    The broker is shared on purpose: that is how the two stacks' agents see one
    another.  The shift is applied in the config loader, which is what makes
    every server process resolve the same addresses: a client reads its peers
    from this config, not from argv.
    """
    monkeypatch.setattr(slife2.libs.host.config, "_wsl_mirrored", lambda: True)

    config = load(write(tmp_path, NETWORKS))

    assert config.port_offset == 100
    assert config.server("agent").port == 24100
    assert config.agent.server.url == "http://127.0.0.1:24100/mcp", (
        "the window connects to the same shifted agent the launcher starts"
    )
    assert config.server("toolhub").port == 24120
    assert config.server("embeddings").port == 24104
    assert config.subagent.network.broker_port == 1883
    assert config.peer_agent.broker_port == 1883


def test_wsl_port_offset_overrides_the_default(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slife2.libs.host.config, "_wsl_mirrored", lambda: True)

    config = load(write(tmp_path, "wsl_port_offset: 250\n" + NETWORKS))

    assert config.port_offset == 250
    assert config.server("agent").port == 24250
    assert config.subagent.network.broker_port == 1883


def test_zero_wsl_port_offset_disables_the_shift(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slife2.libs.host.config, "_wsl_mirrored", lambda: True)

    config = load(write(tmp_path, "wsl_port_offset: 0\n" + NETWORKS))

    assert config.port_offset == 0
    assert config.server("agent").port == 24000
    assert config.subagent.network.broker_port == 1883


def test_the_offset_is_ignored_outside_wsl_mirrored(tmp_path) -> None:
    """The key is about WSL's shared loopback, not a general port knob."""
    config = load(write(tmp_path, "wsl_port_offset: 100\n" + NETWORKS))

    assert config.port_offset == 0
    assert config.server("agent").port == 24000
    assert config.subagent.network.broker_port == 1883


def test_the_broker_is_not_moved_by_the_offset(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The broker is the mesh's rendezvous; both stacks share it."""
    monkeypatch.setattr(slife2.libs.host.config, "_wsl_mirrored", lambda: True)

    config = load(write(tmp_path, "wsl_port_offset: 100\n" + NETWORKS))

    assert config.server("agent").port == 24100
    assert config.subagent.network.broker_port == 1883
    assert config.peer_agent.broker_port == 1883


def test_an_offset_past_the_port_range_is_refused(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(slife2.libs.host.config, "_wsl_mirrored", lambda: True)

    with pytest.raises(ConfigError, match="is not a port"):
        load(write(tmp_path, "wsl_port_offset: 70000\n" + NETWORKS))


@pytest.mark.parametrize("answer, expected", [("mirrored", True), ("nat", False)])
def test_wsl_mode_comes_from_wslinfo_when_it_answers(
    answer, expected, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The platform's own answer is used, and nothing is guessed."""
    from slife2.libs.host import config

    monkeypatch.setattr(config, "_MIRRORED", None)
    monkeypatch.setattr(config, "_WSINFO_GUESSED", False)
    monkeypatch.setattr(config, "_is_wsl", lambda: True)
    monkeypatch.setattr(
        config.subprocess,
        "run",
        lambda *a, **k: subprocess.CompletedProcess(a[0], 0, answer + "\n", ""),
    )

    assert _real_wsl_mirrored() is expected
    assert config._WSINFO_GUESSED is False


@pytest.mark.parametrize(
    "result",
    [
        None,  # cannot run at all
        subprocess.CompletedProcess([], 1, "", "boom"),  # exits non-zero
        subprocess.CompletedProcess([], 0, "", ""),  # names no mode
        subprocess.CompletedProcess([], 0, "nat later\n", ""),  # not a mode word
    ],
)
def test_a_wsl_answer_that_is_not_a_mode_is_no_answer(
    result, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A failure is not a verdict.**  None of these may read as NAT.

    The mode decides every port of the stack, and reading an unanswerable
    `wslinfo` as NAT is what lets a mirrored WSL instance collide with the
    Windows servers — so each of these falls back to the interface, reported
    through `warnings()`.
    """
    from slife2.libs.host import config

    monkeypatch.setattr(config, "_MIRRORED", None)
    monkeypatch.setattr(config, "_WSINFO_GUESSED", False)
    monkeypatch.setattr(config, "_is_wsl", lambda: True)
    monkeypatch.setattr(config, "_loopback0_interface", lambda: True)

    def run(*a, **k):
        if result is None:
            raise OSError("wslinfo is not installed")
        return result

    monkeypatch.setattr(config.subprocess, "run", run)

    assert _real_wsl_mirrored() is True, "the interface says mirrored"
    assert config._WSINFO_GUESSED is True


def test_a_missing_loopback_interface_is_not_mirrored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from slife2.libs.host import config

    real_stat = Path.stat

    def missing(self: Path, *args, **kwargs):
        if self.name == "loopback0":
            raise FileNotFoundError(self)
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", missing)

    assert config._loopback0_interface() is False


def test_a_loopback_interface_that_cannot_be_read_is_not_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**A value that cannot be read is not a value that is absent.**

    Reading an unreadable `/sys/class/net/loopback0` as "not mirrored" would
    leave a mirrored WSL instance on the Windows port set; the path is named
    as the thing to look at instead.
    """
    from slife2.libs.host import config

    real_stat = Path.stat

    def denied(self: Path, *args, **kwargs):
        if self.name == "loopback0":
            raise PermissionError("denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)

    with pytest.raises(ConfigError, match="cannot read .*loopback0"):
        config._loopback0_interface()


def test_a_tool_servers_secrets_go_through_the_same_chain(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SLIFE2_TEST_KEY", "resolved")
    config = load(write(tmp_path, MCP))
    serper = config.mcp["serper"]
    assert serper.env["SERPER_API_KEY"] == "${SLIFE2_TEST_KEY}", (
        "the load keeps the reference; the connection resolves it"
    )
    assert serper.resolved_env()["SERPER_API_KEY"] == "resolved"
    assert (
        config.mcp["arxiv"].resolved_headers()["Authorization"] == "Bearer resolved"
    ), "a header is a credential too"


def test_a_tool_servers_reference_is_not_resolved_by_the_load(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Every server loads this config; one makes the connection.

    Resolving a ``${VAR}`` at load made each server process open the credential
    store once per reference — on WSL that is a `powershell.exe` per lookup, and
    the whole stack paid it for keys only the hub uses.
    """
    caplog.set_level("WARNING")
    calls: list[str] = []
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    monkeypatch.setattr(
        slife2.libs.host.config, "_credstore_lookup", lambda key: calls.append(key)
    )

    config = load(write(tmp_path, MCP))

    assert calls == []
    assert "SERPER_API_KEY" not in config.mcp["serper"].resolved_env(), (
        "an unresolved reference is left out, so the server sees an absent key"
    )
    assert calls == ["SLIFE2_TEST_KEY"]
    assert "SERPER_API_KEY" in caplog.text, (
        "the omission is warned about rather than raised"
    )


def test_an_unresolved_header_is_left_out_the_same_way(
    tmp_path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The environment and the headers are one rule with two field names.

    `resolved_env` and `resolved_headers` had their own copies of the resolve,
    test, warn and omit loop; the header's half was untested, so a change to
    one could have sent a reference as a credential.
    """
    caplog.set_level("WARNING")
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    monkeypatch.setattr(slife2.libs.host.config, "_credstore_lookup", lambda key: None)

    headers = load(write(tmp_path, MCP)).mcp["arxiv"].resolved_headers()

    assert "Authorization" not in headers
    assert "left out of the headers" in caplog.text
    assert "SLIFE2_TEST_KEY" in caplog.text


def test_a_literal_tool_setting_is_passed_through(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only references are withheld; a literal is the operator's value."""
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    monkeypatch.setattr(slife2.libs.host.config, "_credstore_lookup", lambda key: None)
    text = (
        "mcp:\n"
        "  one:\n"
        "    command: npx\n"
        "    env:\n"
        "      MODE: fast\n"
        "      TOKEN: ${SLIFE2_TEST_KEY}\n"
    )
    server = load(write(tmp_path, text)).mcp["one"]
    assert server.resolved_env() == {"MODE": "fast"}


def test_a_tunnel_option_is_not_resolved_by_the_load(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The provider that understands an option is the one that pays for it."""
    calls: list[str] = []
    monkeypatch.delenv("SLIFE2_TEST_BINARY", raising=False)
    monkeypatch.setattr(
        slife2.libs.host.config, "_credstore_lookup", lambda key: calls.append(key)
    )

    section = load(
        write(
            tmp_path,
            "file-tunnel:\n  providers:\n    localhost.run:\n"
            "      binary: ${SLIFE2_TEST_BINARY}\n",
        )
    ).file_tunnel

    assert calls == []
    assert section.options_for("localhost.run")["binary"] == "${SLIFE2_TEST_BINARY}"
    assert calls == ["SLIFE2_TEST_BINARY"]


def test_an_unknown_tunnel_provider_is_a_config_error(tmp_path) -> None:
    """A tunnel publishes the machine; which provider does it is the operator's
    decision, so a name this build lacks is refused rather than swapped for the
    default."""
    with pytest.raises(ConfigError, match="file-tunnel.default.*made-up"):
        load(write(tmp_path, "file-tunnel:\n  default: made-up\n"))


def test_an_unknown_tunnel_providers_entry_is_a_config_error(tmp_path) -> None:
    """The same typo one line down: an entry nothing can construct is refused."""
    with pytest.raises(ConfigError, match="file-tunnel.providers.grok"):
        load(write(tmp_path, "file-tunnel:\n  providers:\n    grok: {}\n"))


def test_a_rest_api_is_expanded_into_the_proxy_that_serves_it(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The config layer is where a declarative entry becomes a runnable command.

    The entry becomes an ordinary stdio upstream here, so the plugin that holds
    it — `slife2-restapi-tools` — sees the same shape as one under `mcp:`, and
    the hub sees a source like any other.  Two sections and one mechanism.
    """
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    monkeypatch.setattr(slife2.libs.host.config, "_credstore_lookup", lambda key: None)
    server = load(write(tmp_path, MCP)).rest_apis["registry"]
    assert server.kind == "rest"
    assert (server.transport, server.command) == ("stdio", "uvx")
    assert server.args == ("mcp-openapi-proxy",)
    env = server.resolved_env()
    assert env["OPENAPI_SPEC_URL"] == "https://example.test/openapi.json"
    assert env["SERVER_URL_OVERRIDE"] == "https://api.example.test"
    assert "API_KEY" not in env, (
        "an unresolved reference is left out; the proxy runs without it rather "
        "than sending the reference as the key"
    )


def test_a_rest_api_may_name_its_own_proxy(tmp_path) -> None:
    """The escape hatch, for a pinned version or a private fork."""
    config = load(
        write(
            tmp_path,
            "rest-api:\n  mine:\n    command: uvx\n    args: [--from, my-proxy, run]\n",
        )
    )
    assert config.rest_apis["mine"].args == ("--from", "my-proxy", "run")


def test_a_command_entry_refuses_a_key_it_does_not_read(tmp_path) -> None:
    """**The command form has no Pydantic model to be strict for it.**

    Its environment is built by hand, so a misspelt `base_url` — here as
    `base-url` — would load cleanly and leave the proxy calling the host the
    OpenAPI document names, or no key at all, with nothing said.  The
    declarative form refuses the same typo through `load_rest_api`.
    """
    text = (
        "rest-api:\n  mine:\n    command: uvx\n    base-url: https://api.example.test\n"
    )
    with pytest.raises(ConfigError, match="unknown key.*base-url"):
        load(write(tmp_path, text))


def test_an_entry_with_no_transport_is_refused(tmp_path) -> None:
    with pytest.raises(ConfigError, match="needs `command`"):
        load(write(tmp_path, "mcp:\n  nothing:\n    args: [x]\n"))


def test_an_entry_with_two_transports_is_refused(tmp_path) -> None:
    """Not resolved by a precedence rule nobody would remember.

    Two transports in one entry is a mistake to report, not a contest to
    referee.
    """
    text = "mcp:\n  both:\n    command: uvx\n    url: https://example.test/mcp\n"
    with pytest.raises(ConfigError, match="both"):
        load(write(tmp_path, text))


@pytest.mark.parametrize(
    ("entry", "field"),
    [
        ("command: npx\n    headers: {Authorization: 'Bearer x'}", "headers"),
        ("url: https://example.test/mcp\n    args: [--x]", "args"),
        ("url: https://example.test/mcp\n    env: {A: b}", "env"),
        ("url: https://example.test/mcp\n    cwd: /tmp", "cwd"),
    ],
)
def test_a_field_of_the_other_transport_is_refused_not_silently_ignored(
    tmp_path, entry: str, field: str
) -> None:
    """**A key nobody reads is a switch nobody throws.**  The fields are scoped
    to one transport by their own descriptions, and the loader accepted them on
    the other and dropped them: a header credential the operator believed was
    sent, or a `cwd` a stdio child would have used."""
    with pytest.raises(ConfigError, match=f"must not name `{field}`"):
        load(write(tmp_path, f"mcp:\n  x:\n    {entry}\n"))


def test_a_rest_api_with_neither_spec_nor_command_is_refused(tmp_path) -> None:
    with pytest.raises(ConfigError, match="needs `spec`"):
        load(write(tmp_path, "rest-api:\n  nothing: {}\n"))


def test_a_name_in_both_sections_is_refused(tmp_path) -> None:
    """Both would become `{name}__{tool}` in the model's list, so which won
    would be invisible at every point a person could look."""
    text = (
        "mcp:\n  twice:\n    command: npx\n"
        "rest-api:\n  twice:\n    spec: https://example.test/openapi.json\n"
    )
    with pytest.raises(ConfigError, match="collide"):
        load(write(tmp_path, text))


def test_a_disabled_entry_is_configured_but_not_connected(tmp_path) -> None:
    """`enabled: false` is read here and *acted on* by the plugin that holds it.

    There is no accessor that filters them any more, and that is the point: what
    a switched-off entry means is a question for the family it was written in —
    it declares the source without rows and the hub marks it `disabled`, which is
    what keeps the row in the catalogue saying "there is a tool for this and
    somebody turned it off".
    """
    config = load(write(tmp_path, MCP))
    assert "off" in config.mcp, "still in the file, and still readable"
    assert config.mcp["off"].enabled is False


def test_the_hub_is_a_plugin_the_config_knows(tmp_path) -> None:
    assert default_config().server("toolhub").port == 24020
    with pytest.raises(ConfigError, match="not a server this system runs"):
        load(write(tmp_path, "servers:\n  nonsense: {port: 9}\n"))


# --- cli: commands already on this machine ------------------------------------
#
# The third source of tools, and the only one with no connection in it: a
# `cli:` entry names a program that is already installed.  It is a catalogue
# row and not a tool — the shell is what runs one — so what these tests hold is
# the shape the section carries.

CLI = """
cli:
  yt-dlp:
    command: yt-dlp
    description: Download video.
    install: uv pip install yt-dlp
    source:
      type: pypi
      version: 2026.1
  harness:
    command: python -m harness
    description: More than one word is one command.
  off:
    command: slow-thing
    enabled: false
"""


def test_a_cli_entry_is_a_command_and_what_it_is_for(tmp_path) -> None:
    tool = load(write(tmp_path, CLI)).cli["yt-dlp"]
    assert tool.command == "yt-dlp"
    assert tool.description == "Download video."
    assert tool.install == "uv pip install yt-dlp"


def test_a_cli_command_may_be_more_than_one_word(tmp_path) -> None:
    """A command may be `python -m mytool`; narrowing it to a single binary
    would refuse a legitimate entry."""
    assert load(write(tmp_path, CLI)).cli["harness"].command == "python -m harness"


def test_a_cli_source_is_notes_rather_than_secrets(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`${VAR}` is not resolved here, and a bare version is a string.

    Nothing reads `source`, so resolving a reference in it would invent a
    lookup the operator did not write — and a version written bare is a YAML
    float more often than anybody expects.
    """
    monkeypatch.setenv("SLIFE2_TEST_KEY", "resolved")
    text = "cli:\n  gh:\n    command: gh\n    source: {version: 1, url: '${SLIFE2_TEST_KEY}'}\n"
    source = load(write(tmp_path, text)).cli["gh"].source
    assert source == {"version": "1", "url": "${SLIFE2_TEST_KEY}"}


def test_a_cli_entry_with_no_command_is_refused(tmp_path) -> None:
    """Not a disabled entry — one that can never work, said once at load rather
    than at every call."""
    with pytest.raises(ConfigError, match="cli.nothing: needs `command`"):
        load(write(tmp_path, "cli:\n  nothing:\n    description: does nothing\n"))


def test_a_disabled_cli_entry_is_written_down_but_not_run(tmp_path) -> None:
    """The switch is the plugin's to act on, not the config's to filter.

    A switched-off entry is declared like any other and its rows carry
    `disabled`, so "somebody turned this off" is a thing a search can say rather
    than a silence — which is why there is no filtered view here.
    """
    config = load(write(tmp_path, CLI))
    assert list(config.cli) == ["yt-dlp", "harness", "off"]
    assert config.cli["off"].enabled is False
    assert config.cli["yt-dlp"].enabled is True


# --- skills: what a playbook is given -----------------------------------------
#
# A skill is a document, so this is not configuration for a process — it is the
# credential a skill's own script will need, resolved here because a daemon
# started days ago never saw the key somebody exported this morning.

SKILLS = """
skills:
  baidu-search:
    env:
      BAIDU_API_KEY: ${SLIFE2_TEST_KEY}
  quiet: {}
"""


def test_a_skills_entry_resolves_through_the_same_chain(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The loader keeps the reference; the consumer resolves it.**

    `load()` runs in every server of the stack.  Resolving here made every one
    of them pay a keyring lookup for a skill it may never use — and a locked
    keyring raised outside `load`'s catch, so every config load on the machine
    died, including `slife2 down`.  `resolved_env()` is the skills plugin's,
    called where a playbook is handed over.
    """
    monkeypatch.setenv("SLIFE2_TEST_KEY", "resolved")
    config = load(write(tmp_path, SKILLS))
    entry = config.skills["baidu-search"]
    assert entry.env["BAIDU_API_KEY"] == "${SLIFE2_TEST_KEY}"
    assert entry.resolved_env()["BAIDU_API_KEY"] == "resolved"


def test_a_skills_entry_with_nothing_to_supply_is_fine(tmp_path) -> None:
    """The ambient environment is a real answer, and a playbook that needs
    nothing is the common case."""
    config = load(write(tmp_path, SKILLS))
    assert config.skills["quiet"].env == {}


def test_a_locked_keyring_does_not_fail_a_config_load(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**The credential lookup belongs to the process that uses the value.**

    Resolving in the loader put the keyring inside `load`, outside its catch:
    a locked keyring made every config load on the machine die with a raw
    keyring traceback, including `slife2 down` — a command that reads the file
    and no skill at all.  The load now keeps the reference; the failure lands
    where the skill's value is consumed.
    """
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)

    def refuse(key: str) -> None:
        raise RuntimeError("keyring locked")

    monkeypatch.setattr(slife2.libs.host.config, "_credstore_lookup", refuse)
    config = load(write(tmp_path, SKILLS))

    with pytest.raises(RuntimeError, match="keyring locked"):
        config.skills["baidu-search"].resolved_env()


def test_an_unresolved_skill_secret_stays_a_reference(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Which is what `slife2.plugins.skills.playbooks` reads to tell "configured" from "named".

    The load does not fail — a missing key is not a config error — so the fact
    has to survive to where somebody can act on it.
    """
    monkeypatch.delenv("SLIFE2_TEST_KEY", raising=False)
    monkeypatch.setattr(slife2.libs.host.config, "_credstore_lookup", lambda key: None)
    config = load(write(tmp_path, SKILLS))
    entry = config.skills["baidu-search"]
    assert entry.resolved_env()["BAIDU_API_KEY"] == "${SLIFE2_TEST_KEY}"


def test_no_skills_section_is_no_skills(tmp_path) -> None:
    assert load(write(tmp_path, A_PROVIDER)).skills == {}
    assert default_config().skills == {}


def test_a_skills_entry_that_is_not_a_mapping_is_refused(tmp_path) -> None:
    """**A value that cannot be read is not a value that is absent.**

    `skills.<name>: just-a-name` was read as an empty, enabled entry, so the
    operator's key was dropped with nothing said and the model later ran a
    playbook that died on the credential this section exists to supply.  Every
    other entry-holding section refuses this shape through `_mapping`
    (`_cli_tools`, `_tool_server`), and this one now does too.
    """
    with pytest.raises(ConfigError, match=r"skills\.baidu-search: expected a mapping"):
        load(write(tmp_path, "skills:\n  baidu-search: just-a-name\n"))


def test_no_cli_section_is_no_cli_entries(tmp_path) -> None:
    """Absent means empty, like every other section: a config written before
    this existed still loads, and it ships with no external command at all."""
    config = load(write(tmp_path, A_PROVIDER))
    assert config.cli == {}
    assert default_config().cli == {}


# --- the switch, in all four sections that have one ---------------------------
#
# `_enabled` is one rule written once for four readers — `_tool_server`,
# `_rest_api`, `_cli_tool` and `_skills` — and the four are checked together
# because four separate tests is how four copies of one rule drift apart.  The
# answers are the three the rule has: a real `false` is off, absent is on, and
# anything else is refused.

#: section name in the file, the shortest valid entry under it, and where those
#: entries come back on `Config`.
ENTRY_SECTIONS = (
    ("mcp", "    command: npx\n", "mcp"),
    ("rest-api", "    spec: https://example.test/openapi.json\n", "rest_apis"),
    ("cli", "    command: gh\n", "cli"),
    ("skills", "    env: {A: b}\n", "skills"),
)


@pytest.mark.parametrize(("section", "entry", "attr"), ENTRY_SECTIONS)
def test_the_switch_is_a_boolean_or_it_is_refused(
    tmp_path, section: str, entry: str, attr: str
) -> None:
    """**`enabled: no` is the string `no`, and `bool("no")` is true.**

    ruamel loads YAML 1.2, where `no`, `off` and a quoted `"false"` are strings
    rather than the booleans PyYAML would have made of them — so
    `bool(raw.get("enabled", True))` turned every one of them *on*, and
    `family.py` then dialled an entry the operator had switched off at every
    start (`settings.enabled` is the whole of what decides whether a link is
    made).  Handing the string to `bool` was the bug and coercing it to `False`
    would be the same bug one spelling over: a value that cannot be read is not
    an absent one, and a switch decides whether a process is dialled, so an
    unreadable one is refused where every other unreadable field is — at load,
    naming the entry and the key.

    One case per section, because `_enabled` is one rule with four readers
    (`_tool_server`, `_rest_api`, `_cli_tool`, `_skills`) and four separate
    tests is how four copies of one rule drift apart.
    """

    def switch(text: str) -> bool:
        return getattr(load(write(tmp_path, text)), attr)["one"].enabled

    assert switch(f"{section}:\n  one:\n{entry}") is True, (
        "absent means on — the key the file never writes"
    )
    assert switch(f"{section}:\n  one:\n{entry}    enabled: false\n") is False

    # Everything a person writes when they mean off in another language or
    # another YAML draft: the word, the alias, and the quoted boolean.
    for written in ("no", "off", "'false'", "1", ""):
        text = f"{section}:\n  one:\n{entry}    enabled: {written}\n"
        with pytest.raises(ConfigError) as raised:
            load(write(tmp_path, text))
        assert f"{section}.one.enabled" in str(raised.value)
        assert "expected `true` or `false`" in str(raised.value)


# --- embeddings: which endpoint answers ---------------------------------------
#
# The table is a list of endpoints, and `default` picks one.  A name the
# file does not define is a mistake, not a vote for the first endpoint — a
# substitution there changes where every vector comes from and, with it, the
# index's recorded identity.

EMBEDDINGS_TWO = """
embeddings:
  providers:
    first:
      base_url: http://127.0.0.1:17347/v1
      model: m-one
    second:
      base_url: http://127.0.0.1:17348/v1
      model: m-two
"""


def test_an_unknown_embedding_default_is_refused_rather_than_substituted(
    tmp_path,
) -> None:
    """**A name the config does not define is not the first name it does.**

    A stale `default` used to fall back to the first provider, so vectors came
    from an endpoint nobody chose and the index's identity changed underneath
    with nothing in any file to say why.  The refusal names both the missing
    model and the ones that exist.
    """
    path = write(tmp_path, EMBEDDINGS_TWO + "  default: gone\n")
    with pytest.raises(ConfigError, match="gone") as caught:
        load(path)
    assert "first" in str(caught.value) and "second" in str(caught.value)


def test_no_embedding_default_still_takes_the_first(tmp_path) -> None:
    """The designed default, not a substitution: naming none is not naming a
    name that does not exist."""
    config = load(write(tmp_path, EMBEDDINGS_TWO))
    assert config.embeddings.active == "first"
    assert config.embeddings.active_provider().model == "m-one"


def test_a_code_built_settings_with_an_unknown_active_is_refused() -> None:
    """The same rule for a `Config` assembled in code rather than read: an
    `active` nobody defined must not quietly select `next(iter(...))`."""
    from slife2.libs.host.config import EmbeddingProviderSettings, EmbeddingsSettings

    settings = EmbeddingsSettings(
        providers={
            "one": EmbeddingProviderSettings(
                name="one", base_url="http://127.0.0.1:1/v1", model="m"
            )
        },
        active="gone",
    )
    with pytest.raises(ConfigError, match="gone"):
        settings.active_provider()


# --- media: the registered fall-through ---------------------------------------

MEDIA_STALE_DEFAULT = """
media:
  defaults:
    image: test/gone
  providers:
    test:
      api: openai-compat
      base_url: https://example.test/v1
      models:
        - model: img
          kind: image
"""


def test_a_stale_media_default_is_refused_at_load(tmp_path) -> None:
    """**A name the config does not define is not the first name it does.**

    Same rule as `embeddings.default`: a default is the operator's own
    statement, and a typo is refused where the file is — not silently replaced
    by the first model of the kind and paid for at a provider nobody named.
    """
    with pytest.raises(ConfigError, match=r"media\.defaults\.image: Unknown model"):
        load(write(tmp_path, MEDIA_STALE_DEFAULT))


def test_a_media_default_of_the_wrong_kind_is_refused_at_load(tmp_path) -> None:
    """A reference that resolves to another kind is wrong, not stale.

    The loader names the section, so the operator is looking at the line that
    has to change rather than at a provider call that cost money.
    """
    path = tmp_path / "slife2.yaml"
    path.write_text(
        A_MINIMAL_PROVIDER
        + A_MINIMAL_EMBEDDINGS
        + """
media:
  providers:
    p:
      api: openai-images
      base_url: http://127.0.0.1:1/v1
      api_key: k
      models:
        - {model: a-image, kind: image}
        - {model: a-tts, kind: tts}
  defaults:
    image: p/a-tts
""",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match=r"media\.defaults\.image: .*tts model"):
        load(path)


# --- the config as a file that can change ------------------------------------


def test_load_cached_answers_the_same_object_until_the_file_moves(tmp_path) -> None:
    """**Identity is the staleness test, and that is the whole of the mechanism.**

    A process that has to follow an edit asks "did it change" with one `is`
    comparison rather than a watcher or a version counter, and what answers it
    is the file's `mtime` and size — which `configfile` moves on every real
    write, because it swaps atomically and never writes identical bytes.
    """
    path = write(tmp_path, A_PROVIDER)

    first = load_cached(str(path))
    assert load_cached(str(path)) is first, "untouched: the very same object"
    assert first.default == "local/small"

    path.write_text(A_PROVIDER.replace("local/small", "local/big"), encoding="utf-8")
    second = load_cached(str(path))
    assert second is not first, "an edit is a new object"
    assert second.default == "local/big"


def test_load_cached_rebuilds_when_the_machine_file_changes(tmp_path) -> None:
    """**The machine file is in the staleness stamp.**

    It is optional, but an edit to an endpoint, the tunnel or the broker must
    reach the next call — otherwise a shared plugin keeps serving the old
    address until restart.
    """
    path = write(tmp_path, "agent:\n  max_iterations: 3\n")
    first = load_cached(str(path))
    assert first.subagent.network.broker_port == 1883

    machine_config_path().write_text(
        "broker: {host: 127.0.0.1, port: 2883}\n", encoding="utf-8"
    )
    second = load_cached(str(path))

    assert second is not first
    assert second.subagent.network.broker_port == 2883


def test_load_cached_keys_by_the_canonical_path(tmp_path) -> None:
    """**One file, two spellings, one cached object.**

    A symlink, a junction, a `..` or a different case reaches the same
    `slife2.yaml`, and the readers of this cache test it by identity.  Keyed by
    the spelling, one home alternating spellings would hand back a new object
    every call, which `LiveProviders` reads as an edit and answers by rebuilding
    and retiring its SDK client pool.
    """
    path = write(tmp_path, A_PROVIDER)
    alias = tmp_path / ".." / tmp_path.name / "slife2.yaml"

    first = load_cached(str(path))
    assert load_cached(str(alias)) is first, "one file, one cached object"


def test_load_cached_does_not_answer_one_file_for_another(tmp_path) -> None:
    first = write(tmp_path, A_PROVIDER)
    second = tmp_path / "elsewhere" / "slife2.yaml"
    second.parent.mkdir()
    second.write_text(A_PROVIDER.replace("local/small", "local/big"), encoding="utf-8")
    (second.parent / "context.yaml").write_text(A_MINIMAL_CONTEXT, encoding="utf-8")

    assert load_cached(str(first)).default == "local/small"
    assert load_cached(str(second)).default == "local/big"


def test_two_homes_keep_two_cached_configs(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A shared plugin reads the config of the home it is serving.**

    `find_config_path` resolves in the caller's home, so one process serving
    two data directories reads two files — and the cache has to hold both.  One
    slot would answer each home with the other's config on every alternation,
    and worse than wastefully: a reader's whole staleness test is `config is not
    self._config`, so a config that flips per call reads as a file being edited
    between turns — the provider table, its cached SDK clients and the model a
    new conversation starts on, rebuilt every time.
    """
    from slife2.libs.host.paths import in_home

    mine, theirs = tmp_path / "mine", tmp_path / "theirs"
    for root, model in ((mine, "local/small"), (theirs, "local/big")):
        root.mkdir()
        (root / "slife2.yaml").write_text(
            A_PROVIDER.replace("local/small", model), encoding="utf-8"
        )
        (root / "context.yaml").write_text(A_MINIMAL_CONTEXT, encoding="utf-8")
    monkeypatch.setenv("SLIFE2_DATA_DIR", str(mine))

    with in_home(theirs):
        assert load_cached().default == "local/big"
    assert load_cached().default == "local/small"
    with in_home(theirs):
        assert load_cached().default == "local/big"
    # ...and each home's file is still cached on its own contents, so an
    # alternation is not an edit.
    first = load_cached()
    for _ in range(3):
        with in_home(theirs):
            load_cached()
    assert load_cached() is first


def test_a_stat_failure_is_not_read_as_a_fresh_load(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """**A file that cannot be read is not a file that changed.**

    `path.stat()` failing — a permissions error, a racing delete — was caught
    and turned into an unrelated `load`, which handed a *fresh* `Config` to a
    caller whose whole staleness test is object identity: the edit it was asking
    about would look like it never happened, with nothing reported.
    """
    path = write(tmp_path, A_PROVIDER)
    monkeypatch.setattr(slife2.libs.host.config, "_latest", None)

    real_is_file = Path.is_file
    real_stat = Path.stat

    def fake_is_file(self: Path) -> bool:
        return True if self == path else real_is_file(self)

    def fake_stat(self: Path, *args, **kwargs):
        if self == path:
            raise PermissionError("denied")
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", fake_is_file)
    monkeypatch.setattr(Path, "stat", fake_stat)
    with pytest.raises(ConfigError, match="cannot read"):
        load_cached(str(path))


def test_a_named_config_that_is_not_there_is_refused(tmp_path) -> None:
    """**A caller that names a file is asking about *that* file.**

    `load_cached` used to answer a typo with the built-in config: its cache had
    a "this installation has no config at all" slot keyed on nothing but `None`,
    so `load_cached("<any path>")` returned that object while
    `load("<any path>")` raised `config file not found`.  The slot is gone —
    there is no config-less state any more — and naming a file that is not
    there is the same refusal in both readers (SDD Appendix C).
    """
    missing = tmp_path / "typo.yaml"
    with pytest.raises(ConfigError, match="config file not found"):
        load_cached(missing)


# --- the broker on the command line ------------------------------------------

#: A config that is on the peer network: the `peer_agent:` section is what
#: being on one means.
A_MESH = (
    A_PROVIDER
    + """
peer_agent:
  broker:
    host: localhost
    port: 1883
  org: an-org
  unit: a-unit
"""
)


def test_the_broker_flag_overrides_the_address_and_nothing_else(
    tmp_path, monkeypatch
) -> None:
    """`--a2a-broker` wins over the file it is an override of — over its address.

    Which network this is stays the section's: `org` and `unit` name the topic
    namespace, and the flag names a broker to join rather than a mesh to be on.
    """
    monkeypatch.setenv(A2A_BROKER_ENV_VAR, "broker.example:2883")
    config = load(write(tmp_path, A_MESH))

    assert config.peer_agent.address == "broker.example:2883"
    assert config.peer_agent.overridden
    assert (config.peer_agent.org, config.peer_agent.unit) == ("an-org", "a-unit")


A_MESH_AND_LOCAL = (
    A_MESH
    + """
subagent:
  broker:
    host: localhost
    port: 1884
  org: a-local-org
"""
)


def test_the_broker_flag_leaves_the_local_network_alone(tmp_path, monkeypatch) -> None:
    """**The flag names somebody else's broker, and a subagent has no business
    on one.**

    `--a2a-broker` is an override of the *remote* section only
    (`Net`/`_a2a`'s `override`), and the local network's broker is this
    machine's own and the file's to say.  When the flag reached both, the local
    mesh was dialled at the remote address under its per-maker namespace — and
    since `slife2.plugins.a2a.broker.ensure` never starts a broker that is not
    this machine's, the local one stopped being brought up at all.
    """
    monkeypatch.setenv(A2A_BROKER_ENV_VAR, "somebody-elses.example:2883")
    config = load(write(tmp_path, A_MESH_AND_LOCAL))

    assert config.peer_agent.address == "somebody-elses.example:2883"
    assert config.peer_agent.overridden
    assert config.subagent.network.address == "localhost:1884"
    assert not config.subagent.network.overridden


def test_without_the_flag_the_file_is_the_answer(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(A2A_BROKER_ENV_VAR, raising=False)
    config = load(write(tmp_path, A_MESH))

    assert config.peer_agent.address == "localhost:1883"
    assert not config.peer_agent.overridden


#: A remote section that says nothing about where to meet, and a subagent
#: network that does — the two sections' addresses differ in the *namespace* and
#: not in the machine.
A_MESH_WITHOUT_A_BROKER = (
    A_PROVIDER
    + """
peer_agent:
  org: an-org
  unit: a-unit

subagent:
  broker:
    host: 10.0.0.5
    port: 2883
"""
)


def test_a_remote_mesh_with_no_broker_meets_where_the_subagent_network_does(
    tmp_path, monkeypatch
) -> None:
    """**One machine, one broker by default, and `subagent:` is where it is said.**

    The subagent network is this machine's own, so the file has to say where it
    is; a remote mesh that names no broker meets *there* rather than at the
    built-in address, because the two networks are two namespaces on one address
    and a file made to write the same `host:port` twice could write two different
    ones by accident.  Only the address is inherited — the topic namespace stays
    each network's own, which is what keeps two subagents named `researcher`
    apart from each other and from a remote peer.
    """
    monkeypatch.delenv(A2A_BROKER_ENV_VAR, raising=False)
    config = load(write(tmp_path, A_MESH_WITHOUT_A_BROKER))

    assert config.subagent.network.address == "10.0.0.5:2883"
    assert config.peer_agent.address == "10.0.0.5:2883"
    assert (config.peer_agent.org, config.peer_agent.unit) == ("an-org", "a-unit")


def test_a_subagent_network_is_one_mesh_per_agent(tmp_path, monkeypatch) -> None:
    """**A mesh is `{org}/{unit}`, and on this side the unit is the agent's.**

    The unit is the agent's own name — which is what the file cannot be trusted
    to say: a unit that was anything but the agent's name would put two agents'
    subagents in one MQTT identity.  The org is this network's word
    (`SUBAGENT_ORG` by default) and an `org:` the file writes overrides it to
    group meshes (SDD §4.5.5), so the namespace reads the org the settings hold
    rather than a constant that ignores the override.
    """
    monkeypatch.delenv(A2A_BROKER_ENV_VAR, raising=False)
    config = load(write(tmp_path, A_MESH_AND_LOCAL))

    local = net_settings(config, LOCAL)
    # The fixture writes `org: a-local-org`, and the namespace honours it.
    assert LOCAL.namespace(local, "jack") == ("a-local-org", "jack")
    assert LOCAL.namespace(local, "jill") == ("a-local-org", "jill")
    # The org may be overridden to group meshes; the unit is the agent's, so what
    # an operator wrote there is refused rather than ignored.
    assert local.org == "a-local-org"
    with pytest.raises(ConfigError, match="not a setting"):
        load(write(tmp_path, A_MESH_AND_LOCAL + "  unit: mine\n"))
    # The remote network still reads both, from its own section.
    remote = net_settings(config, REMOTE)
    assert REMOTE.namespace(remote, "jack") == ("an-org", "a-unit")


def test_the_default_org_says_which_network_it_is(tmp_path, monkeypatch) -> None:
    """Left out, the org is `subagent` and not `default`.

    `default` is what the remote section says when a file does not bother, so a
    subagent network left at it would be the *same* mesh the moment an agent's
    name matched a peer's unit — the two networks are allowed to share one
    broker, and this word is the whole of what keeps their meshes apart.
    """
    monkeypatch.delenv(A2A_BROKER_ENV_VAR, raising=False)
    config = load(
        write(
            tmp_path,
            A_PROVIDER
            + """
subagent:
  broker:
    host: localhost
    port: 1884
""",
        )
    )

    assert net_settings(config, LOCAL).org == "subagent"
    assert LOCAL.namespace(net_settings(config, LOCAL), "jack") == (
        "subagent",
        "jack",
    )


def test_a_broker_the_remote_section_names_is_its_own(tmp_path, monkeypatch) -> None:
    """The subagent network's address is a *default*, not a rule.

    Two networks may meet at two addresses — a team broker for the remote peers
    and this machine's own for its subagents (`subagent:` says pointing it
    elsewhere is supported rather than encouraged) — and the file that names the
    remote one keeps it.
    """
    monkeypatch.delenv(A2A_BROKER_ENV_VAR, raising=False)
    config = load(write(tmp_path, A_MESH_AND_LOCAL))

    assert config.peer_agent.address == "localhost:1883"
    assert config.subagent.network.address == "localhost:1884"


def test_the_broker_flag_cannot_turn_the_mesh_on(tmp_path, monkeypatch) -> None:
    """The section's presence is the switch, and the flag is not a second one.

    A machine with no `peer_agent:` is a machine that is not on that network —
    that is the design's whole off switch (`A2ASettings`).  The *loader* leaves
    the flag alone for such a file: the environment variable is process-wide,
    and a shared daemon loads other homes' configs, so raising here refused a
    file the flag does not describe.  The command that owns the flag refuses it
    against its own config (`slife2.main`), which is the file the operator asked
    about.
    """
    monkeypatch.setenv(A2A_BROKER_ENV_VAR, "broker.example:2883")

    loaded = load(write(tmp_path, A_PROVIDER))

    assert loaded.peer_agent.configured is False
    assert loaded.peer_agent.overridden is False


@pytest.mark.parametrize(
    "written",
    ["nonsense", "host:notaport", ":1883", "host:0", "host:70000"],
)
def test_a_broker_address_that_is_not_one_is_refused(
    tmp_path, monkeypatch, written: str
) -> None:
    """Refused where it is written, naming the flag — not dialled and found out.

    A port the operating system cannot have is a config mistake, and the failure
    it would otherwise produce is a connect that hangs and says nothing.
    """
    monkeypatch.setenv(A2A_BROKER_ENV_VAR, written)

    with pytest.raises(ConfigError, match="a2a-broker"):
        load(write(tmp_path, A_MESH))


def test_a_broker_port_in_the_file_is_refused_like_the_one_on_the_flag(
    tmp_path, monkeypatch
) -> None:
    """**`--a2a-broker host:0` was refused and `broker: {port: 0}` was not.**

    The flag's port goes through `broker_address`, which insists on 1-65535, and
    the section the flag is an override *of* is written in the same shape — but
    its `port:` was read straight through, so `port: 0` loaded and the mesh
    dialled `localhost:0` at every start.  That is a port no process can hold
    (nothing binds this end of a broker connection), so the dial hangs until its
    timeout instead of failing on the line that named it — the same failure the
    flag's own refusal exists to prevent.  Both brokers are checked: the remote
    one is its own (`peer_agent.broker`), the local one moved to the machine
    file (`broker:` there, because every home shares it).
    """
    monkeypatch.delenv(A2A_BROKER_ENV_VAR, raising=False)

    for section, where in (
        ("peer_agent", "peer_agent.broker.port"),
        ("subagent", "broker.port"),
    ):
        for written in ("0", "70000"):
            text = f"{section}:\n  broker:\n    host: localhost\n    port: {written}\n"
            with pytest.raises(ConfigError) as raised:
                load(write(tmp_path, text))
            assert where in str(raised.value)
            assert "is not a port" in str(raised.value)


def test_a_home_file_refuses_a_machine_level_section(tmp_path) -> None:
    """**The plugins are one set per machine, so their facts are the machine's.**

    `servers:`, `file-tunnel:`, `wsl_port_offset:` and the local `broker:` are
    refused in a home file by name, with the file that owns them — a home that
    wrote its own copy could only disagree with the shared plugins.
    """
    for key in ("servers", "file-tunnel", "wsl_port_offset", "broker"):
        with pytest.raises(ConfigError, match="machine-level") as refused:
            load(write(tmp_path, f"{key}: {{}}\n", machine=False))
        assert "machine.yaml" in str(refused.value)


def test_a_home_subagent_broker_is_refused(tmp_path) -> None:
    """The local broker is the machine's; `peer_agent.broker:` is not this key."""
    with pytest.raises(ConfigError, match="machine-level") as refused:
        load(
            write(
                tmp_path,
                "subagent:\n  broker: {host: localhost, port: 1883}\n",
                machine=False,
            )
        )
    assert "peer_agent" in str(refused.value), "the message says which key stays"


def test_the_local_broker_is_the_machines_and_the_global_one_is_the_homes(
    tmp_path,
) -> None:
    config = load(
        write(
            tmp_path,
            "subagent:\n"
            "  provider: mosquitto\n"
            "peer_agent:\n"
            "  provider: mosquitto\n"
            "  broker: {host: global.example, port: 2883}\n",
        )
    )

    # The local network is on the machine's default broker; the remote one is
    # on the address its own home named.
    assert config.subagent.network.broker_port == 1883
    assert config.peer_agent.broker_host == "global.example"
    assert config.peer_agent.broker_port == 2883


def test_the_machine_broker_reaches_both_networks(tmp_path) -> None:
    path = write(
        tmp_path,
        "subagent:\n  provider: mosquitto\npeer_agent:\n  provider: mosquitto\n",
    )
    machine_config_path().write_text(
        "broker: {host: 127.0.0.1, port: 2883}\n", encoding="utf-8"
    )

    config = load(path)

    assert config.subagent.network.broker_host == "127.0.0.1"
    assert config.subagent.network.broker_port == 2883
    assert config.peer_agent.broker_host == "127.0.0.1"
    assert config.peer_agent.broker_port == 2883


def test_an_ipv6_broker_address_is_split_from_the_right(tmp_path, monkeypatch) -> None:
    """`:1883` is the port even when the host is full of colons.

    Splitting from the left would read `::1:1883` as a host called `::1:1883`,
    which is not a host — and `::1` is one of the three addresses this machine
    answers to (`slife2.plugins.a2a.broker.LOCAL_HOSTS`).
    """
    monkeypatch.setenv(A2A_BROKER_ENV_VAR, "::1:2883")
    settings = load(write(tmp_path, A_MESH)).peer_agent

    assert settings.address == "::1:2883"
    # The URL every record, log and lock is named by must be one `urlsplit` can
    # read: an unbracketed IPv6 host made `.port` raise, so the broker could not
    # start and `status`/`down` crashed on the address `LOCAL_HOSTS` accepts.
    from slife2.libs.host.runtime import endpoint_key
    from slife2.plugins.a2a.broker import log_url

    assert log_url(settings) == "mqtt://[::1]:2883"
    assert endpoint_key(log_url(settings))


def test_a_hand_written_section_refuses_a_key_it_does_not_read(tmp_path) -> None:
    """**A key nobody reads is a switch nobody throws** (SDD §11.1).

    The hand-written sections refused unknown keys in some readers and not
    others; a misspelt `embeddings.active` silently selected the first provider
    and changed the index's vector identity with nothing said.  Every section
    now reads through one loader (`slife2.libs.host.section`), whose key list is
    the same tuple that reads the values — so this is one case per section
    rather than one implementation per section.
    """
    from slife2.libs.host.config import ConfigError, load

    base = (
        "providers:\n"
        "  local:\n"
        "    api: openai-completions\n"
        "    base_url: https://example.test/v1\n"
        "    models: [{model: big, context_window: 1000}]\n"
        "embeddings:\n"
        "  providers:\n"
        "    local:\n"
        "      base_url: http://127.0.0.1:17347/v1\n"
        "      model: big-emb\n"
    )
    cases = {
        "agent:\n  max_iteration: 5\n": "max_iterations",
        "agent-task:\n  max_runnin: 5\n": "max_running",
        "subagent:\n  max_runnin: 5\n": "max_running",
        "peer_agent:\n  brker: {}\n": "broker",
        "context:\n  polcy: dual_granularity\n": "policy",
        "tool_load:\n  threshhold: 5\n": "threshold",
        "tool_result:\n  bytse: 32768\n": "bytes",
        "media:\n  provider: {}\n": "providers",
        "file-tunnel:\n  actve: ngrok\n": "default",
        "servers:\n  agent:\n    prot: 24000\n": "port",
    }
    for extra, known in cases.items():
        with pytest.raises(ConfigError) as refused:
            load(write(tmp_path, base + extra))
        assert known in str(refused.value), (extra, str(refused.value))
    # The embeddings typo goes *into* the section the file already has — a
    # second `embeddings:` block would be a duplicate key, a different refusal.
    with pytest.raises(ConfigError) as refused:
        load(
            write(
                tmp_path,
                base.replace("embeddings:\n", "embeddings:\n  active: local\n"),
            )
        )
    assert "default" in str(refused.value)


def test_a_command_or_url_that_is_not_a_string_is_refused_not_coerced() -> None:
    """`str(["npx", "foo"])` is a program name nobody meant.

    A malformed `command:`/`url:` used to be `str()`-coerced into a row that
    loaded cleanly and failed at spawn in another process.  The canonical
    objects' `str` fields refuse a non-string; the hand-written readers do too.
    """
    from slife2.libs.host.tool_config import load_cli, load_mcp

    with pytest.raises(ValueError, match="command"):
        load_mcp({"command": ["npx", "foo"]}, where="mcp.x")
    with pytest.raises(ValueError, match="url"):
        load_mcp({"url": 8080}, where="mcp.x")
    with pytest.raises(ValueError, match="command"):
        load_cli({"command": False}, where="cli.x")
    # A scalar number in an args list is text the command line takes; a
    # container is a mistake (`read_list`'s rule).
    from slife2.libs.host.section import read_list

    assert read_list([8080, "x"], "args") == ("8080", "x")
    with pytest.raises(Exception, match="list of strings"):
        read_list([{"port": 8080}], "args")


def test_a_credential_reference_is_one_rule_across_get_and_set() -> None:
    """`to_reference` and `show_api_key` agree on what a reference is.

    A malformed `${…}` the chain could never resolve is a literal, not a
    reference: `set` refuses it, and `get` hides it (so `set(get())` keeps it
    rather than accusing the model of writing a secret).  A well-formed one
    passes both; a bare name is wrapped.
    """
    from slife2.libs.host.model_config import (
        API_KEY_REFUSAL,
        show_api_key,
        to_reference,
    )

    assert to_reference("${OPENAI_API_KEY}") == "${OPENAI_API_KEY}"
    assert to_reference("OPENAI_API_KEY") == "${OPENAI_API_KEY}"
    assert to_reference("") == ""
    assert show_api_key("${OPENAI_API_KEY}") == "${OPENAI_API_KEY}"
    assert show_api_key("${MY-KEY}") == "", "a malformed reference is a literal"
    assert show_api_key("sk-literal") == ""
    for bad in ("${MY-KEY}", "${}", "sk-literal", "${FOO}bar"):
        with pytest.raises(ValueError) as refused:
            to_reference(bad)
        assert str(refused.value) == API_KEY_REFUSAL


def test_the_prompt_budget_reserves_the_completion_request() -> None:
    """**A provider counts prompt + requested completion against one window.**

    The 2026-11 live failure: a 772k-token selection was sized against the full
    1M window, the request then carried a 384k `max_tokens`, and DeepSeek
    answered 400 (`1,182,471 > 1,048,576`).  The prompt budget is the window
    minus that reservation, and it is the number every context budget and
    percentage is measured against.
    """
    assert (
        ModelSettings(
            model="m", context_window=1_000_000, max_tokens=384_000
        ).prompt_window
        == 616_000
    )
    assert ModelSettings(model="m", context_window=1000).prompt_window == 1000
    assert (
        ModelSettings(model="m", context_window=100, max_tokens=200).prompt_window == 0
    ), "a completion wider than the window leaves no prompt space"
    assert ModelSettings(model="m").prompt_window == 0


def test_status_warnings_name_a_bad_log_level_and_a_wsl_guess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """**The two configuration degrades that have no log line of their own.**

    A guessed WSL networking mode moves every port of the stack; a
    `SLIFE2_LOG_LEVEL` this build cannot read loses the detail the operator
    asked for.  Both are reported by `warnings()`, which `slife2 status`
    prints, rather than being left in a daemon's log.
    """
    from slife2.libs.host import config

    monkeypatch.setattr(config, "_WSINFO_GUESSED", True)
    monkeypatch.setenv("SLIFE2_LOG_LEVEL", "loud")

    found = config.warnings()
    assert any("WSL networking mode" in one for one in found)
    assert any("SLIFE2_LOG_LEVEL" in one and "loud" in one for one in found)

    monkeypatch.setenv("SLIFE2_LOG_LEVEL", "DEBUG")
    assert not any("SLIFE2_LOG_LEVEL" in one for one in config.warnings())

    monkeypatch.delenv("SLIFE2_LOG_LEVEL")
    monkeypatch.setattr(config, "_WSINFO_GUESSED", False)
    assert config.warnings() == []


# --- the organization model ---------------------------------------------------

A_ORGANIZATION = """
organization:
  profiles:
    acme:
      mesh: {org: acme, unit: ops}
      posts:
        finance:
          description: the finance post
          principal: ceo
          approvals:
            default: human
            expense: machine
"""


def test_an_organization_profile_is_a_catalog_of_posts(tmp_path) -> None:
    """A profile names posts; an agent takes one by `--post post.profile`."""
    config = load(write(tmp_path, A_ORGANIZATION))

    assert set(config.organization.profiles) == {"acme"}
    # The mesh is the profile's own fact; the file's `peer_agent:` stays the
    # rendezvous and the base namespace.
    assert (config.peer_agent.org, config.peer_agent.unit) == ("default", "default")
    assert (
        config.organization.profiles["acme"].mesh.org,
        config.organization.profiles["acme"].mesh.unit,
    ) == ("acme", "ops")

    post = post_for(config, "finance", "acme")
    assert post is not None
    assert post.description == "the finance post"
    assert post.principal == "ceo"
    assert post.level("expense") == APPROVAL_MACHINE
    # A class nobody wrote is not a grant to a machine.
    assert post.level("payment") == APPROVAL_HUMAN
    assert post.level("anything") == APPROVAL_HUMAN
    # A post is looked up in the profile the run took; there is no default.
    assert post_for(config, "finance", "other") is None
    assert post_for(config, "finance") is None


def test_no_organization_section_means_no_posts(tmp_path) -> None:
    config = load(write(tmp_path, ""))

    assert config.organization.profiles == {}
    assert post_for(config, "finance", "acme") is None
    # No post is classic, and classic is never refused.
    assert post_refusal(config, "", "") is None


def test_a_run_without_a_post_is_classic(tmp_path) -> None:
    """**`--post` is the opt-in.**  The section alone does not make a run an
    organization run; the run's claim does."""
    config = load(write(tmp_path, A_ORGANIZATION))

    assert post_refusal(config, "", "") is None
    assert post_for(config, "", "") is None


def test_a_taken_post_must_exist_and_names_the_ones_that_do(tmp_path) -> None:
    config = load(write(tmp_path, A_ORGANIZATION))

    assert post_refusal(config, "finance", "acme") is None
    refusal = post_refusal(config, "janitor", "acme")
    assert refusal is not None
    assert "janitor" in refusal
    assert "finance" in refusal


def test_a_post_refusal_names_the_known_profiles(tmp_path) -> None:
    config = load(write(tmp_path, A_ORGANIZATION))

    refusal = post_refusal(config, "finance", "does-not-exist")
    assert refusal is not None
    assert "does-not-exist" in refusal
    assert "acme" in refusal


def test_a_bare_post_needs_one_profile_or_its_name(tmp_path) -> None:
    one = load(write(tmp_path, A_ORGANIZATION))
    assert post_refusal(one, "finance", "") is None

    two = load(
        write(
            tmp_path,
            """
organization:
  profiles:
    a: {posts: {x: {description: x}}}
    b: {posts: {y: {description: y}}}
""",
        )
    )
    refusal = post_refusal(two, "x", "")
    assert refusal is not None
    assert "x.PROFILE" in refusal
    assert "a, b" in refusal


def test_an_active_key_is_gone_and_says_how_to_choose(tmp_path) -> None:
    """The migration is a command line, and the refusal says which one."""
    with pytest.raises(ConfigError, match="organization.active"):
        load(
            write(
                tmp_path,
                """
organization:
  active: acme
  profiles:
    acme: {posts: {finance: {description: x}}}
""",
            )
        )


def test_a_legacy_classic_profile_has_no_posts(tmp_path) -> None:
    with pytest.raises(ConfigError, match="classic profile has no posts"):
        load(
            write(
                tmp_path,
                """
organization:
  profiles:
    personal:
      mode: classic
      posts: {finance: {description: x}}
""",
            )
        )

    config = load(
        write(
            tmp_path,
            """
organization:
  profiles:
    personal: {mode: classic}
""",
        )
    )
    refusal = post_refusal(config, "finance", "personal")
    assert refusal is not None
    assert "classic" in refusal


def test_a_classic_profile_refuses_a_mesh_override(tmp_path) -> None:
    with pytest.raises(ConfigError, match="classic profile has no mesh"):
        load(
            write(
                tmp_path,
                """
organization:
  profiles:
    personal:
      mode: classic
      mesh: {org: personal, unit: me}
""",
            )
        )


def test_a_post_needs_a_description(tmp_path) -> None:
    with pytest.raises(ConfigError, match="needs a description"):
        load(
            write(
                tmp_path,
                """
organization:
  profiles:
    acme:
      posts:
        finance: {principal: ceo}
""",
            )
        )


def test_a_profile_and_a_post_are_names_that_can_be_written(tmp_path) -> None:
    """**A name has to work where it is used.**

    A post is what `_approve` names, and a profile is the half after the last
    dot of `--post post.profile`.  A name outside those alphabets is refused at
    load rather than becoming a role no approval — or no command — can address.
    """
    with pytest.raises(ConfigError, match="not a profile name"):
        load(
            write(
                tmp_path,
                """
organization:
  profiles:
    dev.eu: {posts: {finance: {description: x}}}
""",
            )
        )
    with pytest.raises(ConfigError, match="not a post name"):
        load(
            write(
                tmp_path,
                """
organization:
  profiles:
    dev: {posts: {"finance team": {description: x}}}
""",
            )
        )


def test_an_approval_level_is_machine_or_human(tmp_path) -> None:
    with pytest.raises(ConfigError, match="not machine or human"):
        load(
            write(
                tmp_path,
                """
organization:
  profiles:
    acme:
      posts:
        finance:
          description: x
          approvals: {payment: robot}
""",
            )
        )


def test_a_post_with_no_approvals_needs_a_person_for_every_class(tmp_path) -> None:
    config = load(
        write(
            tmp_path,
            """
organization:
  profiles:
    acme:
      posts:
        finance: {description: x}
""",
        )
    )
    post = post_for(config, "finance", "acme")
    assert post is not None
    assert post.level("payment") == APPROVAL_HUMAN


def test_an_empty_approvals_map_is_a_policy_not_a_level(tmp_path) -> None:
    config = load(
        write(
            tmp_path,
            """
organization:
  profiles:
    acme:
      posts:
        finance:
          description: x
          approvals: {default: machine, payment: human}
""",
        )
    )
    post = post_for(config, "finance", "acme")
    assert post is not None
    assert post.level("expense") == APPROVAL_MACHINE
    assert post.level("payment") == APPROVAL_HUMAN


def test_an_organization_entry_refuses_an_unknown_key(tmp_path) -> None:
    with pytest.raises(ConfigError, match="unknown key"):
        load(
            write(
                tmp_path,
                """
organization:
  profiles:
    acme:
      post: {finance: {description: x}}
""",
            )
        )


def test_a_profile_mesh_is_the_profiles_own(tmp_path) -> None:
    config = load(
        write(
            tmp_path,
            """
peer_agent:
  org: default-org
  unit: default-unit
organization:
  profiles:
    acme:
      mesh: {org: acme}
""",
        )
    )
    # **The loader does not choose a profile, so it cannot apply one's mesh.**
    # The peer plugin reads the claim and moves that member (`settings_for`).
    assert (config.peer_agent.org, config.peer_agent.unit) == (
        "default-org",
        "default-unit",
    )
    assert config.organization.profiles["acme"].mesh.org == "acme"


# --- the domain's organization document --------------------------------------

A_DEV_DOCUMENT = {
    "dev": {
        "mesh": {"org": "acme-ops", "unit": "eng"},
        "posts": {
            "finance": {
                "description": "the finance post",
                "principal": "ceo",
                "approvals": {"default": "human", "expense": "machine"},
            }
        },
    }
}


def publish_document(profiles=A_DEV_DOCUMENT, *, publisher="/admin/home") -> None:
    """Put *profiles* where the peer plugin's subscription would leave them."""
    organization_doc.write_cache(
        "localhost",
        1883,
        "acme",
        "eng",
        organization_doc.encode(profiles, publisher),
    )


def test_the_document_cache_is_one_per_domain_not_one_per_namespace() -> None:
    """**The broker is half the domain.**  `peer_agent:` is a home's section,
    so two homes on one machine may meet in the same `{org}/{unit}` on two
    brokers; a document from one is not the other's."""
    organization_doc.write_cache(
        "one.test", 1883, "acme", "eng", organization_doc.encode(A_DEV_DOCUMENT, "/x")
    )
    assert organization_doc.read_cache("one.test", 1883, "acme", "eng") is not None
    assert organization_doc.read_cache("two.test", 1883, "acme", "eng") is None


def test_a_broker_sourced_organization_reads_the_domains_document(tmp_path) -> None:
    """**The document is found at `peer_agent:`; the profile is the run's.**

    A consumer has no profiles until it reads the document, so the pair that
    locates it cannot be a profile's `mesh:` — that is inside the document.
    `peer_agent:` is the rendezvous; the taken profile's `mesh:` still names
    where that member's mesh actually meets.
    """
    publish_document()
    config = load(
        write(
            tmp_path,
            """
peer_agent: {org: acme, unit: eng}
organization:
  source: broker
""",
        )
    )

    assert config.organization.source == "broker"
    assert config.organization.document_publisher == "/admin/home"
    assert (
        config.organization.document_org,
        config.organization.document_unit,
    ) == ("acme", "eng")
    post = post_for(config, "finance", "dev")
    assert post is not None and post.description == "the finance post"
    assert post.level("expense") == APPROVAL_MACHINE
    # The document named the profile's mesh; the base pair did not move.
    assert config.organization.profiles["dev"].mesh.org == "acme-ops"
    assert (config.peer_agent.org, config.peer_agent.unit) == ("acme", "eng")


def test_a_broker_sourced_organization_refuses_local_profiles(tmp_path) -> None:
    with pytest.raises(ConfigError, match="source: broker"):
        load(
            write(
                tmp_path,
                """
peer_agent: {org: acme, unit: eng}
organization:
  source: broker
  profiles:
    dev: {posts: {finance: {description: x}}}
""",
            )
        )


def test_a_broker_sourced_organization_needs_a_document(tmp_path) -> None:
    with pytest.raises(ConfigError, match="no organization document is cached"):
        load(
            write(
                tmp_path,
                """
peer_agent: {org: acme, unit: eng}
organization: {source: broker}
""",
            )
        )


def test_a_broker_sourced_organization_needs_the_peer_network(tmp_path) -> None:
    with pytest.raises(ConfigError, match="needs a `peer_agent:`"):
        load(
            write(
                tmp_path,
                """
organization: {source: broker}
""",
            )
        )


def test_publishing_and_reading_the_document_are_exclusive(tmp_path) -> None:
    with pytest.raises(ConfigError, match="cannot publish the document it reads"):
        load(
            write(
                tmp_path,
                """
peer_agent: {org: acme, unit: eng}
organization:
  source: broker
  publish: true
""",
            )
        )


def test_publishing_needs_the_peer_network(tmp_path) -> None:
    with pytest.raises(ConfigError, match="needs a `peer_agent:`"):
        load(
            write(
                tmp_path,
                """
organization:
  publish: true
  profiles:
    dev: {posts: {finance: {description: x}}}
""",
            )
        )


def test_load_cached_sees_a_document_the_publisher_rewrote(tmp_path) -> None:
    """**The cache is part of the stale test**, not only the two config files.

    A reader that touched nothing must still see a profile the publisher
    rewrote, or a shared organization would need a restart to reach a home whose
    operator never edited its file.
    """
    publish_document({"dev": {"posts": {"a": {"description": "first"}}}})
    path = write(
        tmp_path,
        """
peer_agent: {org: acme, unit: eng}
organization: {source: broker}
""",
    )
    first = load_cached(path)
    assert post_for(first, "a", "dev") is not None

    publish_document({"dev": {"posts": {"b": {"description": "second"}}}})
    second = load_cached(path)

    assert second is not first
    assert post_for(second, "a", "dev") is None
    post = post_for(second, "b", "dev")
    assert post is not None and post.description == "second"


def test_the_profiles_a_publisher_writes_are_the_profiles_a_reader_gets() -> None:
    """One shape: the file's `profiles:`, the document's, and the tool's."""
    profiles = parse_organization_profiles(
        {
            "dev": {
                "mesh": {"org": "acme", "unit": "eng"},
                "posts": {
                    "finance": {
                        "description": "the finance post",
                        "principal": "ceo",
                        "approvals": {"default": "human"},
                    }
                },
            }
        }
    )
    written = organization_profiles_mapping(profiles)
    assert "mode" not in written["dev"], "the default mode is not written"
    assert parse_organization_profiles(written) == profiles
