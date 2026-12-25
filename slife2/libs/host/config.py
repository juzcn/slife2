"""slife2.yaml — one config file, read by every process and by the launcher.

The shape answers the questions a model configuration has to answer:

    providers:
      deepseek:
        api: openai-completions          # the wire protocol
        base_url: https://api.deepseek.com
        api_key: ${DEEPSEEK_API_KEY}
        models:
          - model: deepseek-flash        # the API name, and the local id
            name: DeepSeek Flash         # what to call it on screen
            reasoning: true
            input: [text, image]
            context_window: 1000000
            max_tokens: 384000
            temperature: 0.7
            top_p: 1.0

The other section worth reading here is `mcp:` — the *external* MCP servers,
which the plugin that owns the section holds a connection to:

    mcp:
      filesystem:
        command: npx                    # stdio: a process we start
        args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
      serper:
        command: npx
        args: ["-y", "serper-search-scrape-mcp-server"]
        env:
          SERPER_API_KEY: ${SERPER_API_KEY}
      arxiv:
        url: https://arxiv.mcp.brunosan.de/mcp    # http: someone else's process
        headers:
          Authorization: Bearer ${ARXIV_TOKEN}

Note the two words kept apart throughout this file: `servers:` is *our* plugins
— the ones slife2 starts, shares and stops — while `mcp:` is other people's,
which `slife2-mcp-tools` holds as a client and declares to the hub.  They are
different things with different failure rules (`slife2.plugins.toolhub.server`), and this is
the only place both are configured.

And one section for a program that is neither, because it is already here:

    cli:
      yt-dlp:
        command: yt-dlp                 # what runs
        description: Download video from 1000+ sites, subtitles and playlists.
        install: uv pip install yt-dlp  # what a person is told when it is absent

An entry names a command on this machine rather than a server to connect to:
there is no process for slife2 to start, no URL, and nothing to keep alive — so
it is not a `mcp:` entry, and nothing about it is a plugin either, because
slife2 did not write it.  What it shares with both is the thing that matters
here: **an entry is the operator's opt-in**, and this file is where the operator
says it.  That is what the `cli:` section is for.

**`slife2-cli` reads this section**, and declares one catalogue row per entry
(`cli:yt-dlp`) so that `tool_search` finds a command by what it does.  Nothing
is missing from the row for want of a runner: a command is run through the shell
the model's tool set provides, and slife2 serves no tool that executes one.  What
is settled here is where an entry is written down and what it may say.  The
other half of the same family, `skills/`, is read by `slife2-skills`, which
serves `skill_use`; where a skill's key comes from is the `skills:` section
below.

Three things are worth stating outright.

**A provider holds its own credentials; a wire protocol holds the process.**  A
server process can only hold one `base_url` and one key, so providers cannot
share one — but they do not need to have one each either, because a single
process can serve every provider that speaks the same wire format and
`stream_chat(provider=...)` says whose credentials a call uses.  So the address
is keyed by `api` in the `servers:` section, not by provider, and a key exists
only in the process that needs it.

**A model is named `provider/model`.**  That is the reference used in `default`
and on the command line, and it is unambiguous in a file where several providers
may offer a model of the same name.

**Every model parameter is optional.**  Omitted means "say nothing and let the
gateway decide", which is not the same as passing a default — slife learned that
the hard way, and the fields carry the same meaning here.

Secrets
-------
1. ``${VAR}``        -> os.environ -> credstore's OS keyring
2. anything else     -> as-is

A missing secret degrades to its literal form (``"${DEEPSEEK_API_KEY}"``),
which fails loudly at the API call where it is a readable error, rather than at
startup where it is not.  A store that is *there* and refuses — a locked
keyring — raises where the secret is resolved instead.  Resolution is also
*lazy*: the provider keeps the raw reference and only touches credstore when
`api_key` is read, so the TUI process never opens the OS keyring.  A tool
server's `env:` and `headers:` and a tunnel provider's options are lazy the
same way — a ``${VAR}`` is kept as written and resolved where the child is
started — because every server process loads this config, and a lookup at load
would be paid once per process for a credential only one of them uses.
"""

from __future__ import annotations

import argparse
import ipaddress
import logging
import os
import platform
import re
import stat as _stat
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML
from ruamel.yaml.error import YAMLError

import slife2.helpers.timeouts as _T
from slife2.helpers import loglevel
from slife2.libs.host import organization_doc
from slife2.libs.host import secrets as _secret_registry
from slife2.libs.host.model_config import (
    API_PROTOCOLS,
    ModelConfig,
    load_model,
)
from slife2.libs.host.paths import home, machine_config_path
from slife2.libs.host.section import (
    Check,
    Field,
    SectionError,
    bound,
    parse_section,
    read_int,
    read_list,
    read_mapping,
    read_number,
    read_scalar,
    read_section,
    read_switch,
    read_text,
    refuse_unknown,
)
from slife2.libs.host.tool_config import (
    load_cli,
    load_mcp,
    load_rest_api,
)

#: The one place this module warns rather than refuses.  Everything else here
#: raises a `ConfigError` at load, because a malformed section is a mistake in
#: a file a person edits.  A `file-tunnel:` naming a provider this build does
#: not have is the exception — see `_file_tunnel` — so this exists for that
#: single line, and the asymmetry is the point rather than an oversight.
logger = logging.getLogger(__name__)


class ConfigError(Exception):
    """`slife2.yaml` is missing, unreadable, or says something this build refuses.

    **A missing file is an error like any other.**  The file is the machine's
    description — which providers, which servers, which tools — and this build
    has none to substitute for it: a home without one is refused before anything
    starts, naming the path it looked in (SDD Appendix C).  A file that is there
    is judged the same way, because silently ignoring a value the operator wrote
    is the worst of the possible behaviours.
    """


#: The tool every model server answers to.  One tool for all of them, because a
#: backend is a backend whatever protocol it speaks: `api` selects the process,
#: and the request names the provider whose credentials to use.
MODEL_TOOL = "stream_chat"

#: Matches `${VAR}`.  The name is deliberately restricted to shell-safe
#: identifiers so a literal `${...}` in a prompt does not become a lookup.
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

#: The config file's name inside the data directory.
DEFAULT_CONFIG_NAME = "slife2.yaml"

#: The agent label used when `--agent` is not given.
#:
#: Not to be confused with `AGENT_SERVER_NAME` below.  This one is an *identity*
#: — it titles the window and is passed to the agent server — while that one is
#: the MCP name of the *process* that serves every agent.  They are one hyphen
#: apart, which is exactly why both say so here.
DEFAULT_AGENT = "slife2"

#: The org a subagent network's meshes are published under — **its own word
#: rather than `default`, because the two networks can meet on one broker and
#: `{org}/{unit}` is what tells them apart.**  A mesh *is* that pair
#: (`Net.namespace`), so the remote network's org — a room name, `default` in
#: every config that does not bother — would make the two one mesh the moment an
#: agent's name matched a peer's unit.  `SubagentSettings.network` reads an `org:`
#: only to override this.
SUBAGENT_ORG = "subagent"

#: The tools a network offers the model, by verb.  **Here rather than in the
#: plugin that serves them**, because one of them is also what the launcher
#: probes with (`expected_tool`), and a probe looking for a name the server does
#: not serve is a server that never starts.  `Net.tool` is the other half:
#: `peer_agent_send_message` and `subagent_send_message` are one verb and two
#: networks.
#:
#: **All of them are shared**, and what a network calls its members is its
#: `prefix` (`peer_agent_`, `subagent_`), so `list` is `peer_agent_list` on one
#: side and `subagent_list` on the other.  The model's vocabulary never borrows
#: the protocol's.
SEND_MESSAGE = "send_message"
CANCEL_TASK = "cancel_task"
LIST = "list"
BROADCAST = "broadcast"
#: **The fifth of the set.**  A task is a thing this conversation is waiting on
#: or owes an answer to, and after a restart — or after an answer that arrived
#: as a message nobody connected to the id — the only way to ask what is still
#: open was to remember.
TASK_LIST = "task_list"
#: **The two task verbs that are not sends.**  `task_response` settles a round
#: somebody sent us (completed/failed/rejected, or the interrupted states that
#: keep it open); `continue_task` resumes a task this conversation sent after
#: the peer paused it.  They are verbs rather than `message_type` values so a
#: model chooses by intent, not by a matrix of type and outcome.
TASK_RESPONSE = "task_response"
CONTINUE_TASK = "continue_task"
#: **The one private verb.**  An approval is a task whose decision is its
#: result; the `_approve` gate calls it, not the model, and it exists on the
#: remote network only.  Its variables are `plugins/a2a/approval.py`'s.
APPROVAL_REQUEST = "approval_request"

#: **The domain's tools, shaped like `model_*`'s.**  `list` and `get` read the
#: profiles and posts in force; `set` and `remove` change one post (or a whole
#: profile) and republish; `create` is the bulk replacement for a first
#: document.  They are not under `peer_agent_`: they are not peer messages, and
#: the local network has no organization.
ORGANIZATION_LIST = "organization_list"
ORGANIZATION_GET = "organization_get"
ORGANIZATION_SET = "organization_set"
ORGANIZATION_REMOVE = "organization_remove"
ORGANIZATION_CREATE = "organization_create"

#: **Taking a post is a run's act, and it may happen after the run started.**
#: `--post` binds it at launch; this tool binds it again while the conversation
#: is open (a handoff, a promotion), and the claim is what the prompt, the card
#: and the approval path read.  The local network has no posts.
TAKE_POST = "take_post"
#: The other half: **clocking off**.  It clears the claim's post and profile,
#: so the next turn's prompt is the classic one and the card advertises no role.
#: A tool of its own rather than an empty `take_post`, because the two are
#: different acts to a model choosing by intent.
LEAVE_POST = "leave_post"

#: The group-chat verbs, one family on both networks.  **The group is a named
#: roster with an owner**, and these six are the whole of what a member can do
#: with one: create/update it (`group_set`), read what this conversation knows
#: (`group_list`), read who is in it (`group_member_list` — the separate member
#: read, as in a chat app), disband it (`group_remove`, owner only), leave it
#: (`group_leave`, the caller itself), and speak in it (`group_send_message`).
#: A group's wire vocabulary is its own (`Net.group_marker` / `group_channel`),
#: not the direct-message one.
GROUP_SET = "group_set"
GROUP_LIST = "group_list"
GROUP_MEMBER_LIST = "group_member_list"
GROUP_REMOVE = "group_remove"
GROUP_LEAVE = "group_leave"
GROUP_SEND_MESSAGE = "group_send_message"


@dataclass(frozen=True)
class Net:
    """One of the two networks — everything about it that a *name* decides.

    SDD §3.5's two are different in kind: the agent↔agent one carries an agent's
    **remote** peers, the agent↔its-subagents one carries its **local** ones.  A
    record rather than prose, because each field is a name that crosses a process
    boundary and two of them have to agree: the section the plugin reads, the
    name it answers as, the tool names the model is handed, the channel a turn
    says it arrived on, and the envelope its messages open with.

    **A network with more than one kind of speaker has more than one record.**
    The remote network's members are all peers, so `REMOTE` is the whole of its
    vocabulary; the local network's members are an agent and its subagents, so
    its *speech* names come in two sets (`LOCAL` for a subagent, `LOCAL_AGENT`
    for the agent) while the section, the tools and the namespace are one.  A
    receiver picks the sender's set, and what it picks between are the channel,
    the envelope and the bubble.

    **Here rather than in the plugin**, because that is where names that cross
    boundaries already live (`A2A_SERVER_NAME`, `TUI_SERVER_NAME`): the launcher
    builds its probe out of `tool()`, the plugin builds its tools out of the
    same call, and one spelling is what keeps a probe looking for a tool the
    server actually serves.
    """

    #: The network's section — where its settings live, and the word
    #: `_NET_WORDS` files it under.  **The local network's `servers:` key too**,
    #: which is why `plugin_key` defaults to it; the remote network's address
    #: there is hyphenated while its section is not (`plugin_key`).
    key: str
    #: Where this network's settings are on `Config`, as the attributes to walk:
    #: the remote one *is* its section, and the local one is the network half of
    #: a section that also holds what a subagent costs (`SubagentSettings`).
    settings: tuple[str, ...]
    #: The model's tools are this plus a verb (`peer_agent_send_message`).
    prefix: str
    #: What a turn that arrived over this network says it came in on.
    channel: str
    #: What an inbound message's stored envelope opens with.
    marker: str
    #: What the window calls a line from this network's sender.
    bubble: str
    #: The same three words for a **group** conversation.  A group is not a
    #: third network: it carries the same members over the same mesh, and its
    #: vocabulary differs only so a receiver can tell a group message from a
    #: direct one at the first word and in the channel.  `LOCAL_AGENT` inherits
    #: these through `replace`, which is deliberate: group vocabulary is the
    #: network's, not the sender's, so a maker and its subagents both read
    #: `SubagentGroup`.
    group_channel: str
    group_marker: str
    group_bubble: str
    #: The key this network's row is filed under in `servers:` and `PLUGINS` —
    #: what the launcher starts it by and `config.server()` finds it with.
    #: **Empty means the same word as `key`**, which is the local network's
    #: case; the remote network says `peer-agent` here while the section a
    #: person writes stays `peer_agent:`, because a plugin key is hyphenated
    #: and that section is the semantic word the model's tools are named for.
    plugin_key: str = ""
    #: Whether every agent of this network meets its peers in one namespace.
    #: True for the remote network — a room somebody shares — and false for a
    #: subagent network, where the mesh is the agent's (`namespace`, which is
    #: where the rule and its argument are).
    shared_namespace: bool = True

    def __post_init__(self) -> None:
        # Frozen, so the default is resolved once here rather than left for
        # every reader to fall back on.
        if not self.plugin_key:
            object.__setattr__(self, "plugin_key", self.key)

    @property
    def server_name(self) -> str:
        """The MCP name this instance answers as — `PLUGINS`', not a second copy.

        **A property rather than a field**, and the two networks are why:
        `A2A_SERVER_NAME` is the same fact as this one for the remote network,
        and a field here plus a constant there is the pair of literals that
        drifts.  Different for the two networks because one machine runs both and
        a probe has to be able to tell them apart — which is a fact about their
        rows in `PLUGINS` like every other server's name is.
        """
        return plugin(self.plugin_key).name

    def tool(self, verb: str) -> str:
        """One of this network's tools, named: `tool(LIST)`.

        **The verb is shared and the prefix is not**, which is the whole of what
        the model is taught: `peer_agent_list` and `subagent_list` are one call
        on two networks, and neither name says what carries it.
        """
        return f"{self.prefix}{verb}"

    def namespace(self, settings: A2ASettings, agent: str) -> tuple[str, str]:
        """The `(org, unit)` one agent meets its peers in — **which is one mesh**.

        *agent* is the conversation id's first half, and it is the whole of what this
        needs to know: on either network a mesh holds that agent and the peers it
        is addressed by, so naming the mesh names the agent.

        **The remote network is the file's `{org}/{unit}`, for every agent of
        it.**  It is a room somebody shares — a team's, a machine's — so both
        segments are the operator's, and a peer finds this machine by writing the
        same two words.

        **A subagent network is one mesh per agent**, and that is what the two
        segments say here: the unit is *the agent* (which is what makes two
        agents' `researcher`s two identities rather than one MQTT client id the
        broker settles by kicking the older one), and the org is this network's
        own word.  The org is where that word lives because a **mesh is what
        `{org}/{unit}` picks out**: the two networks may meet on one broker, and
        the remote one's segments are a room name — `default`, usually — so a
        word of its own is what keeps the two meshes from being one.

        The unit is not configured on that side: it cannot be anything but the
        agent's name without merging two agents' subagents, so
        `SubagentSettings.network` refuses a `unit:`.  The org is the network's
        own word — `SUBAGENT_ORG` by default — and an `org:` the file writes
        overrides it, which is how an operator groups meshes (SDD §4.5.5).
        """
        if self.shared_namespace:
            return settings.org, settings.unit
        return settings.org, agent


#: The remote network: an agent's peers, which may be on another machine and on
#: somebody else's broker.
#:
#: **Its names split along one line: semantic above, technical below.**  What a
#: model or a person writes is *peer agents* — `peer_agent_send_message`,
#: `[PeerAgent:…]`, `peer_agent:<name>`, and the `peer_agent:` section.  What
#: carries it is A2A over MQTT, and that word stays with the *plugin*: the
#: `slife2.plugins.a2a` module, the `slife2-a2a` process, the broker, the
#: `a2a-over-mqtt` SDK, the topics on the wire.  A model that knows the protocol
#: learns a wire it cannot use; a person who writes the config needs the section
#: that turns the feature on.  It is the same line the local network draws —
#: its section (`subagent:`) and its tools never say `a2a` either, and both are
#: served by that one technical plugin.
#:
#: **Its `servers:` key is spelled the plugin way** — `peer-agent`, with the
#: hyphen every other row uses — while the section stays `peer_agent:`.  The
#: two are different words for different readers: the key is the launcher's
#: address and what a `status` line prints, and the section is what a person
#: writes and what the model's tool names are built from.  `plugin_key` is
#: where that split is recorded.
REMOTE = Net(
    key="peer_agent",
    plugin_key="peer-agent",
    settings=("peer_agent",),
    prefix="peer_agent_",
    channel="peer_agent",
    marker="[PeerAgent:",
    bubble="PeerAgent",
    group_channel="peer_agent_group",
    group_marker="[PeerAgentGroup:",
    group_bubble="PeerAgentGroup",
)

#: The local network: an agent and the subagents it made, which are directories
#: under its own — so its broker is this machine's and its members never leave.
#:
#: **One mesh per agent**, which is `Net.namespace`'s rule for this side and the
#: reason its two segments are not the file's: the unit is the agent's name, and
#: the org is `SUBAGENT_ORG`.
#:
#: **`LOCAL` is the subagent's word, and `LOCAL_AGENT` the agent's — the local
#: network is the one with two kinds of speaker.**  A message from a subagent
#: wears `[Subagent:` and `subagent:<name>`; a message from the agent that made
#: it wears `[Agent:` and `agent:<name>`.  The pair exists because the
#: *receiver* has to be able to tell them apart: a subagent's conversation can be
#: entered by its maker and by a sibling, and a model that read both as
#: `Subagent(...)` could not tell whose instruction it was answering.  Which set
#: a message wears is the sender's kind, not the network's; the section, the
#: tools, the prefix and the namespace are one.
#:
#: **The pairing with the remote network's `[PeerAgent:` is what names the
#: family**: one message and one family of messages are told apart by the first
#: word inside the bracket, which is read at a glance by a person and by the
#: screen that takes the marker off before drawing.  What the word names here is
#: the *sender* rather than the network — there are two of them on this side —
#: and the `from` inside still names which member it was.
#:
#: **And its list tool is `subagent_list`**, which is the one name here that is
#: not the shared verb under this prefix (`Net.roster`): what that roster holds
#: are subagents, so `list_agents` would name the one thing they are not — and
#: every caller of it is one, since a member asks for the same roster its maker
#: does.
LOCAL = Net(
    key="subagent",
    settings=("subagent", "network"),
    prefix="subagent_",
    channel="subagent",
    marker="[Subagent:",
    bubble="Subagent",
    group_channel="subagent_group",
    group_marker="[SubagentGroup:",
    group_bubble="SubagentGroup",
    # One mesh per agent: see `Net.namespace`.
    shared_namespace=False,
)

#: The local network as its **maker** speaks it: `agent:<name>`, `[Agent:`,
#: `Agent(name)> `.
#:
#: **The same network and its other speaker, not a third network.**  It shares
#: `LOCAL`'s key, settings, tool prefix and namespace — everything that says
#: which network this is — and changes only the three fields that say *who* sent
#: an inbound message.  A receiver chooses it with
#: `slife2.plugins.a2a.server.sender_net`, which is the one place the sender's
#: kind is decided.
#:
#: **`Agent` and not the agent's own name in the word**, for `PeerAgent`'s
#: reason one network over: the bubble and envelope are read by a model that is
#: given its own name in its system prompt, and a word that was just a name
#: would be the sender/receiver confusion the naming is there to prevent.
#: `Agent(...)` says what the sender is, and the name in the parentheses says
#: which one.
LOCAL_AGENT = replace(LOCAL, channel="agent", marker="[Agent:", bubble="Agent")

#: The remote network's section key — what a person writes in `slife2.yaml`
#: to turn the network on.  **`peer_agent` and not `a2a`**: the section is
#: named for what it configures, and the plugin that serves it is named
#: separately (`PLUGINS`, `slife2-a2a`).  Its `servers:` key is
#: `REMOTE.plugin_key` (`peer-agent`) and is a different word on purpose.
PEER_AGENT_KEY = REMOTE.key


@dataclass(frozen=True)
class Plugin:
    """One server slife2 starts: everything about it that is a fact about *it*.

    **A plugin used to be described five times over**, and this is the one place
    that replaced them.  Its MCP name was a constant here and a `SERVER_NAME`
    literal in its own module, held together by an assertion; its module, name
    and identity tool were a tuple in `slife2.libs.host.launcher`; the order it
    starts in was `LOCAL_SERVERS` here; and its port was a row of
    `default_config`'s `servers` table.  Adding a plugin meant finding all five,
    and replacing one — the thing this arrangement is for — meant finding them
    again.  Nothing about a plugin except *what it does* lives outside this
    table now, and a plugin reads its own name out of it (`SERVER_NAME`), so the
    two spellings that used to drift have one home between them.

    **Spelled out rather than read off the modules, and this is the reason it
    stays that way.**  Reading them means importing them: the TUI and the agent
    loop must not pull in a server, and the agent loop in particular must never
    reach `openai_server`.  So the module is a *string* here, exactly as
    `API_BACKENDS` was, and the process that serves a plugin is started by name.

    The five fields are what every reader needs and nothing else:

    * `key` — the plugin's key in the `servers:` table, and so the word
      `config.server(key)` answers to, `slife2 down` stops it by, and a `status`
      line prints.  Two families' keys carry a suffix the others do not
      (`skills-server`, `cli-server`) because the *catalogue source* they declare
      their rows under is `skills`/`cli`, and a source's rows must not share an
      id with the tools of the server that declares them.
    * `module` — what `python -m` runs, which is also the file: a plugin is a
      process and this is the only thing that says which.
    * `name` — the MCP name the server advertises, which is what a client proves
      it reached the server it meant with (`slife2.libs.plugin.protocol.identifies`).
    * `probe` — the tool that identifies it when it advertises no name at all.
      It has to be one the server certainly serves, and one that answers without
      anything having happened yet: a server that has just started is the state a
      probe runs in.
    * `port` — where it listens when the config's `servers:` block names none.

    **`api` is the one field that is not about the process.**  It says this
    server speaks one wire protocol rather than serving a capability of its own,
    and it is what a caller filters on: `API_BACKENDS` and `LOCAL_SERVERS` below
    are the two halves this table splits into.  A backend is started only when
    the config has a provider that speaks its protocol, because a protocol no
    provider uses has nothing to serve and starting it would be a process
    holding nobody's key.
    """

    key: str
    module: str
    name: str
    probe: str
    port: int
    api: bool = False


#: The source names the **document plugins** file their rows under — a
#: playbook's rows and a command's, and the jobs folder's code.  They live here
#: rather than in `slife2.libs.plugin.protocol` because the loader is one of
#: their readers: a hand-written `mcp:` entry under one of these names shadows a
#: document source, and the file is refused at load (`_reserved_source`).  The
#: protocol re-exports them, so no caller has two spellings.
SKILLS_SOURCE = "skills"
CLI_SOURCE = "cli"
JOB_SOURCE = "job"

#: Every server slife2 starts, in the order they are described in.
#:
#: **The order of the two halves is load-bearing.**  The model backends come
#: first, so a first turn is not a failed attempt and a retry; `openai-responses`
#: is last because it is a protocol of its own, not a flag on
#: `openai-completions` — different input shape, tool names, and events.  What
#: follows is `LOCAL_SERVERS`' order, a preference rather than a dependency: the
#: two real dependencies live in `launcher.NEEDS` — `embeddings` before
#: `context`, and every plugin the hub asks before `toolhub`.
#:
#: **There is no `db` here, and its absence is the design.**  A store has one
#: writer, and that is a property of a SQLite file, not of a server: the turns
#: are `context`'s and the catalogue is the hub's, both out of the same library.
PLUGINS: tuple[Plugin, ...] = (
    # One port per wire protocol, not per provider: a process speaks one format,
    # and `stream_chat(provider=...)` picks whose credentials.
    Plugin(
        key="openai-completions",
        module="slife2.plugins.llm.openai_server",
        name="slife2-llm-openai",
        probe=MODEL_TOOL,
        port=24001,
        api=True,
    ),
    Plugin(
        key="anthropic-messages",
        module="slife2.plugins.llm.anthropic_server",
        name="slife2-llm-anthropic",
        probe=MODEL_TOOL,
        port=24002,
        api=True,
    ),
    Plugin(
        key="openai-responses",
        module="slife2.plugins.llm.openai_responses_server",
        name="slife2-llm-openai-responses",
        probe=MODEL_TOOL,
        port=24003,
        api=True,
    ),
    # Embeddings are an OpenAI-protocol endpoint and not one of the three above,
    # so they are a process of their own: that process is built from chat
    # providers, and there is no chat provider here to attach an embedding model
    # to.  It is a plugin because it holds a key (SDD §2.4), and it identifies
    # itself by `describe`, the tool a store calls before it can build an index.
    Plugin(
        key="embeddings",
        module="slife2.plugins.llm.embeddings_server",
        name="slife2-llm-embeddings",
        probe="describe",
        port=24004,
    ),
    # A conversation's memory: the turn log, and the decision about which of its
    # turns a turn runs on.  It identifies itself by `remember`, the write
    # everything else about a conversation follows from.
    Plugin(
        key="context",
        module="slife2.plugins.context.server",
        name="slife2-context",
        probe="remember",
        port=24010,
    ),
    # The two families that are not tools but have to be findable, each owned by
    # the process that owns its config section: the playbooks in `<data>/skills/`
    # and the programs the config's `cli:` section records as installed.  They
    # are plugins all the same, because a family's rows and the tool that reads
    # them belong to the process that owns the family — and because both have
    # model-facing tools now, and a tool needs a server to be served from.  Their
    # identifying tool is what the fallback check looks for when a server reports
    # no name of its own, so it has to be one they certainly serve: `cli-server`
    # offers the model four `cli_*` tools and no more, and `list_sources` is the
    # one the hub asks it for.
    Plugin(
        key="skills-server",
        module="slife2.plugins.skills.server",
        name="slife2-skills",
        probe="skill_use",
        port=24031,
    ),
    Plugin(
        key="cli-server",
        module="slife2.plugins.cli.server",
        name="slife2-cli",
        probe="list_sources",
        port=24032,
    ),
    # Code the model writes for itself: one Python function per file in
    # `<data>/jobs/`, each exposed as a tool named `job__<name>`.  A plugin for
    # the reason the two above are — it owns a folder and serves the tools that
    # folder defines — and its identifying tool is `job_list`, which works before
    # any job exists and is the state a fresh home starts in.
    Plugin(
        key="job-server",
        module="slife2.plugins.jobs.server",
        name="slife2-jobs",
        probe="job_list",
        port=24042,
    ),
    # The two whose whole job is somebody else's servers: the `mcp:` section and
    # the `rest-api:` one.  They hold the connections and declare them to the
    # hub, which keeps the tool *set* and no link.  Neither offers the model
    # anything of its own, so each identifies itself by the tool it holds them
    # *with*.
    Plugin(
        key="mcp-tools",
        module="slife2.plugins.mcp_tools.server",
        name="slife2-mcp-tools",
        probe="list_sources",
        port=24033,
    ),
    Plugin(
        key="restapi-tools",
        module="slife2.plugins.restapi.server",
        name="slife2-restapi-tools",
        probe="list_sources",
        port=24034,
    ),
    # WeChat, and the one plugin here that is nobody's family: it declares no
    # catalogue rows and owns no entries, and what it holds is a login per agent
    # and a conversation with somebody off this machine.  It is a plugin for the
    # reason SDD §2.4's first bullet gives — it holds a credential, and a library
    # would put the token in every importer — and the only thing written down
    # about it is an address; a login is scanned rather than configured, and
    # lives inside the agent's own directory.  It identifies itself by
    # `wechat_check_status` rather than by a tool the hub asks it for, because
    # the hub asks it for nothing — and the status tool is the one that works
    # before any login exists, which is the state it starts in.
    Plugin(
        key="wechat",
        module="slife2.plugins.wechat.server",
        name="slife2-wechat",
        probe="wechat_check_status",
        port=24030,
    ),
    # The private cabinet: notes, a diary, saved files, reports, and the dumps
    # and images a turn leaves there — one cabinet per agent under
    # `<data>/agents/<agent>/cabinet/`.  It reads no config
    # section of its own — a cabinet is written by the model and by a person,
    # never configured — so what is here is its address.  It identifies itself by
    # `note_list`, which is a tool it serves before anything has been written to
    # it: the state a fresh cabinet is in.
    Plugin(
        key="cabinet",
        module="slife2.plugins.cabinet.server",
        name="slife2-cabinet",
        probe="note_list",
        port=24035,
    ),
    # Rendering, speech and transcription, behind `media:`.  A plugin for SDD §2.4's
    # test — it holds a provider's key and speaks to somebody else's endpoint —
    # and a *family* of endpoints rather than one, which is why it has a module
    # of its own.  It identifies itself by `generate_image`, the first of the
    # four capabilities and the one a config is most likely to have.
    Plugin(
        key="media",
        module="slife2.plugins.media.server",
        name="slife2-media",
        probe="generate_image",
        port=24036,
    ),
    # A public HTTPS URL for a local file, so something that cannot read this
    # machine's disk — a vision model, a chat API that takes links — can fetch
    # one anyway.  A plugin for SDD §2.4's reason: what it holds is somebody else's
    # connection (an ngrok session, an SSH forward, a cloudflared child), and it
    # is the one plugin here that serves a second HTTP route beside its MCP
    # endpoint, because the far end fetches `/share/<token>` through the tunnel.
    # Its settings are the `file-tunnel:` section; it identifies itself by
    # `expose_local_file`, the tool it exists for and the one a config is most
    # likely to have been set up to use.
    Plugin(
        key="file-tunnel",
        module="slife2.plugins.file_tunnel.server",
        name="slife2-file-tunnel",
        probe="expose_local_file",
        port=24038,
    ),
    # The terminal's own inbox: where a channel hands a message so that the
    # window showing that conversation runs it as something the person typed.
    # One process and a session per agent — the window attaches to it and holds
    # that call open, and nothing binds a port per terminal.  It has no section:
    # an address is the whole of what is written down about it, which is also why
    # it reads no config of its own.  It identifies itself by `attach` — the call
    # a window holds open for as long as it is showing a conversation, which is
    # served before any window exists and so is the state this plugin starts in.
    # The probe only looks for the name in `tools/list`, so naming a tool that
    # blocks is safe.
    Plugin(
        key="tui",
        module="slife2.plugins.tui.server",
        name="slife2-tui",
        probe="attach",
        port=24005,
    ),
    # A2UI surfaces: the catalog family and the `ui_surface`/`ui_catalog`
    # tools.  A plugin because a model-facing tool needs a server to be served
    # from, and because it owns the `a2ui:` section and the catalog document —
    # the same argument `skills-server` and `job-server` are plugins by.  It
    # holds no credential and no connection: `a2ui-core` is a library.
    # It identifies itself by `ui_catalog`, which works before any surface has
    # been asked for and is the contract the model reads first.
    Plugin(
        key="a2ui",
        module="slife2.plugins.a2ui.server",
        name="slife2-a2ui",
        probe="ui_catalog",
        port=24043,
    ),
    # The model's tools, and the only process that decides what they are.  It
    # holds no credential and no connection to anybody's server: every plugin
    # above is asked for a tool list and for the sources it holds, and the two
    # `*-tools` plugins above are the ones that reach the entries under `mcp:`
    # and `rest-api:`.  It identifies itself by `list_tools`, the call the agent
    # loop makes to find out what it may offer.
    Plugin(
        key="toolhub",
        module="slife2.plugins.toolhub.server",
        name="slife2-toolhub",
        probe="list_tools",
        port=24020,
    ),
    # The loop itself, shared by every conversation on this machine and
    # stateless: the agent name is passed in on each call.  A plugin because what
    # it holds is loops — state with a lifetime rather than a file — and it
    # identifies itself by `send_message`, the one call everything else about a
    # conversation is made of.
    Plugin(
        key="agent",
        module="slife2.plugins.agent.server",
        name="slife2-agent",
        probe="send_message",
        port=24000,
    ),
    # Background tasks: a loop of the calling agent's own, one per task, answered
    # by a message in the conversation that asked for it.  A plugin because what
    # it holds is loops — the same reason the agent server is one — and it
    # reaches three peers rather than being reached by them: the hub for a tool
    # list, a model server for the loop, and either the terminal or the agent
    # server to hand the answer over.  It reads one section of its own,
    # `agent-task:`, and only for its cap; a task's prompt and iteration count
    # are the agent's.  It identifies itself by `agent_task_list`, the one tool
    # it serves that takes no argument and needs nothing running, which is the
    # state it starts in.
    Plugin(
        key="agent-task",
        module="slife2.plugins.agent_task.server",
        name="slife2-agent-task",
        probe="agent_task_list",
        port=24037,
    ),
    # The clock: the one thing here that starts work nobody asked for at the
    # moment it starts, and the ledger of what it fired — what one agent has
    # scheduled, and every run of it, in `<agent>/schedule.db`.  A plugin because
    # what it holds is timers, and it identifies itself by `schedule_list`, which
    # takes no argument and needs nothing running — the state this plugin starts
    # in, like the task server's own probe tool and for the same reason.
    Plugin(
        key="schedule",
        module="slife2.plugins.schedule.server",
        name="slife2-schedule",
        probe="schedule_list",
        port=24039,
    ),
    # Agent-to-agent traffic over MQTT, on the published A2A-over-MQTT profile.
    # A plugin for SDD §2.4's reason — what it holds is somebody else's connection —
    # and the only one here whose *identity* is per agent: the agent name is the
    # MQTT client id, so one shared process holds one mesh per agent it serves.
    # **Its key, its section and its process name say three different layers**:
    # the key is `peer-agent`, spelled like every other row in `servers:`, while
    # `peer_agent` is the section a person writes and the word the model's tools
    # are named for (`REMOTE.plugin_key` records the split); `slife2-a2a` is the
    # technical plugin that serves it — the same one, on one port over, that
    # serves `subagent:`.
    # The section's presence is the machine's opt-in: a machine that should not
    # be on that network is a machine where nobody writes one, which is the same
    # argument the `wechat` section is absent by.  It identifies itself by
    # `peer_agent_list`, by the test that picked `schedule_list`: the tool takes
    # no argument and works before any connection exists — the state this plugin
    # starts in on a machine whose broker is not up yet, which is the state a
    # probe has to be able to name.
    Plugin(
        key=REMOTE.plugin_key,
        module="slife2.plugins.a2a.server",
        name="slife2-a2a",
        probe=REMOTE.tool(LIST),
        port=24040,
    ),
    # The **local** network: the same module, one port over, and the other half
    # of SDD §3.5's pair.  It is here rather than absent for `a2a`'s reason read
    # the other way round: a machine reaches its own subagents, and `subagent_*`
    # is a feature the config can turn on by writing the section — while the
    # *port* is nobody's decision, so it is written down with every other one.
    # A second plugin row rather than a second module because it is the same
    # protocol and the same mesh: what a subagent's traffic needs is a namespace
    # and a broker of its own (`Net`).  **Its name is its own** because identity
    # is what a probe checks: one machine runs both, and a `status` that could
    # not tell them apart would be the same as no name at all.  It identifies
    # itself by *its* list tool, which is that probe's whole test — the two
    # instances are one machine apart and a `status` line has to say which.
    Plugin(
        key=LOCAL.key,
        module="slife2.plugins.a2a.local_server",
        name="slife2-subagent",
        probe=LOCAL.tool(LIST),
        port=24041,
    ),
)

#: The table by key, which is how a name is looked up from a key.  Built once,
#: because every reader below wants it and rebuilding it per call is how a
#: `plugin()` in a loop becomes a scan.
_BY_KEY: dict[str, Plugin] = {one.key: one for one in PLUGINS}


def plugin(key: str) -> Plugin:
    """The row *key* names, or `KeyError` when there is none.

    The keys that reach here are the ones this module wrote down — a `Net`'s own
    key, a constant's own key — so an unknown one is a programming error inside
    this file rather than anything a config can cause.  It is raised as the
    `KeyError` the lookup already is rather than turned into a config refusal
    nobody can act on; a key from *outside* is checked against `Config.server`
    first, which is the one place a word somebody typed is judged.
    """
    return _BY_KEY[key]


#: The MCP names the servers in this system advertise, as `Client.server_info`
#: reports them.  A client proves it reached the server it meant by comparing
#: against these; see `slife2.libs.plugin.protocol.identifies`.
#:
#: **Views over `PLUGINS`, not a second table.**  Spelled as constants so a
#: caller that wants `AGENT_SERVER_NAME` does not have to know a registry exists,
#: and bound by each plugin module to its own `SERVER_NAME` — one spelling, not
#: two that can drift.
AGENT_SERVER_NAME = plugin("agent").name
TUI_SERVER_NAME = plugin("tui").name
CONTEXT_SERVER_NAME = plugin("context").name
MCP_TOOLS_SERVER_NAME = plugin("mcp-tools").name
RESTAPI_TOOLS_SERVER_NAME = plugin("restapi-tools").name
SKILLS_SERVER_NAME = plugin("skills-server").name
CLI_SERVER_NAME = plugin("cli-server").name
JOB_SERVER_NAME = plugin("job-server").name
TOOLHUB_SERVER_NAME = plugin("toolhub").name
EMBEDDINGS_SERVER_NAME = plugin("embeddings").name
WECHAT_SERVER_NAME = plugin("wechat").name
CABINET_SERVER_NAME = plugin("cabinet").name
MEDIA_SERVER_NAME = plugin("media").name
FILE_TUNNEL_SERVER_NAME = plugin("file-tunnel").name
AGENT_TASK_SERVER_NAME = plugin("agent-task").name
SCHEDULE_SERVER_NAME = plugin("schedule").name
A2UI_SERVER_NAME = plugin("a2ui").name
A2A_SERVER_NAME = plugin(REMOTE.plugin_key).name

#: The plugins that are not model backends, and so have a name of their own
#: rather than one derived from a wire protocol.  This is the *set* of ours, in
#: the order `Config.plugins` reads them out in, and it is derived from `PLUGINS`
#: rather than written down beside it: two lists kept in step by hand is exactly
#: what this table replaced.
LOCAL_SERVERS: tuple[str, ...] = tuple(one.key for one in PLUGINS if not one.api)

#: The wire protocols this distribution implements, and the server module that
#: speaks each.  `api` selects one; an unknown value is a typo worth reporting
#: rather than a provider that quietly never starts.  Derived from `PLUGINS`, so
#: that adding a protocol is a row and not a row and a dict entry.
API_BACKENDS: dict[str, str] = {one.key: one.module for one in PLUGINS if one.api}

#: The canonical model config names the same protocols.  It cannot import this
#: module without a cycle, so the two sets are held equal here rather than
#: trusted to be written down twice.
if set(API_PROTOCOLS) != set(API_BACKENDS):  # pragma: no cover - import-time guard
    raise RuntimeError(
        "slife2.libs.host.model_config.API_PROTOCOLS and API_BACKENDS disagree"
    )

#: The MCP name the server for each wire protocol advertises — what
#: `Client.server_info` reports, and so what a caller compares against to prove
#: it reached the server it meant rather than some other MCP server on the port.
API_SERVER_NAMES: dict[str, str] = {one.key: one.name for one in PLUGINS if one.api}


def net_settings(config: Config, net: Net) -> A2ASettings:
    """Where one network's settings are: its section, or the network half of one.

    A walk rather than a branch, because which of the two shapes a network's
    settings have is `Net.settings`' own fact and a second place to spell it is a
    second place to get it wrong.
    """
    found: Any = config
    for part in net.settings:
        found = getattr(found, part)
    assert isinstance(found, A2ASettings)
    return found


#: Where `--a2a-broker` puts the address it was given, for the servers that have
#: to read it.  An environment variable rather than an argument, which is
#: `slife2.libs.host.paths.apply_data_dir`'s mechanism and its reason: the process
#: that must end up on that broker is generally not the one that was told.
A2A_BROKER_ENV_VAR = "SLIFE2_A2A_BROKER"


def _credstore_lookup(key: str) -> str | None:
    """Look up an environment-variable name in credstore.

    The env var name *is* the credential-store key, so ``DEEPSEEK_API_KEY``
    resolves whether it was exported or stored with ``credstore set``.

    **No backend at all degrades to "not found"; a backend that failed does
    not.**  `credstore` is a declared dependency, so the *package* is always
    there in a working install; its `get_credential` answers None when this host
    has no keyring — a CI runner, a container — and that is the declared
    degrade: the chain steps past it to the reference.  A missing package is a
    damaged installation, and its `ImportError` is the resolving operation's
    failure rather than "this host has no store" (SDD Appendix C).  A keyring
    that *is* there and refused (locked, corrupt, a platform credstore does not
    support) raises instead, because reading that as "not found" turns a
    credential nobody could read into a credential that is absent, and the
    `${VAR}` text then travels as the secret itself.  The failure lands where
    the secret is resolved.

    The import is local rather than at module scope because every process loads
    this module and most never resolve a secret.
    """
    from credstore import get_credential

    return get_credential(key)


def resolve_secret(value: object) -> str:
    """Resolve one config value through the chain in the module docstring.

    Takes `object` because YAML hands back ints and bools for unquoted scalars,
    and an API key written as a bare number should become a string rather than
    an exception.

    **A missing secret degrades to its literal form.**  The reference is left
    verbatim by the substitution below, so the failure lands where the value is
    used, with its own name intact — the API call that returns a `401` naming
    nothing is the reason (SDD Appendix C).

    **A keyring backend that is absent degrades; one that failed does not.**
    With no backend `credstore` answers None and the chain steps past it to the
    reference.  A `get_credential` that raises — the backend is locked, or the
    package itself is missing from a damaged installation — is allowed out:
    reading it as "not found" would leave the `${VAR}` text to travel as the
    secret itself.  The failure lands where the secret is resolved.
    """
    if not isinstance(value, str):
        return str(value)

    def _replace(match: re.Match[str]) -> str:
        var = match.group(1)
        found = os.environ.get(var)
        if found:
            return found
        found = _credstore_lookup(var)
        if found:
            # The value came from credstore, so it is one of the secrets this
            # process protects.  An environment value is not: the operator's
            # shell is not the credential store.
            _secret_registry.register(found)
            return found
        # Unresolvable: leave the reference verbatim, so the failure surfaces
        # where the value is used with its own name intact.
        return match.group(0)

    return _ENV_PATTERN.sub(_replace, value)


class _Reference(str):
    """A ``${VAR}`` value kept as it was written until something uses it.

    A plain `str` subclass, so the settings classes that hold these stay
    ordinary mappings and a reader that prints one shows the reference rather
    than a secret.  Only :func:`resolve_deferred` turns one into a value, and
    only where the value is about to be handed to a process — which is the
    point: `load()` runs in every server of the stack, and resolving there
    would make each of them pay a credential-store lookup for a key none of
    them may use.
    """


def defer_secret(value: object) -> str:
    """Keep a ``${VAR}`` reference for the process that consumes it.

    **A reference belongs to the process that consumes it**, not to the one that
    read the file, so it is kept for :func:`resolve_deferred`.  A literal is
    not a lookup and is returned as written.
    """
    if not isinstance(value, str):
        return str(value)
    if _ENV_PATTERN.search(value):
        return _Reference(value)
    return value


def resolve_deferred(value: object) -> str:
    """What a reference kept by :func:`defer_secret` stands for.

    A literal is returned unchanged rather than run through
    :func:`resolve_secret` a second time: a stored secret is allowed to contain
    the characters a reference is spelled with, and resolving it twice would
    read it as one.
    """
    if isinstance(value, _Reference):
        return resolve_secret(str(value))
    return str(value)


def unresolved_reference(value: object) -> str:
    """The reference a secret value **still is**, or `""` when it resolved.

    **The other half of `resolve_secret`'s degrade, and the only place it is
    read.**  A value that could not be resolved is left *verbatim* by the
    function above — a `${VAR}` neither the environment nor the keyring had —
    and every caller that is about to *use* the value has to answer the same
    question about it.  Four of them answered it separately, with four different
    rules: the model servers tested `startswith("${")`, the tunnel and the
    skills reader had a regex each, and `rest-api`'s note had a third.  A rule
    that decides whether a credential is real cannot be four rules, because the
    permissive copy is the one that sends the reference to somebody else's
    server.

    Returning the *reference* rather than a boolean is what lets a caller say
    which one did not resolve, which is the whole of what a person needs to fix
    it; a `401` from the far end says nothing.
    """
    match = _ENV_PATTERN.search(str(value).strip())
    return match.group(0) if match else ""


@dataclass(frozen=True)
class ServerSettings:
    """Where one MCP server listens."""

    host: str = "127.0.0.1"
    port: int = 24000
    path: str = "/mcp"

    @property
    def url(self) -> str:
        """The streamable-HTTP endpoint, as a client should address it.

        **An IPv6 literal keeps its brackets.**  `::1` is a loopback address and
        a valid host; written bare beside a port it is `http://::1:24000/mcp`,
        whose port nothing can read.  The brackets are URL syntax, not part of
        the host, so they are added here and only here.
        """
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}{self.path}"


#: Why a non-loopback host is refused, said once so the refusal at load and the
#: refusal at the bind cannot drift apart.
LOOPBACK_BOUNDARY = (
    "every server here is unauthenticated Streamable HTTP, so a bind beyond "
    "this machine would let the network call its tools with no credential"
)


def is_loopback_host(host: str) -> bool:
    """Whether *host* keeps a listener on this machine.

    ``localhost`` by name, or a loopback address literal — the whole
    ``127.0.0.0/8``, not just its first address.  **Deliberately no resolver:**
    what a name answers depends on the hosts file and the DNS, and a security
    boundary must not move with them; the one name allowed is the conventional
    one, the same choice `slife2.plugins.a2a.broker.LOCAL_HOSTS` makes.

    Every plugin is unauthenticated Streamable HTTP (SDD §3.2), so this is the
    question "may a server bind here" — asked at load for `servers.<name>.host`
    and again at the bind for a hand-started `--host`.
    """
    if host.strip().lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def prompt_budget(context_window: int, max_tokens: int | None) -> int:
    """The tokens a request's messages may occupy: the window minus the
    completion request.

    **One arithmetic, because a second caller reads the two components off a
    wire.**  `ModelSettings.prompt_window` is the server side and the TUI's
    model picker computes the same figure from the row it is handed; a change
    here (a reserve, a different clamp) has to reach both, and a second
    subtraction would not.

    A model that states no `max_tokens` has the whole window; an entry whose
    completion request is wider than its window has none (`0`), a config
    mistake the budgets answer as "nothing fits" rather than by inventing a
    fraction.
    """
    return max(0, int(context_window) - (int(max_tokens) if max_tokens else 0))


@dataclass(frozen=True)
class ModelSettings:
    """One model a provider serves, and how to call it.

    Every generation number is optional and `None` means *omit it*, which is not
    the same as passing a sensible-looking default: several gateways reject a
    `temperature` they did not ask for, and a model that reasons natively may
    refuse a `thinking` field entirely.  Saying nothing is the safe value, so
    saying nothing is what an absent field means.  `context_window` is not a
    generation number: it is the bound the turn is measured against, and the
    config entry must state it.
    """

    #: The API's model name, and the local id — `"deepseek/deepseek-flash"` in
    #: references is built from the provider name plus this.
    model: str
    #: The model's context window, in tokens.  The config entry states it and
    #: `_model_settings` carries it over, so a conversation never runs on a
    #: model without one; zero is the absent default for a `ModelSettings` built
    #: directly by a test that never asks the window.  **A request also carries
    #: `max_tokens`, and the provider counts both against this window** —
    #: `prompt_window` is the space the prompt actually has.
    context_window: int = 0
    #: What to show a person.  Falls back to `model` when absent.
    name: str = ""
    #: The model thinks natively, so reasoning is worth asking for.
    #:
    #: On the OpenAI-compatible wire this also decides that the model's own
    #: reasoning is carried *back* to it: the turn keeps it, and
    #: `slife2.plugins.llm.openai_server` re-sends it as `reasoning_content`, which the
    #: DeepSeek reasoners require on every assistant message once thinking has
    #: been asked for.  The two belong together — a model that thinks is the
    #: model whose endpoint knows the field's name.  Nothing
    #: depends on it otherwise: this is a fact about the model, not a switch.
    reasoning: bool = False
    #: Modalities accepted.  This is the config that says whether a model can
    #: read an image, and the agent server refuses an attachment against a model
    #: whose `input` does not list `image` — silently dropping one is worse than
    #: saying the model cannot read it.  The check is `attach_image`'s, in
    #: `slife2.plugins.agent.server`.
    input: tuple[str, ...] = ("text",)
    max_tokens: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    #: `compat.thinking` — `enabled`, `disabled`, or `omit` for gateways that
    #: reject the standard shape while reasoning anyway.
    thinking: str = ""
    #: `compat.stream_usage` — `omit` for a gateway that rejects OpenAI's
    #: `stream_options` extension with a 400.
    #:
    #: **Not tri-state like `store`, and the difference is which way the default
    #: has to fall.**  There, saying nothing leaves the endpoint's own default in
    #: place and that is the right one.  Here it is not: usage arrives only
    #: because it was asked for, and §3.5 of SDD is the measurement that
    #: made the counts load-bearing — an adapter reading only the documented
    #: OpenAI shape reported zero tokens against a real endpoint.  So an absent
    #: value means *send*, and the escape hatch is a marked one.
    stream_usage: str = ""
    #: `compat.store` — whether the Responses API may keep the response
    #: server-side.  **Tri-state, and the third state is the default.**
    #:
    #: `None` means *send nothing*, leaving each endpoint's own default in
    #: place; `True` and `False` are requests.  The distinction is not academic
    #: here: the API's default is to store, and Responses-compatible endpoints
    #: differ in whether they implement the field at all, so a server that
    #: picked a value for every call would break against the ones that do not
    #: accept it.  Only the Responses backend reads this; the other two ignore
    #: it.  See `slife2.plugins.llm.openai_responses_server.store_parameter`.
    store: bool | None = None
    #: `compat.cache_control` — Anthropic's top-level automatic prompt cache:
    #: `ephemeral` for the API's default 5-minute TTL, `5m`/`1h` to name one.
    #: Absent or `omit` sends nothing, the rule every other optional field
    #: follows.  **Opt-in per model** because a gateway that speaks the
    #: Anthropic wire need not implement the field, and one that does not
    #: refuses the request with a 400.  Only the Anthropic backend reads it;
    #: the other two wires have no such parameter.  See
    #: `slife2.plugins.llm.anthropic_server.cache_control_parameter`.
    cache_control: str = ""

    @property
    def accepts_images(self) -> bool:
        return "image" in self.input

    @property
    def accepts_documents(self) -> bool:
        return "document" in self.input

    @property
    def accepts_audio(self) -> bool:
        return "audio" in self.input

    @property
    def prompt_window(self) -> int:
        """The tokens a request's messages may occupy: the window minus the
        completion request.

        **A provider counts the prompt and the requested completion against one
        window.**  DeepSeek rejects a request whose `messages + max_tokens`
        exceeds the window — a 798k prompt beside a 384k completion is 1.18M
        against a 1.05M window — so a context sized against the full window is
        un-sendable however it was estimated.  Every budget, threshold and
        percentage that asks "will this request fit?" is measured against this
        number instead.

        A model that states no `max_tokens` has the whole window; an entry whose
        completion request is wider than its window has none (`0`), which is a
        config mistake the budgets answer as "nothing fits" rather than by
        inventing a fraction.  The arithmetic is `prompt_budget`'s, because the
        TUI's picker reads the same two fields off its wire row.
        """
        return prompt_budget(self.context_window, self.max_tokens)


@dataclass(frozen=True)
class ProviderSettings:
    """One endpoint and one set of credentials, speaking one wire protocol.

    No address of its own: a provider is reached through the server for its
    `api`, because one process speaks one wire format for every provider that
    uses it.  `stream_chat(provider=..., model=...)` says which.

    `api_key` is read lazily — the raw reference is kept and credstore is only
    consulted on access — so a key is only resolved when a call actually needs
    it.
    """

    api: str
    base_url: str
    api_key_ref: str
    models: dict[str, ModelSettings] = field(default_factory=dict)

    @property
    def api_key(self) -> str:
        """The resolved key.  Touches credstore, so call it where it is needed."""
        return resolve_secret(self.api_key_ref)

    def model(self, model_id: str = "") -> ModelSettings:
        """Look up a model by its API name, defaulting to the first.

        Raises:
            ConfigError: If the id is unknown.  A message naming the models this
                provider does offer is more use than a KeyError, and this is a
                config mistake rather than a runtime one.
        """
        if not model_id:
            if not self.models:
                raise ConfigError("provider has no models")
            return next(iter(self.models.values()))
        try:
            return self.models[model_id]
        except KeyError:
            known = ", ".join(self.models) or "(none)"
            raise ConfigError(
                f"provider offers no model {model_id!r}; known: {known}"
            ) from None


@dataclass(frozen=True)
class EmbeddingProviderSettings:
    """One OpenAI-compatible endpoint that turns text into vectors.

    **Not a `ProviderSettings`, and not one of the `providers:`.**  What arrives
    here is `base_url`, one model id and a key: an embedding endpoint speaks no
    chat protocol, has no reasoning to ask for and no sampling to control, and
    is called at `{base_url}/embeddings` and nowhere else.  A provider entry
    would be a row of fields none of which this uses, plus a chat backend
    started for a model no conversation can call.

    `api_key` is resolved lazily like `ProviderSettings.api_key`, so credstore is
    only consulted when a call needs it.
    """

    name: str
    base_url: str
    model: str
    api_key_ref: str = ""
    #: The cross-encoder this endpoint also serves for the recall's rerank
    #: stage, or `""` for an endpoint that has none.  **A capability, not a
    #: switch**: the provider says what it can do, and the recall uses it when
    #: it is there.  The endpoint is the same `base_url` (`POST /rerank`), so a
    #: provider that speaks only `/embeddings` simply leaves it out.
    rerank_model: str = ""

    @property
    def api_key(self) -> str:
        """The resolved key.  Touches credstore, so call it where it is needed."""
        return resolve_secret(self.api_key_ref)

    @property
    def label(self) -> str:
        return f"{self.name}/{self.model}"


@dataclass(frozen=True)
class EmbeddingsSettings:
    """Where vectors come from — and there is always somewhere.

    **No `enabled` switch, on purpose.**  One would cost a misconfiguration
    that looked exactly like a working system with nothing to recall: semantic
    search quietly off, every keyword search still answering.
    A store cannot be built without an embedding model, so the switch had one
    useful setting, and a setting with one useful value is a way to be wrong.
    """

    #: name -> endpoint.  Never empty in a config that loaded; see `_embeddings`.
    providers: dict[str, EmbeddingProviderSettings] = field(default_factory=dict)
    #: Which of them is in use — the section's `default:` key.  A provider id,
    #: not a `provider/model` ref: there is one model per endpoint here, and
    #: the endpoint is the choice being made.
    active: str = ""

    def active_provider(self) -> EmbeddingProviderSettings:
        """The provider in use — `active`, or the first when none was named.

        Raises:
            ConfigError: If there are none, which `_embeddings` refuses at load
                time — so reaching this means a `Config` assembled in code
                rather than read from a file — or if `active` names a provider
                this config does not have.  Substituting the first for an
                unknown name is the deformation SDD Appendix C names: vectors would come
                from an endpoint nobody chose, and the index's recorded identity
                would change with nothing in any file to say why.
        """
        if not self.providers:
            raise ConfigError("no embedding provider configured")
        if not self.active:
            return next(iter(self.providers.values()))
        if self.active not in self.providers:
            known = ", ".join(sorted(self.providers))
            raise ConfigError(
                f"embeddings.default: {self.active!r} is not a configured "
                f"provider; it has: {known}"
            )
        return self.providers[self.active]


@dataclass(frozen=True)
class AgentSettings:
    """How the agent loop behaves, and where it listens.  Not an identity."""

    server: ServerSettings = field(default_factory=ServerSettings)
    #: Model calls allowed in one turn, or **0 for no cap** — which is also what
    #: an absent key reads as.  "Nobody wrote a number" and "somebody wrote
    #: zero" are one statement here on purpose rather than by accident: a cap is
    #: something asked for, so a config that does not ask for one does not have
    #: one, and inventing a number for it is how a turn comes to be cut off at a
    #: bound nobody chose.  `AgentLoop` reads the same rule off the number it is
    #: handed, so "is there a cap" is decided in exactly one place.
    max_iterations: int = 0
    #: The fraction of the **prompt budget** (`ModelSettings.prompt_window` —
    #: the window minus the completion the request asks for) at which a turn
    #: compacts its own live context, or **0 for a manual-only
    #: `_context_compact`**.  Read by the agent server when the conversation
    #: starts — the same moment as `max_iterations` — which is why it is here
    #: rather than in `context:`: the section a key lives in is the plugin that
    #: reads it, and `context:`'s numbers are the context plugin's.  The budget
    #: is the conversation's own, resolved when it started, so a `model_switch`
    #: moves both together.
    compact_at: float = 0.9
    #: A Jinja2 template for the system prompt — an absolute path by the time
    #: this is built, or "" for the one the distribution ships.  A template
    #: rather than a string because the prompt has a hole in it where the agent
    #: name goes, and the hole has to be *somewhere* the caller can see.
    system_prompt: str = ""


@dataclass(frozen=True)
class AgentTaskSettings:
    """The `agent-task:` section, and the one number an agent task costs.

    **`agent:`, read by two plugins.**  Everything else a task's turn is made of
    — the system prompt and `max_iterations` — is the conversation's own: the
    agent's, or the subagent's when a subagent started the task.  A prompt or an
    iteration count that meant something different for a task would be two
    agents wearing one name.  So the rule that the section a key lives in is the
    plugin that reads it has exactly one exception, and this is where it is
    stated.

    What is left is the number only this plugin has an opinion about.
    """

    #: How many tasks one agent may have running at once.
    #:
    #: A cap rather than a preference, and the only bound this feature has: a
    #: model can start tasks without limit, and each runs as the conversation
    #: that started it — its own or one of its subagents'.  A
    #: task's prompt tells it not to start another — it is one turn — but
    #: nothing in the harness stops one that does, so the cap is about the
    #: concurrent work a conversation asks for.  What it does not bound is how
    #: much work happens over *time*; SDD §14.2 holds that one open, and
    #: `agent_task_list` with `agent_task_cancel` is what makes it visible and
    #: stoppable in the meantime.
    #:
    #: **The number lives here and nowhere else**, and `slife2-agent-task` reads
    #: it off the config at the call that enforces it rather than keeping a
    #: constant of its own — there *was* one, nothing read it, and it was free
    #: to disagree with the file an operator edits.
    max_running: int = 4


@dataclass(frozen=True)
class SubagentSettings:
    """The `subagent:` section, and the one number a maker may have.

    Read by `slife2-agent`, which is where the two tools that make and unmake a
    subagent live (`slife2.libs.host.launcher` starts no plugin for this: a
    subagent is not a process, so it has no server and no address — SDD §3.5).

    Everything else about a subagent is an agent's and comes out of `agent:`, for
    `AgentTaskSettings`' reason one class up: a subagent is an agent that belongs
    to another one, so an iteration count that meant something different for it
    would be two agents wearing one name.

    **What is not here, and not in any config, is anything about *one*
    subagent.**  The model it runs on and the role it was made for are in the
    subagent's own file, inside its own directory, and they are deleted with it
    (`slife2.libs.host.subagents.subagent_spec`): a subagent is made today and
    removed tomorrow, so its settings go where its directory goes rather than
    into a file an operator has to keep in step with it.  Its *prompt* is not
    `agent.system_prompt` either — it is the shipped `subagent.j2`, because what a
    subagent has to be told is what it is, whose it is, and where its work comes
    from, and a prompt written for the agent somebody is running cannot say that.

    What is left is what the *machine* has an opinion about.
    """

    #: Where a subagent's network is, from the same section — an `org` to
    #: override the default one, read through the same mesh field readers; the
    #: broker itself is the machine's (`broker:` in the machine config).
    #: **`configured` here is this section's presence**, which is what makes a
    #: machine with no `subagent:` a machine whose subagents are not reachable —
    #: the same shape `peer_agent:` has, one section up.
    #:
    #: **Its `unit:` is refused and its `org:` defaults to `SUBAGENT_ORG`**, and
    #: both halves follow from one fact: a namespace *is* a mesh (`Net.namespace`),
    #: and this network's meshes are one per agent.  So the unit can only be the
    #: agent's name — a file that set it would merge two agents' subagents into one
    #: MQTT identity — and the org is what keeps this network's meshes from being
    #: the remote network's, whose org is a room name (`default`, usually).  An
    #: operator may write an `org:` to group meshes; there is nothing a `unit:`
    #: could be right about.
    network: A2ASettings = field(default_factory=lambda: A2ASettings(org=SUBAGENT_ORG))

    #: How many subagents one agent may have — a cap, not a target.
    #:
    #: **A cap because nothing else bounds it.**  The tool set is the one
    #: catalogue and nothing filters it, so a subagent may make a subagent, and
    #: without this a model can grow a tree without limit.  The cost per member is
    #: small — a conversation in the shared agent server, ~1.5 MB against a
    #: headless instance's ~100 MB (SDD §4.5) — so the number is about a runaway,
    #: not the machine.  It is larger than an agent task's four because a
    #: subagent is a thing an agent *has* rather than a run it started.
    max_running: int = 32


@dataclass(frozen=True)
class TuiSettings:
    """The `tui:` section — how the window displays the conversation.

    **`classic` is the existing display**, unchanged: events are drawn as they
    arrive, and a context rebuild or a compaction edits the model's view without
    redrawing what the window shows.  **`live` follows the model's live view**:
    after a rebuild changes the context the history is redrawn from the
    conversation the turn now runs on, and after a compaction changes the view
    the hidden messages disappear (and come back when a rebuild or the next turn
    clears the projection).  `Ctrl+L` toggles the mode and writes it back here,
    so the next start restores the mode last left.
    """

    #: `classic` or `live`.
    display: str = "classic"


@dataclass(frozen=True)
class ContextSettings:
    """How a conversation's context is decided.  Read by `slife2-context`.

    Its own section rather than more keys under `agent:`, because the section a
    key lives in is the plugin that reads it: `agent:` is what the agent server
    reads, and every number here is the context plugin's.  Two readers of one
    section is how a setting comes to mean two things.
    """

    #: The name of the rebuild's context policy (`slife2.libs.turn.policy`).
    #: The policy owns the mechanical half of a rebuild — a turn's estimated
    #: cost, the recall budget, which candidates fit, and how a selected turn
    #: is rendered.  `whole_turn` is the shipped selection: a turn is one unit
    #: of cost, membership and rendering.  A name no policy carries is refused
    #: when the rebuild resolves it, naming the registered policies.
    policy: str = "whole_turn"
    #: The fraction of the model's **prompt budget** (`prompt_window` — the
    #: window minus the completion request) a recall may top the kept turns up
    #: to.  The kept turns are the conversation's in-hand context and are never
    #: cut; the recall spends what they leave below the ceiling, and nothing at
    #: all when they already reach it.
    ceiling: float = 0.8
    #: How many candidates **each leg of the rebuild's recall** retrieves.  The
    #: fused pool is their union — twice this for one question, more for
    #: several — and the store does not cut it; the two floors and the token
    #: budget decide membership.  The store's page bound (`MAX_PAGE`, 200) caps
    #: each leg.  `turn_search` has a page of its own and reads none of this.
    recall_page_limit: int = 80
    #: The similarity a *measured* candidate must reach to be recalled.  **A
    #: filter, not an ordering**: a candidate below it is dropped whether or not
    #: the rest of the ranking would have selected it.  The keyword leg is
    #: exempt: it has no similarity to measure, and an exact match is a stronger
    #: signal than a cosine neighbourhood.
    #:
    #: **A cosine floor belongs to the embedding model, not to the design.**
    #: bge-m3 scores unrelated same-domain text near 0.5 on the project's own
    #: turn log, so 0.45 gates nothing and 0.52 is above that noise floor.
    min_similarity: float = 0.52
    #: Weighted RRF's weight on the keyword leg; the meaning leg is always 1.0.
    #: Start equal and lower it only against a labelled set — a weight is a
    #: belief about the corpus until it is measured.  `0` leaves the leg out.
    #: Read by the rebuild's recall and `turn_search`; the *order* the rebuild
    #: runs on is the reranker's when one is configured, so there it only
    #: shapes the pool the ranker sees.
    keyword_weight: float = 1.0
    #: The cross-encoder score a candidate must reach to stay in the selection,
    #: in 0–1.  **A filter, not an ordering**: what the ranker returned below it
    #: is dropped; its order is used only by the token budget.  `0.0` keeps
    #: whatever the reranker returned (it still reorders, and the order only
    #: matters where the token budget cuts); the shipped `0.3` keeps the turns a
    #: recall needs (0.37–1.0 on this project's log) and drops the incidental
    #: tail (0.00–0.24).  The scale belongs to the reranker, so calibrate it like
    #: `min_similarity` rather than copying a number from another model.  Every
    #: candidate in the fused recall pool (each leg's `recall_page_limit`, 80 by
    #: default) is reranked, so a hit RRF put low is still judged.
    rerank_min_score: float = 0.3


@dataclass(frozen=True)
class ToolServerSettings:
    """One external MCP server, as the plugin that holds it needs to reach it.

    **Two transports, and which one is a fact about the entry rather than a
    field.**  A `command` means a process we start and talk to over its standard
    input; a `url` means somebody else's process, reached over the network.  So
    :attr:`transport` is computed rather than stored, and an entry that names
    both — or neither — is refused at load time (`_tool_server`) rather than
    resolved by a precedence rule nobody would remember.

    `env` and `headers` are where a secret lives, and both go through
    :func:`defer_secret`: a ``${VAR}`` is kept as written until
    :meth:`resolved_env` or :meth:`resolved_headers` is called where the
    connection is made.  An entry still holding its reference at that point is
    **omitted and warned about**, never handed on: each child has its own
    missing-key policy, and the reference text would read as a key to it.
    Nothing else here is secret: a `command` is a program name and an `args`
    list is on the command line of a process anyone can inspect.

    Not frozen-by-accident: this is read-only configuration, and the hub keeps
    its *state* — whether it is connected, what it last listed — in its own
    object beside it.  Config that a connection could write back into is how a
    running system stops matching the file it was started from.
    """

    #: The name it is configured under.  For an entry under `mcp:` it prefixes
    #: every tool that entry offers, so it is also the name a person reads in a
    #: tool call; for one of ours (`kind="plugin"`) it prefixes nothing — a
    #: plugin's tools are the model's under their own names, and this is the
    #: name `servers()` reports them by.  See `slife2.plugins.toolhub.server.model_name`.
    name: str
    #: Which kind of entry this is: `"mcp"` or `"rest"` for one somebody wrote
    #: under `mcp:`, and `"plugin"` for one of ours, which has no section of
    #: its own — `slife2.plugins.toolhub.server.plugin_settings` builds it from `servers:`.
    #:
    #: **It is load-bearing, and saying otherwise cost a reader a wrong answer.**
    #: A REST API entry has already been expanded into the stdio command it
    #: describes by the time one of these exists (see `_rest_api`), so it decides
    #: nothing about *running* — but a plugin's tools are the model's under their
    #: own names while everybody else's are prefixed by the entry's, and that
    #: branch is `slife2.plugins.toolhub.server.model_name` reading exactly this field.  Dropping
    #: it would rename every plugin tool (`turn_read` → `toolhub__turn_read`).
    kind: str = "mcp"
    #: What the server is for, in the operator's words.  Not the model's: the
    #: descriptions the model reads come from the server itself, tool by tool.
    #: This one is for whoever opens the config a year later and for `servers()`,
    #: which is where "why is that connected" gets answered.
    description: str = ""
    #: stdio: the program to start.
    command: str = ""
    args: tuple[str, ...] = ()
    #:
    #: `repr=False` on this and `headers`, because both can hold a literal
    #: secret; a `${VAR}` stays the reference it was written as.  Everything
    #: that prints a config goes through `__repr__`, so this keeps a live key
    #: out of a log line, a traceback, and a REPL.
    env: dict[str, str] = field(default_factory=dict, repr=False)
    #: http: the endpoint, either transport.  A URL ending in `/sse` is the
    #: older SSE transport; anything else is Streamable HTTP.
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict, repr=False)
    #: stdio only, and it matters more than it looks: a server started with a
    #: relative path in its arguments resolves that path against its working
    #: directory, and a daemon's own working directory is the runtime folder.
    #: Empty means the data directory — where a person means `.` to point.
    cwd: str = ""
    #: `false` stays configured but is never connected, and by itself keeps the
    #: hub process from starting at all.  This is how a slow, paid or
    #: currently-broken server stays in the file without being in the way.
    enabled: bool = True
    #:
    #: **`autoload` is not here.**  Whether a tool starts in the model's list is
    #: a fact about the *tool*, not about the server that offers it: one server
    #: may offer ninety endpoints of which two are wanted every turn, and a flag
    #: here could only say "all of them".  The names live in
    #: `tool_load.autoload`, where the model calls them by.

    @property
    def transport(self) -> str:
        """`"http"` or `"stdio"` — read off which field is set."""
        return "http" if self.url else "stdio"

    def _resolved(
        self, values: dict[str, str], *, where: str, consequence: str
    ) -> dict[str, str]:
        """One environment-or-headers mapping with its references resolved.

        **One rule, two fields.**  A value that is still a reference is left
        out — never sent as itself — and the omission is warned about with the
        entry and the reference.  The only words that differ between the two
        callers are the field and what an absent key means to the server, so
        they are the arguments; the policy is this body.
        """
        found: dict[str, str] = {}
        for key, value in values.items():
            one = resolve_deferred(value)
            if reference := unresolved_reference(one):
                logger.warning(
                    "%s: %s is still %s — left out of the %s, so %s",
                    self.name,
                    key,
                    reference,
                    where,
                    consequence,
                )
                continue
            found[key] = one
        return found

    def resolved_env(self) -> dict[str, str]:
        """The environment to hand the child, ``${VAR}`` resolved now.

        Called where the connection is made (`slife2.clients.gateway.mcp_config`),
        never at load: every server in the stack loads this config, and only
        the process that starts this child needs its environment.

        **An entry that is still a reference is left out, not passed on.**  A
        child decides for itself what a missing key means — `tavily-mcp` runs
        keyless when `TAVILY_API_KEY` is absent, while `serper` and
        `deepseek-websearch` refuse to start in their own words.  The literal
        ``"${TAVILY_API_KEY}"`` is truthy, so passing it silently defeats both:
        the child believes it has a key and sends the reference as one.  An
        absent variable is the answer each of them already knows how to read,
        and the omission is warned about with the name rather than raised.
        """
        return self._resolved(
            self.env,
            where="environment",
            consequence="the server starts without it",
        )

    def resolved_headers(self) -> dict[str, str]:
        """The headers to send, resolved for :meth:`resolved_env`'s reason.

        An unresolved header is omitted too: asking the endpoint without the
        credential is the honest "not configured" request, and the reference
        text would be sent as the credential if it stayed in.
        """
        return self._resolved(
            self.headers,
            where="headers",
            consequence="the server is asked without it",
        )


#: How many function tools the model's list may hold before the least recently
#: used are evicted.  The number came from watching a real tool set; nothing
#: about slife2 is a reason to differ.
DEFAULT_TOOL_LOAD = 100

#: The tools every configuration starts with in the model's list, **and the one
#: part of `tool_load.autoload` that is not the operator's choice**.
#:
#: Each is here because something *else* refers to it by name, or because a model
#: without it cannot reach what it can see — so a list without one would not be
#: a smaller list, it would be a broken one:
#:
#: * `tool_search` and `func_tool_load` are how a model reaches anything that is
#:   not already in front of it.  A model that has quietly lost them has no way
#:   to find the rest, which is the failure SDD §7.1 is built around.
#: * `tool_list` is the other way to reach the rest: what is installed, in
#:   pages, with no words needed.  A model that has lost it can reach only what
#:   it can describe, so a tool whose name it does not know is a tool it cannot
#:   ask for.
#: * `func_tool_unload` is the model's own way to take tools out of its list:
#:   loading one past the cap evicts the least recently used, and this names the
#:   ones it is done with.
#: * `_check_new_input` is written into conversations as a tool pair — a message
#:   delivered inside a running turn.  A pair names a tool the request declares,
#:   so a request that omitted it is a 400 the model could not have avoided.
#: * `skill_use` reads the playbooks every session is meant to reach for.
#: * `check_async` and `cancel_async` are the only tools that can use the task id
#:   an `_async` call returns.  A list without them leaves a background call
#:   running with no way to ask where it stands or stop it.
#: * `context_usage` is the only read of how full the turn's view is.  The model
#:   can call `_context_compact` before the automatic threshold only if it can see
#:   how close that threshold is, and having to load the reader first is a step
#:   between the model and the decision it was told to make.
#:
#: **Spelled here rather than imported from the skills plugin**, because this
#: module is a library and `slife2.plugins.skills.playbooks` is a plugin.  The
#: two spellings are held together by `tests/libs/host/test_config.py`; the hub
#: reads the list itself from the store (`ToolStore.autoload`), and refuses an
#: unload of any name on it, so the tools that start loaded, the tools the
#: budget may not evict and the tools the model may not unload are one list.
REQUIRED_AUTOLOAD: tuple[str, ...] = (
    "tool_search",
    "tool_list",
    "func_tool_load",
    "func_tool_unload",
    "_check_new_input",
    "_context_compact",
    "_context_rebuild",
    "context_usage",
    "skill_use",
    "check_async",
    "cancel_async",
)


@dataclass(frozen=True)
class ToolLoadSettings:
    """The `tool_load:` section — what the model starts holding, and the cap.

    **A cap, because the list goes out with every request.**  The tools the model
    has loaded are re-sent on every model call, so an unbounded loaded set is an
    unbounded prompt — and the thing that makes the bound bearable is that being
    evicted costs a `tool_search` and a `func_tool_load`, not a capability.

    **`autoload` is the list that starts loaded and is never evicted.**  It is a
    list of *tool names*, as the model calls them (`turn_read`, or
    `serper__search` for somebody else's server), because that is the unit the
    decision is about: a plugin's set grows, and not every tool in it is wanted
    every turn.  Everything not named here — a plugin's tools included — is
    discoverable by `tool_search` and callable once found, and is a candidate for
    the budget.  Taking a name off the list does not unload it: the loaded set
    is the model's once the list has seeded it, so an edit stops the protection
    and leaves the state alone.

    The names in `REQUIRED_AUTOLOAD` must be present: a configuration that leaves
    one out fails the start rather than quietly producing a model that cannot
    manage its own list.  The operator's own entries are added to those; the
    shipped `slife2.yaml` names the working set this machine's agent uses every
    session.
    """

    threshold: int = DEFAULT_TOOL_LOAD
    autoload: tuple[str, ...] = REQUIRED_AUTOLOAD


@dataclass(frozen=True)
class A2uiSettings:
    """The `a2ui:` section — the catalog family the terminal renderer draws.

    **A family, not a component table in code.**  `catalog` names the shipped
    terminal catalog or a JSON document the operator wrote; `max_bytes` bounds
    one surface before it rides a progress notification.  The plugin validates
    against it and the TUI renderer draws it, so the model and the screen agree
    on one universe.

    The catalog is a *data* file rather than a list of names here for the same
    reason `skills/` and `jobs/` are folders: an operator can add a domain
    catalog without editing this project.  A custom catalog may name only the
    components the Textual renderer implements; `libs/a2ui/load_catalog`
    refuses the rest.
    """

    #: `terminal`, or a path to a JSON catalog document.
    catalog: str = "terminal"
    #: One surface's encoded size, in bytes.  The default is the same bound
    #: `libs/a2ui.validate_surface` uses when the section is absent.
    max_bytes: int = 32_768


#: How much of one tool result a model is handed, **in UTF-8 bytes**.  One
#: number for both sides: the harness spends it on the head it carries for a
#: result too large for the conversation, and the tools that hand text back —
#: the cabinet's readers and `dump_read`/`dump_grep` — cap themselves with it.
#: Two numbers would be two answers to "how much fits", and the failure is a
#: loop with this system's machinery at both ends.
#:
#: **A size bound, not a token accounting.**  The context rebuild's `ceiling` is
#: the token guard; this is the per-result cap that keeps one output from
#: carrying a conversation on its own.  Bytes are the unit because they need no
#: vocabulary, cost one expression to measure, and track text volume across
#: scripts (a CJK character is three bytes where an ASCII one is one).  The
#: tools' own addresses stay character-based — `offset`, `limit` and `next` are
#: what a reader continues from.
#:
#: **Above every ordinary result.**  On the 2026-10 turn log (349 results) the
#: median was 48 tokens, p90 1,587, the largest 5,284 — roughly 20 KB rendered.
#: At 32 KiB the mechanism fires on none of them, and still catches the case it
#: exists for: an output whose length nobody controls (a shell command, a huge
#: file read) riding in every later request.  The log is the instrument that
#: would move it again (SDD §7.4).
DEFAULT_TOOL_RESULT_BYTES = 32_768

#: The smallest window that can hold the *address* and still show a head.  The
#: marker and the sentence that says where the rest is —
#: `[DUMP:{"call": …, "bytes": …, "file": …}] Too large for the conversation: …`
#: — cost about 400 bytes for a long provider call id and the home-relative
#: path.  A budget below that cannot hold the address at all, and one just above
#: it would show so little of the output that a model could not tell what kind
#: of file it has; 2 KiB leaves room for a readable head.
MIN_TOOL_RESULT_BYTES = 2_048


@dataclass(frozen=True)
class ToolResultSettings:
    """The `tool_result:` section — how much of one tool result a model is handed.

    **This is a bound on what enters a context, and not a judgement about what a
    tool returned.**  Whether an output is the right length is the tool
    designer's business; what the harness owns is the context that has to carry
    it and the whole of what was returned, and the two are answered separately —
    the whole is kept where there is a cabinet (a dump) and over the bound the
    model is handed a fixed head of it with the call id that reads the rest.  An
    agent task writes no dumps and records no messages, so its over-size result
    is cut instead, with a marker that promises no file (§5.2.4).  The head is
    chosen by a rule, not by a model: the boundary is what this section sets,
    and the model's route back is `dump_read` and `dump_grep`.

    There is deliberately no "off".  A window with no bound is the whole output,
    which is the thing this exists to prevent.
    """

    bytes: int = DEFAULT_TOOL_RESULT_BYTES


@dataclass(frozen=True)
class CliToolSettings:
    """One external command the model may run, as its `cli:` entry describes it.

    Not a `ToolServerSettings`, and the difference is the whole of what this
    class is for.  There is no `url`, no `args`, no `env` and no `cwd`, because
    there is nothing to connect to: a CLI entry is a program already installed
    on this machine, named so that the model can be told it exists.

    **`command` is one string, and it may be more than one word.**  A command
    such as `python -m mytool` is as acceptable as `gh`, and quietly narrowing
    that to a single binary would refuse an entry the file it was copied from
    accepted.  How a caller turns it into a process is the caller's business —
    this class records what the operator wrote and nothing more.

    `install` and `source` are for a person rather than for a call.  The first
    is what to say when the command turns out not to be on `PATH`, which is the
    one failure this family is certain to meet; the second is where the entry
    came from, so that the answer to "why is this here" is written down beside
    it instead of remembered.  Nothing reads `source`.
    """

    #: The name it is configured under — what a person types, and what the tool
    #: built from this entry is called.
    name: str
    #: The invocation, resolved on `PATH`.  Required: an entry that names no
    #: program is a CLI nobody can run, and that is a config mistake rather than
    #: an entry that does nothing.
    command: str
    #: What it is for, in the operator's words.  This is the description the
    #: model reads, which is the one place in the config where that is true —
    #: a tool server's description is the operator's too, but its *tools'*
    #: descriptions come from the server itself.
    description: str = ""
    #: How to install it, shown when it is missing — by the catalogue row and
    #: by the installer, which treats a missing `cli:` program as this line's
    #: prompt rather than as a failed installation.
    install: str = ""
    #: Where it came from — `url`, `type`, `version`, and whatever else whoever
    #: wrote the entry thought worth noting.
    source: dict[str, str] = field(default_factory=dict)
    #: `false` keeps the entry written down and out of the model's hands.  The
    #: same switch, and the same meaning, as on a tool server.
    enabled: bool = True


@dataclass(frozen=True)
class SkillSettings:
    """What one skill is given, as its `skills:` entry says.

    **A skill has no process and can still have a credential.**  A playbook that
    says *run `scripts/search.py`* is worth nothing if the script dies on a
    missing `BAIDU_API_KEY`, and the skill's own header declares which names it
    needs (`slife2.plugins.skills.playbooks`).  This is the other half: where the value comes
    from.

    `env` resolves through the same chain as a provider key — shell, then
    credstore — **in the process that hands the playbook over, not in every
    process that loads the file**.  `load()` runs in every server of the stack,
    and a locked keyring raised inside it outside `load`'s own catch: every
    config load on the machine died, including `slife2 down`, for a skill that
    process would never use.  So the loader keeps the `${VAR}` reference and
    `resolved_env()` is what the skills plugin calls where the value is
    consumed — the same deferral the gateway and a tool server's `env:` use.

    A skill with no entry is not misconfigured: the environment alone is a real
    answer, and a playbook that needs nothing is the common case.

    **`enabled` is here and not in the folder**, which is the one thing about a
    skill that the folder cannot say.  What is installed is a directory — that is
    the whole of `slife2.plugins.skills.playbooks`, and nothing has to be kept in step with it —
    but a skill somebody wants out of the model's way is a *decision*, and a
    decision belongs in the file the operator edits rather than in a name
    convention inside a directory.  It is the same switch, with the same meaning
    and the same spelling, as on a server and on a `cli:` entry.
    """

    #: **No `name` field**, unlike the other settings here: a skill's name is
    #: the key the section holds it under, and every reader already has it —
    #: a copy on the value was written by both writers and read by neither.
    env: dict[str, str] = field(default_factory=dict)
    #: `false` keeps the playbook installed and out of the catalogue.  Read by
    #: the plugin that owns the section, which declares the row `disabled`.
    enabled: bool = True

    def resolved_env(self) -> dict[str, str]:
        """The entry's environment with its `${VAR}` references resolved.

        **Called where the value is consumed**, never by the loader: a config
        load happens in every server process, and a credential lookup belongs
        to the one about to hand a playbook over (`defer_secret`).  A reference
        neither the environment nor the keyring answers stays verbatim, which
        is what `slife2.plugins.skills.playbooks.readiness` reports as missing.
        """
        return {key: resolve_deferred(value) for key, value in self.env.items()}


#: The four things a media provider can be asked for.  A closed set: each one
#: names a *capability* rather than a model family, because that is what a
#: caller knows it wants — "make me a picture" — while which model
#: draws it is the config's business.
MEDIA_KINDS = ("image", "video", "tts", "asr")


@dataclass(frozen=True)
class MediaModelSettings:
    """One model in a `media:` provider's list.

    `kind` is what the model is *for*, and asking for the wrong kind is refused
    rather than tried: a video model handed an image prompt is a paid failure
    with a provider-side error message, and the config already said which one
    draws pictures.

    `params` is free-form and is the model's own defaults — a resolution, an
    aspect ratio, a duration — merged under whatever the call passes.  That
    shape is what lets a config carry "this model always renders 720P" without
    the tool growing a field per provider.
    """

    model: str
    kind: str
    params: dict[str, Any] = field(default_factory=dict)
    voice: str = ""


@dataclass(frozen=True)
class MediaProviderSettings:
    """One `media:` provider: an endpoint, a key, and what it can do.

    **Not a `ProviderSettings` and not one of the `providers:`.**  A media
    endpoint speaks no chat protocol — it renders, synthesizes and transcribes —
    and its models are declared per *kind*, which nothing in `providers:` has.
    Putting one there would start a chat backend for a model no conversation can
    call.

    `api_key` is resolved lazily like every other key here, so credstore is
    consulted only when a call needs it.
    """

    name: str
    api: str
    base_url: str
    models: tuple[MediaModelSettings, ...] = ()
    api_key_ref: str = ""

    @property
    def api_key(self) -> str:
        """The resolved key.  Touches credstore, so call it where it is needed."""
        return resolve_secret(self.api_key_ref)


@dataclass(frozen=True)
class MediaSettings:
    """Where images, video, speech and transcripts come from.  May be empty.

    **No `enabled` switch and no requirement**, unlike `embeddings:` — and the
    difference is what each one is *for*.  A turn cannot be stored without a
    vector, so an embeddings config that is absent is a system that cannot run;
    nothing here is on any other plugin's path, so a config with no `media:`
    section is a system where the model has four fewer tools and everything else
    works.  The tools refuse, and say what to add.
    """

    providers: dict[str, MediaProviderSettings] = field(default_factory=dict)
    #: kind -> `"provider/model"`, the model a call gets when it names none.
    defaults: dict[str, str] = field(default_factory=dict)

    def resolve(
        self, kind: str, reference: str = ""
    ) -> tuple[MediaProviderSettings, MediaModelSettings]:
        """The provider and model one request should use.

        Four steps, in order: an explicit `provider/model`, then the bare
        model name across providers, then this section's `defaults[kind]`,
        then the first configured model of that kind.  Each step is a *weaker*
        statement than the one before it, so nothing here can override something
        the caller said.

        **A `defaults[kind]` that names nothing is refused, not replaced.**  A
        default is a name the operator wrote, and a name that no longer resolves
        is a typo in the file — the same rule `embeddings.default` follows.
        Falling through to the first model of the kind would silently spend a
        paid call on a model named in no `defaults:` line; the fourth step is
        for a kind with no default at all, which is a different fact.  The
        loader refuses such a file before it is ever used (`_media`), and this
        method refuses a `MediaSettings` built in code the same way.

        Raises:
            ConfigError: If nothing can answer, or if a default names a model
                this section does not define.
        """
        if reference:
            return self._named(reference, kind)
        default = self.defaults.get(kind, "")
        if default:
            return self._named(default, kind)
        for provider in self.providers.values():
            for entry in provider.models:
                if entry.kind == kind:
                    return provider, entry
        raise ConfigError(
            f"No {kind} model configured. Add one with `kind: {kind}` under "
            f"`media:` in the config."
        )

    def _named(
        self, reference: str, kind: str
    ) -> tuple[MediaProviderSettings, MediaModelSettings]:
        """`provider/model`, or a bare model name found across providers."""
        name, _, wanted = reference.partition("/")
        if wanted:
            provider = self.providers.get(name)
            if provider is None:
                known = ", ".join(sorted(self.providers)) or "(none)"
                raise ConfigError(
                    f"Unknown media provider {name!r} in {reference!r}; "
                    f"configured: {known}"
                )
            for entry in provider.models:
                if entry.model == wanted:
                    return self._checked(provider, entry, kind, reference)
            known = ", ".join(entry.model for entry in provider.models) or "(none)"
            raise ConfigError(
                f"Unknown model {wanted!r} for provider {name!r}; it has: {known}"
            )
        for provider in self.providers.values():
            for entry in provider.models:
                if entry.model == name:
                    return self._checked(provider, entry, kind, reference)
        raise ConfigError(f"Unknown media model {reference!r}")

    @staticmethod
    def _checked(
        provider: MediaProviderSettings,
        entry: MediaModelSettings,
        kind: str,
        reference: str,
    ) -> tuple[MediaProviderSettings, MediaModelSettings]:
        if entry.kind != kind:
            raise ConfigError(f"{reference!r} is a {entry.kind} model, not {kind}")
        return provider, entry


#: The provider used when the section, or its `default:`, is absent.  A name this
#: build does not have is a `ConfigError` instead (`_file_tunnel`).
#:
#: **The names live here rather than in the provider module**, because this
#: module is on the import path of the TUI and of the agent loop, and neither
#: should pull in a tunnel's SDK or `subprocess`.  The provider module imports
#: them from here, so the loader and the factory cannot disagree.
DEFAULT_TUNNEL_PROVIDER = "ngrok"

#: Providers this build can actually construct (see `create_provider`).
KNOWN_TUNNEL_PROVIDERS = frozenset({"ngrok", "localhost.run", "cloudflare"})


@dataclass(frozen=True)
class FileTunnelSettings:
    """How this machine's port becomes a public HTTPS URL, from `file-tunnel:`.

    A provider table like `providers:` or `embeddings:`, with the one thing
    that makes it unlike both: **its entries are options, not schemas.**  What
    a provider needs is a binary name, a host, a protocol — vendor words that
    belong to the tunnel rather than to this project, so they are kept as the
    mapping they were written as and read by the provider that understands
    them (`slife2.plugins.file_tunnel.providers`), which is the one place that knows
    ngrok from cloudflared.  A typed field per option would put three vendors'
    vocabulary in this file and change it every time a tunnel learns a flag.

    **An unknown `default:` is a config error and is refused**, like every other
    section's: a provider this build does not have is a typo or a config copied
    from a build that had one, and a tunnel is the one capability whose provider
    is a *reachability* decision — substituting another one makes that decision
    for the operator.  A provider named under `providers:` is checked the same
    way, because an entry nothing can construct is the same typo one line down.
    A malformed *shape* is refused too, by `_mapping`.
    """

    #: Which provider is live — the section's `default:` key.  The others stay
    #: configured and inert.
    #:
    #: The default is `DEFAULT_TUNNEL_PROVIDER`, which this module owns; the
    #: provider module imports the name rather than spelling it a second time.
    active: str = DEFAULT_TUNNEL_PROVIDER
    #: provider name -> its own options, kept as written; `options_for`
    #: resolves the ``${VAR}`` references when a tunnel is about to start.
    providers: dict[str, dict] = field(default_factory=dict)

    def options_for(self, name: str) -> dict:
        """*name*'s options, resolved — ``{}`` when it has no entry.

        Empty rather than an error, because every provider has to work from
        its own defaults: that is what makes ``ngrok: {}`` a complete entry,
        and a `default:` naming a provider nobody configured a working one.

        **Resolution happens here** rather than in `_file_tunnel` so that the
        credential-store lookups are paid by the process starting a tunnel, not
        by every server process that loads the config (see `defer_secret`).
        """
        found = self.providers.get(name)
        if not isinstance(found, dict):
            return {}
        return {key: resolve_deferred(value) for key, value in found.items()}


#: The one broker implementation this build speaks to.  The remote section
#: accepts a `provider:` key and refuses any other written name; the local one
#: the plugin's own `MOSQUITTO` is the same word on the serving side, and
#: neither imports the other — a host module must not pull in a server.
_BROKER_PROVIDER = "mosquitto"


@dataclass(frozen=True)
class A2ASettings:
    """The `peer_agent:` section: where the peer network's broker is, and whether
    there is one.

    **An absent section is the whole of the off switch**, and the reason there
    is no `enabled:` key here — a section that carried one would have two ways
    of saying the same thing and a way of contradicting itself.  Presence is
    also more than permission to **probe** the broker: enablement is not
    decided at runtime by whether anything answered, because there is no
    per-agent plugin process to spawn and so no spawn to gate.  The plugin
    always starts (SDD §4.2: every plugin the config names is started and
    shared) and what the section decides is whether it opens a mesh at all.

    **Mosquitto is a hard constraint and not a default.**  A `transport:` field
    with an http skeleton behind it would invite a value this build does not
    implement, and answering that by disabling the feature with a warning at
    config load is the shape this project refuses: a config naming a transport
    that does not exist is a mistake in a file a person edits, and a warning on
    the way past it means the model is offered `peer_agent_*` tools for a mesh
    that was silently switched off.  So the section takes a `provider:` key
    naming the broker implementation, exactly one value is accepted, and
    anything else is a `ConfigError` at load.  **The key is a constraint rather
    than a setting**: the name is validated and not stored, because there is
    nothing downstream for it to select.  Adding a provider is a second accepted
    name in the mesh field readers and a driver in `slife2/a2a/`; it is not a
    config value.
    """

    #: Whether the operator wrote the section.  Not a field in the file — it is
    #: what "the section was there" means, and it is what the plugin reads to
    #: decide whether this machine is on the mesh.  Which *agents* are is the
    #: other half, and that is a live fact (`Session.reasons`), not a setting.
    configured: bool = False
    #: Where the broker is.  **The operator's to run, unless it is this
    #: machine's own and nothing is there**: `slife2.plugins.a2a.broker` probes the
    #: address and, for a *local* one that is absent, starts and supervises a
    #: `mosquitto`, because a mesh with no broker is a feature that silently
    #: does nothing.  A remote address is still only ever dialled.
    broker_host: str = "localhost"
    broker_port: int = 1883
    #: The first two segments of the topic namespace,
    #: `$a2a/v1/{discovery|request|reply|event}/{org}/{unit}/{agent_id}`.  Two
    #: brokers, or two groups on one broker, are told apart by these, which is
    #: why they are configuration rather than constants.
    org: str = "default"
    unit: str = "default"

    #: Whether the address above came from the command line rather than from the
    #: file (`--a2a-broker`).  Read by the launcher, which is the only party that
    #: can tell whether the flag was honoured: a mesh belongs to a *process*, so
    #: a server this command did not start is on whatever broker it was started
    #: with, and a client that asked for another one has to be told rather than
    #: left believing it (`slife2.libs.host.launcher`).
    overridden: bool = False

    @property
    def address(self) -> str:
        """`host:port`, as every log line and refusal names it."""
        return f"{self.broker_host}:{self.broker_port}"


def add_a2a_broker_argument(parser: argparse.ArgumentParser) -> None:
    """Add `--a2a-broker`, which is the flag `a2a.broker` is written as.

    A flag rather than a config edit because the useful case is somebody else's
    broker — a team's, a machine's, one already running — and pointing at one for
    a session should not mean editing a file that every other session reads.
    """
    parser.add_argument(
        "--a2a-broker",
        default=None,
        metavar="HOST:PORT",
        help=(
            "use this broker for the mesh instead of the one in the config — "
            "somebody else's, or one `slife2` should not start itself"
        ),
    )


def apply_a2a_broker(args: argparse.Namespace) -> None:
    """Honour `--a2a-broker` by putting it in the environment.

    The same mechanism `--data-dir` uses, for the same reason and with one more:
    the servers a process starts must read the same address, and the *broker* is
    the plugin's connection rather than a client's, so a value carried in an
    argument would have to be handed to a process this one may not be starting.
    """
    if getattr(args, "a2a_broker", None):
        os.environ[A2A_BROKER_ENV_VAR] = args.a2a_broker


def broker_address(text: str) -> tuple[str, int]:
    """`host:port` as a broker's host and port, or a `ConfigError` saying why not.

    Split from the **right**, because a host may be an IPv6 address and those are
    full of colons: `::1:1883` is `::1` on 1883, and splitting from the left
    would read it as a host called `::1:1883`.  What is *not* checked here is the
    address itself — a wildcard, or a name that is not this machine, is
    `slife2.plugins.a2a.broker`'s question, and it answers it once for every way an
    address can be written down.
    """
    host, _, port = text.rpartition(":")
    # **An IPv6 address may be written with the brackets a URL needs.**  The
    # host is what the broker is dialled at, so `[::1]` and `::1` are one
    # machine and one address; keeping the brackets made the loopback address
    # a "remote" host in `slife2.plugins.a2a.broker` and refused to start the
    # broker that the bare spelling starts.  `log_url` puts the brackets back
    # where a URL needs them.
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    if not host or not port:
        raise ConfigError(
            f"--a2a-broker {text!r} is not `host:port` — write it as "
            f"`127.0.0.1:1883` or `broker.example:1883`"
        )
    try:
        number = int(port)
    except ValueError:
        number = 0
    if not 0 < number < 65536:
        raise ConfigError(
            f"--a2a-broker {text!r}: {port!r} is not a port number (1-65535)"
        )
    return host, number


#: The two approval levels a post's charter may write.  They are the words the
#: model reads in the prompt and the config writes; anything else is refused at
#: load rather than read as one of them.
APPROVAL_MACHINE = "machine"
APPROVAL_HUMAN = "human"
APPROVAL_LEVELS = (APPROVAL_MACHINE, APPROVAL_HUMAN)

#: The A2A profile's identifier alphabet: the mesh's org/unit/agent ids and the
#: names `_approve` can carry.  One spelling, because a post an approval cannot
#: name is a role nobody can delegate to.
IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.-]+$")

#: A profile is the suffix of `--post post.profile`, split at its **last** dot,
#: so a dot in a profile name would make the profile unaddressable.
PROFILE_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def is_member_name(name: str) -> bool:
    """Whether *name* is in the mesh identifier alphabet."""
    return bool(IDENTIFIER_RE.fullmatch(name))


def is_profile_name(name: str) -> bool:
    """Whether *name* can be named as the profile half of `post.profile`."""
    return bool(PROFILE_RE.fullmatch(name))


@dataclass(frozen=True)
class PostSettings:
    """One post's charter: what it is, whom it answers to, and what needs a person.

    **`approvals` has exactly two values per class** (`machine` / `human`) and
    one policy word, `default`.  A class nobody wrote, and a class the file
    misspells, both take the default — which is `human` when the file writes no
    default at all, because an approval authority that was never written down is
    not a grant to a machine.
    """

    description: str = ""
    principal: str = ""
    #: class -> "machine" | "human", plus the optional `default` key.
    approvals: dict[str, str] = field(default_factory=dict)

    def level(self, action_class: str) -> str:
        """The approval level for *action_class*: its rule, else the default."""
        return self.approvals.get(
            action_class, self.approvals.get("default", APPROVAL_HUMAN)
        )


@dataclass(frozen=True)
class MeshNamespace:
    """A profile's optional `mesh:` override; empty halves inherit `peer_agent:`."""

    org: str = ""
    unit: str = ""


@dataclass(frozen=True)
class ProfileSettings:
    """One organization profile: an optional mesh namespace and its posts.

    A profile is a **post catalog**, not a mode: a run is an organization run
    when the agent took a post (`--post coder.dev`) and classic when it did not.
    `mode: classic` remains accepted as a legacy empty profile — it has no posts
    and nothing can take one from it — but no run needs it any more.
    """

    #: `org` is a post catalog; `classic` is the legacy no-post profile.
    mode: str = "org"
    mesh: MeshNamespace = field(default_factory=MeshNamespace)
    #: Post name -> its charter.  **A post is a role, not an agent name**: an
    #: agent takes one for a run (`--post coder.dev`), and more than one agent
    #: name may be able to take the same role at different times.
    posts: dict[str, PostSettings] = field(default_factory=dict)


@dataclass(frozen=True)
class OrganizationSettings:
    """The `organization:` section: named profiles of posts.

    An absent section is no organization at all: a run without `--post` is
    classic, and a run with one has nothing to take.  The section is optional
    because the classic behavior is the default, not because a profile is.

    **`source:` is where the profiles come from.**  `file` is the home's own
    `profiles:` — the behavior every file had before a domain existed — and
    `broker` is the domain's retained document, adopted from the machine-level
    cache the peer plugin keeps.  A broker-sourced section writes no profiles of
    its own: one domain, one description.

    **`publish:` is a home's claim on the domain's document.**  Its `profiles:`
    are the authoritative ones and the peer plugin keeps them published; a home
    without it only reads.  The two are mutually exclusive: a broker-sourced
    home has nothing of its own to publish.

    **There is no `active:`.**  Which profile a run uses is the run's own
    choice, named by `--post post.profile` and recorded in the agent's claim;
    a home that hosts two agents may have one taking a post from each.
    """

    profiles: dict[str, ProfileSettings] = field(default_factory=dict)
    #: `file` or `broker`; see the class docstring.
    source: str = "file"
    #: This home publishes its profiles as the domain's document.
    publish: bool = False
    #: **The document's rendezvous**, which is `peer_agent.org/unit`.  A
    #: profile's `mesh:` is *inside* the document, so it cannot name where to
    #: read the document from; the pair a consumer already has in `peer_agent:`
    #: is the one address both sides can agree on.
    document_org: str = ""
    document_unit: str = ""
    #: The cache this broker-sourced section was read from, and what the
    #: publisher's envelope said.  `load_cached` stat's the path, and `status`
    #: can say which home last wrote the domain without opening the document.
    document_path: Path | None = None
    document_publisher: str = ""
    document_updated_at: str = ""


@dataclass(frozen=True)
class Config:
    """Every section of one config file, already defaulted."""

    #: name -> where it listens, keyed by `"agent"` and by each `api` in use.
    servers: dict[str, ServerSettings] = field(default_factory=dict)
    providers: dict[str, ProviderSettings] = field(default_factory=dict)
    #: Other people's MCP servers, from `mcp:`.  Held by `slife2-mcp-tools`,
    #: which declares each entry to the hub as a source of its own.
    mcp: dict[str, ToolServerSettings] = field(default_factory=dict)

    #: REST APIs, from `rest-api:`, already expanded into the stdio command that
    #: serves each one.  A section of its own and a mapping of its own, read by
    #: `slife2-restapi-tools` — the two are one *mechanism*, which is why the
    #: entries look identical here, but they are two places an operator writes
    #: down a server, and a plugin reads the section it owns.
    rest_apis: dict[str, ToolServerSettings] = field(default_factory=dict)
    #: The programs already on this machine that the model may be told about,
    #: from `cli:`.  A third kind of source beside the plugins and the tool
    #: servers, and the only one with no connection in it at all.
    cli: dict[str, CliToolSettings] = field(default_factory=dict)
    #: The playbooks in `<data>/skills/` that need something supplied to them,
    #: from `skills:`.  Keyed by the skill's name; an absent entry means the
    #: ambient environment is the whole of what that skill is given.
    skills: dict[str, SkillSettings] = field(default_factory=dict)
    agent: AgentSettings = field(default_factory=AgentSettings)
    #: How many background tasks one agent may run at once, from `agent-task:`.
    #: Read by `slife2-agent-task`, which owns that section — and the *only*
    #: thing it owns, since a task's prompt and iteration count are the agent's
    #: and come out of `agent:` above (see `AgentTaskSettings`).
    agent_task: AgentTaskSettings = field(default_factory=AgentTaskSettings)
    #: How many subagents one agent may have, from `subagent:`.  Read by
    #: `slife2-agent`, which owns the two tools that make and unmake one — there
    #: is no plugin for this, because a subagent is not a process (SDD §3.5).
    subagent: SubagentSettings = field(default_factory=SubagentSettings)
    #: How a conversation's context is decided, from `context:`.  Read by
    #: `slife2-context`, which is the plugin that owns the turn log.
    context: ContextSettings = field(default_factory=ContextSettings)
    #: How the window displays the conversation, from `tui:`.  Read by the
    #: window itself; `Ctrl+L` toggles it and writes it back.
    tui: TuiSettings = field(default_factory=TuiSettings)
    #: How many function tools the model's list may hold.  Read by the toolhub,
    #: which owns the catalogue and therefore the budget: the count it bounds is
    #: a `SELECT COUNT(*)` over its own rows.
    tool_load: ToolLoadSettings = field(default_factory=ToolLoadSettings)
    #: How much of one tool result a model is handed.  Read by whoever hands
    #: text back (the cabinet's `dump_read` and `dump_grep`) and spent by the
    #: harness when it truncates a result too large for the conversation — one
    #: number, because two would let a reader return more than the truncation
    #: removed.
    tool_result: ToolResultSettings = field(default_factory=ToolResultSettings)
    #: The A2UI catalog family, from `a2ui:`.  Read by `slife2-a2ui`, which
    #: owns the catalog and the `ui_surface`/`ui_catalog` tools, and by the TUI
    #: renderer, which loads the same document.  v1 ships the `terminal`
    #: catalog; a path names a custom one.
    a2ui: A2uiSettings = field(default_factory=A2uiSettings)
    #: The organization profiles, from `organization:`.  Read by the agent
    #: server (the charter paragraph in the prompt) and by the peer network
    #: (the card's description and the mesh namespace).  Absent means the
    #: built-in classic profile: no posts, no mesh override.
    organization: OrganizationSettings = field(default_factory=OrganizationSettings)
    #: The endpoints vectors come from, and which one is in use.  Its own
    #: section rather than entries under `providers:`, for the reason
    #: `EmbeddingProviderSettings` gives.
    embeddings: EmbeddingsSettings = field(default_factory=EmbeddingsSettings)
    #: Where generated media come from, from `media:`.  Read by `slife2-media`,
    #: which is the plugin that owns the section and the only one that holds a
    #: rendering provider's key.
    media: MediaSettings = field(default_factory=MediaSettings)
    #: How this machine's port becomes a public HTTPS URL, from `file-tunnel:`.
    #: Read by `slife2-file-tunnel`, which holds the tunnel — somebody else's
    #: process, or an SDK holding an account, which is why it is a plugin.
    file_tunnel: FileTunnelSettings = field(default_factory=FileTunnelSettings)
    #: The **remote** network's settings, from `peer_agent:` — where its broker
    #: is, and the one section whose *presence* is a setting, since a machine
    #: with no section is a machine not on that network.  Read by `slife2-a2a`,
    #: which holds the connections: the section is named for what it configures
    #: and the process for the plugin that serves it (`Net`, `PLUGINS`).
    peer_agent: A2ASettings = field(default_factory=A2ASettings)
    #: `"provider/model"`, the model the agent starts with — `providers.default:`
    #: in the file.
    default: str = ""
    #: How far this instance's ports moved from the configured numbers — 0
    #: unless WSL's mirrored networking was detected.  Kept for the start-up
    #: report; the ports themselves are already shifted.
    port_offset: int = 0

    def provider(self, name: str) -> ProviderSettings:
        try:
            return self.providers[name]
        except KeyError:
            known = ", ".join(sorted(self.providers)) or "(none)"
            raise ConfigError(f"unknown provider {name!r}; known: {known}") from None

    def resolve(
        self, reference: str = ""
    ) -> tuple[str, ProviderSettings, ModelSettings]:
        """Split a `provider/model` reference, defaulting to `default`.

        A bare provider name is accepted and means that provider's first model,
        because someone typing `--model deepseek` means the obvious thing.

        Raises:
            ConfigError: If the reference is malformed or names something that
                does not exist.
        """
        reference = reference or self.default
        if not reference:
            raise ConfigError(
                "no model configured; set `providers.default: provider/model`"
            )

        name, _, model_id = reference.partition("/")
        provider = self.provider(name)
        return name, provider, provider.model(model_id)

    def server(self, name: str) -> ServerSettings:
        """Where a named server listens.

        Raises:
            ConfigError: If the name is unknown — which means a caller asked for
                a server this config does not bring up.
        """
        try:
            return self.servers[name]
        except KeyError:
            known = ", ".join(sorted(self.servers)) or "(none)"
            raise ConfigError(f"unknown server {name!r}; known: {known}") from None

    def plugins(self) -> list[str]:
        """Every server slife2 itself brings up, in the order it must start.

        The model backends first, then the rest, because a model server
        answering first is what makes the first turn work rather than fail and
        retry.

        One statement of what this system runs, read by the launcher that starts
        them and by the toolhub that asks each one what tools it offers.  The
        hub has two sources — our own plugins, and the external MCP and REST
        servers under `mcp:` — and this is the first of them: derived here
        rather than written down beside the hub, because a list of "which of
        ours" kept in a second place is a list that disagrees with the
        launcher's.
        """
        return [*self.apis_in_use(), *LOCAL_SERVERS]

    def apis_in_use(self) -> list[str]:
        """The wire protocols some provider uses, in a stable order.

        This is what the launcher starts: a family with no providers has nothing
        to serve, and starting it would be a process holding nobody's key.
        """
        used = {p.api for p in self.providers.values()}
        return [api for api in API_BACKENDS if api in used]

    # **There is no `cli_tools()` here, and there is no `tools()` beside it**,
    # for the reason the `mcp:` section's accessor went the same way: `enabled`
    # is one rule, and a filtered view of a section is a second spelling of it
    # kept by whoever does not read the section.  The reader is the plugin that
    # owns the section — `slife2-cli`, `slife2-mcp-tools` — and a switched-off
    # entry is a row it declares with `status: disabled`, which is not the same
    # as an entry nobody wrote down.


def default_config() -> Config:
    """The base every file is built on: what a section the file leaves out says.

    **Not a configuration a home may run on.**  `load` refuses a missing file,
    and `_build` refuses a file without `providers:` or `embeddings:` — the two
    sections this base does not supply.  The provider and embedder rows below
    exist for the tests that inject a config and need a model to resolve; no
    file ever inherits them.

    Deliberately a single OpenAI-compatible provider: it is the shape the
    project is developed against, and a second provider nobody has credentials
    for would only make `slife2 status` report a server that can never start.
    """
    deepseek = ProviderSettings(
        api="openai-completions",
        base_url="https://api.deepseek.com",
        api_key_ref="${DEEPSEEK_API_KEY}",
        models={
            "deepseek-flash": ModelSettings(
                model="deepseek-flash",
                name="DeepSeek Flash",
                reasoning=True,
                input=("text", "image"),
                context_window=1_000_000,
                max_tokens=384_000,
                temperature=0.7,
                top_p=1.0,
            )
        },
    )
    return Config(
        # Every server this system starts, from the one table that describes
        # them (`PLUGINS`): the key it is filed under, the port it listens on
        # when this file names none, and whether it is a model backend — which
        # is a fact about *it* rather than about this config and so is not
        # repeated here.  A `servers:` block still overrides any of it, which is
        # what the shipped `slife2.yaml` does.
        servers={one.key: ServerSettings(port=one.port) for one in PLUGINS},
        providers={"deepseek": deepseek},
        mcp={},
        agent=AgentSettings(),
        embeddings=EmbeddingsSettings(
            providers={
                # The default points at a *local* embedder, which is the one
                # endpoint that can be reached without a credential and the
                # reason the shipped config can run at all.  `bge-m3` is
                # multilingual, which is what a history mixing Chinese and
                # English needs; its width is discovered, never configured.
                "local": EmbeddingProviderSettings(
                    name="local",
                    base_url="http://127.0.0.1:17347/v1",
                    model="bge-m3",
                    api_key_ref="local",
                )
            },
            active="local",
        ),
        default="deepseek/deepseek-flash",
    )


def post_reference(
    raw: str, profiles: Mapping[str, ProfileSettings]
) -> tuple[str, str]:
    """The `(post, profile)` a `--post` / take-post reference names.

    `coder.dev` is post `coder` in profile `dev`.  A bare `coder` is resolved
    against the only profile when the home has one — with several, the profile
    is part of the name, because which `coder` was meant is a question about
    authority rather than spelling.  The value is split at its **last** dot; a
    post name containing a dot therefore has to name its profile too.

    Validation is `post_refusal`'s: this only turns the spelling into the pair,
    and an unknown profile or post is refused where the file can be named.
    """
    text = (raw or "").strip()
    if not text:
        return "", ""
    post, dot, profile = text.rpartition(".")
    if not dot:
        post, profile = text, ""
    if not post:
        raise ConfigError(
            f"--post {raw!r} names no post — write POST.PROFILE, for example "
            f"--post coder.dev"
        )
    if not profile and len(profiles) == 1:
        profile = next(iter(profiles))
    return post, profile


def post_for(config: Config, post: str, profile: str = "") -> PostSettings | None:
    """The charter of *post* in *profile*, or None when it is not a post.

    **A post is a role and an agent takes it for a run**, so this lookup is by
    the pair the claim recorded — never by an agent name.  A subagent never
    reads it (a subagent is not a post), and neither does a classic run: it
    took no post, so it has no charter.
    """
    if not post or not profile:
        return None
    found = config.organization.profiles.get(profile)
    if found is None or found.mode != "org":
        return None
    return found.posts.get(post)


def post_refusal(config: Config, post: str, profile: str = "") -> str | None:
    """Why a run may not take `(post, profile)`, or None when it may.

    **No post is classic, and classic is never refused.**  A run that names a
    post is opting into a charter, and the charter must exist: an unknown post
    would run with no principal and no approval rules, which is a
    misconfiguration rather than a lesser mode.  The sentence names the
    profiles and posts that do exist, because the fix is a name in the flag.

    A bare post (`--post coder`) is resolved against the only profile when
    there is one; with several, the profile has to be named, because guessing
    which `coder` was meant is a guess about authority.
    """
    if not post:
        return None
    profiles = config.organization.profiles
    if not profiles:
        return (
            f"--post {post!r} names an organization post, but this home has no "
            f"`organization.profiles:` section"
        )
    if not profile:
        if len(profiles) != 1:
            return (
                f"--post {post!r} needs its profile — write "
                f"--post {post}.PROFILE (known profiles: "
                f"{', '.join(sorted(profiles))})"
            )
        profile = next(iter(profiles))
    found = profiles.get(profile)
    if found is None:
        return (
            f"organization profile {profile!r} is not in this file (known "
            f"profiles: {', '.join(sorted(profiles))})"
        )
    if found.mode != "org":
        return (
            f"organization profile {profile!r} is a legacy classic profile and "
            f"has no posts"
        )
    if post not in found.posts:
        known = ", ".join(sorted(found.posts)) or "(none)"
        return f"organization profile {profile!r} has no post {post!r} (known: {known})"
    return None


#: The default shift when WSL2's mirrored networking shares loopback with
#: Windows.  Windows is the native side and keeps the documented ports; the WSL
#: instance moves, because mirrored mode is the one configuration where the two
#: share loopback — the Windows launcher would otherwise probe, and silently
#: reuse, the servers a WSL instance started.  Two WSL distributions in mirrored
#: mode still share one another's loopback; the shift moves one stack aside, not
#: every stack on the machine.
WSL_MIRRORED_PORT_OFFSET = 100

#: Whether this process already asked the platform.  WSL's networking mode
#: cannot change under a running process, and every server loads this config.
_MIRRORED: bool | None = None


def _is_wsl() -> bool:
    """Whether this Linux is WSL, without starting anything to ask.

    `platform.release()` is the kernel release the kernel reports, and it is the
    same string `/proc/sys/kernel/osrelease` holds.  Reading the proc file made
    an unreadable file the verdict "not WSL", which would silently leave a WSL
    instance on the Windows port set and let the two reuse each other's loopback
    servers (SDD Appendix C).  The release string cannot fail to be read.
    """
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    return "microsoft" in platform.release().lower()


#: Whether this process had to guess the WSL networking mode.  A fact
#: `warnings()` reports, because the guess moves every port of the stack and
#: nothing else says so.
_WSINFO_GUESSED = False


def _loopback0_interface() -> bool:
    """Whether mirrored mode's `loopback0` interface is present.

    **A path that cannot be read is not an absent one.**  Only "no such
    interface" answers `False`; any other failure raises, because reading it
    as NAT would leave a WSL instance on the Windows port set — the collision
    the port offset exists to prevent (SDD Appendix C).
    """
    path = Path("/sys/class/net/loopback0")
    try:
        path.stat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise ConfigError(
            f"cannot read {path}: {exc} — WSL's networking mode decides the "
            "port offset, and an unreadable interface is not evidence of NAT"
        ) from exc
    return True


def _wsl_mirrored() -> bool:
    """Whether WSL's shared loopback is in use.

    `wslinfo --networking-mode` is the platform's own answer and is consulted
    first; `loopback0` is the interface mirrored mode creates, and is the
    fallback for a WSL that predates the tool.  Either is read once per process.

    **An answer that is not one of the two modes is no answer.**  A command
    that cannot run, exits non-zero, or prints neither `nat` nor `mirrored` is
    "could not answer" and goes to the interface — never NAT, which is the
    reading that collides with the Windows stack.

    **The fallback is reported, not silent.**  A wrong mode decides whether the
    whole stack shifts its ports; `warnings()` carries the assumption to
    `slife2 status`, because the failure has no log line of its own.
    """
    global _MIRRORED, _WSINFO_GUESSED
    if _MIRRORED is None:
        mirrored = False
        if _is_wsl():
            try:
                result = subprocess.run(
                    ["wslinfo", "--networking-mode"],
                    capture_output=True,
                    text=True,
                    timeout=_T.timeouts.ready.probe,
                )
            except (OSError, subprocess.SubprocessError):
                result = None
            answer = (
                result.stdout.strip()
                if result is not None and result.returncode == 0
                else ""
            )
            if answer in ("nat", "mirrored"):
                mirrored = answer == "mirrored"
            else:
                _WSINFO_GUESSED = True
                mirrored = _loopback0_interface()
        _MIRRORED = mirrored
    return _MIRRORED


def warnings() -> list[str]:
    """Facts about this process's configuration that need a person's eye.

    `slife2 status` prints these: a guessed WSL networking mode (the ports it
    moves), and a `SLIFE2_LOG_LEVEL` this build cannot read (the detail the
    operator asked for).  Both are the kind of degrade whose only other trace
    is a daemon log nobody is reading.
    """
    found: list[str] = []
    if _WSINFO_GUESSED:
        found.append(
            "WSL networking mode was guessed from /sys/class/net/loopback0 "
            "(`wslinfo --networking-mode` could not answer); the port offset "
            "depends on that guess"
        )
    _, unknown_level = loglevel.configured_level()
    if unknown_level:
        found.append(
            f"SLIFE2_LOG_LEVEL={unknown_level!r} is not a level this build "
            f"knows; logging at INFO"
        )
    return found


def port_offset(value: object | None = None) -> int:
    """How far this instance's ports move: only inside WSL's mirrored mode.

    **The platform decides whether**, and the config decides *how far*.
    `wsl_port_offset` is ignored on Windows, a normal Linux and WSL in NAT
    mode; inside WSL mirrored it defaults to `WSL_MIRRORED_PORT_OFFSET`, and an
    explicit value there — including `0` — is the operator's adjustment for a
    port conflict.
    """
    if not _wsl_mirrored():
        return 0
    if value is None:
        return WSL_MIRRORED_PORT_OFFSET
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"wsl_port_offset: {value!r} is not an integer")
    return value


def _shift_port(port: int, offset: int, where: str) -> int:
    shifted = port + offset
    if not 0 < shifted < 65536:
        raise ConfigError(
            f"{where}: {port} + {offset} = {shifted} is not a port (1-65535); "
            f"adjust wsl_port_offset"
        )
    return shifted


def _with_port_offset(config: Config, offset: int) -> Config:
    """Apply the instance's port shift to the config every process reads.

    **Applied here, in the config loader, and not in the launcher alone.**  A
    server resolves its peers from *its own* config — the agent reads its model
    server's URL from this file, not from an argv — so a shift the launcher kept
    to itself would move the processes' own ports and leave every hop between
    them pointing at the unshifted stack.

    **The MQTT broker is not shifted.**  It is the mesh's rendezvous, not an
    instance endpoint: a WSL stack and a Windows stack that share the broker
    are peers, while the server ports stay apart.  Shifting it made the two
    meshes invisible to one another, which is the opposite of what the broker
    is for.
    """
    if offset == 0:
        return config
    servers = {
        name: replace(
            server, port=_shift_port(server.port, offset, f"servers.{name}.port")
        )
        for name, server in config.servers.items()
    }
    return replace(
        config,
        servers=servers,
        # `AgentSettings.server` is the same object `servers["agent"]` was at
        # build time; replacing the mapping alone would leave the window
        # connecting to the unshifted address while the launcher started the
        # shifted one.
        agent=replace(config.agent, server=servers["agent"]),
        port_offset=offset,
    )


def find_config_path(explicit: str | Path | None = None) -> Path:
    """The config file, which lives *inside* the data directory.

    The directory is the knob — `--data-dir`, or `SLIFE2_DATA_DIR` — because
    everything slife2 keeps belongs to one folder: the config that says what to
    run and the agents whose data it describes.  Naming the config separately
    would mean two answers to "where is this installation?", and the data
    directory would still have to be found another way.

    **A file must be there.**  The config is the machine's description and this
    build has none to substitute for it, so a home without one is refused here,
    naming the directory that was searched, rather than answered with built-in
    defaults (SDD Appendix C).  A path named explicitly is held to the same
    rule, and its own sentence names the path that was asked for.

    **The home's while a call is being served, and this process's otherwise**
    (`slife2.libs.host.paths.home`), which is the difference between the two readers
    of it.  A server loads its own config at start-up and runs on it — that is
    its identity, and no call changes it — while the tools that *edit* a config
    (`model_switch`, the `mcp_*` and `rest-api_*` families) are editing the
    caller's file: a window in one home changing the model must not rewrite the
    config another home is running on.  Start-up and the launcher are outside
    any call, so both get this process's own directory, which is all they ever
    wanted.
    """
    if explicit is not None:
        path = Path(explicit)
        return _config_file(path, f"config file not found: {path}")
    return _config_file(
        home() / DEFAULT_CONFIG_NAME,
        f"no {DEFAULT_CONFIG_NAME} in {home()}: slife2 reads its configuration "
        "from this file and has none built in. Create it — the installer seeds "
        "a home with the shipped one — or point --data-dir at a home that has one.",
    )


def _config_file(path: Path, missing: str) -> Path:
    """*path* if it is a regular file, or the `ConfigError` saying why not.

    **A value that cannot be read is not a value that is absent.**  Only "no
    such file" answers *missing*; a directory sitting where the config should
    be, a stat refused for permission, or a mount that is not answering says
    the thing is there and cannot be read, and is named as that rather than read
    as a home without a config (SDD Appendix C).
    """
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        raise ConfigError(missing) from None
    except OSError as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    if not _stat.S_ISREG(mode):
        raise ConfigError(f"cannot read {path}: it is not a file")
    return path


def _read_mapping_file(path: Path, *, missing_ok: bool = False) -> dict[str, Any]:
    """One config file's top-level mapping, or `{}` for an absent optional one."""
    yaml = YAML(typ="safe")
    try:
        # **Only a null document is an empty one.**  `load(...) or {}` also
        # turned `[]`, `""`, `false` and `0` into `{}`: a file whose top level
        # is not a mapping was then refused by the *next* check with
        # "providers: needs at least one provider", which blames a section for
        # a file that has none.
        document = yaml.load(path)
    except FileNotFoundError as exc:
        if missing_ok:
            return {}
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    except (YAMLError, OSError) as exc:
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    raw = {} if document is None else document

    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")

    return raw


def load(explicit: str | Path | None = None, *, fetch_shared: bool = False) -> Config:
    """Load the config a home runs on, with the machine config beside it.

    A home's file is required; the machine file is optional (its absent
    defaults are the built-in endpoints).  The two become one `Config`: a
    reader asks `config.server(...)` without knowing which file the address
    came from, while **ownership** stays split — a home file that writes a
    machine-level section is refused (SDD §11.1).

    **`fetch_shared` is the CLI's one first read, and nobody else's.**  A home
    whose `organization.source: broker` has no cached document cannot name its
    posts, and the command that is about to claim an agent needs them before the
    peer plugin starts.  The flag lets that read the broker once; every later
    read is a file, and a shared daemon (`load_cached`) never dials from a
    config load.
    """
    path = find_config_path(explicit)
    raw = _read_mapping_file(path)
    machine_path = machine_config_path()
    machine_raw = _read_mapping_file(machine_path, missing_ok=True)
    return _build(
        raw,
        config_dir=path.parent,
        source=path,
        machine_raw=machine_raw,
        machine_source=machine_path,
        fetch_shared=fetch_shared,
    )


#: One file's `(mtime_ns, size)`, or None for an absent optional file.
_Stamp = tuple[int, int] | None


def _stamp(path: Path, *, missing_ok: bool) -> _Stamp:
    """What *path* looked like, or the refusal a failed stat is."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        if missing_ok:
            return None
        raise ConfigError(f"cannot read {path}: no such file") from None
    except OSError as exc:
        # A stat that failed is not a file that changed.  Reading it as one
        # would hand a fresh `Config` to a caller whose whole staleness test is
        # object identity, so the edit would look like it never happened
        # (SDD Appendix C).  `load` reports an unreadable file the same way.
        raise ConfigError(f"cannot read {path}: {exc}") from exc
    return (stat.st_mtime_ns, stat.st_size)


#: What each pair of files looked like when it was read: by canonical
#: `(home file, machine file)`, `((home stamp, machine stamp), doc path, doc
#: stamp, config)`.
#:
#: **One entry per pair, and not one slot, because a process serves more than
#: one home.**  `find_config_path` resolves in the caller's home, so a daemon
#: shared by two data directories reads two `slife2.yaml` — and one slot would
#: thrash between them.  Thrashing is not merely wasteful here: the whole
#: staleness test a reader makes is `config is not self._config`, so a cache
#: that answered with a fresh object on every alternation would look to
#: `LiveProviders`, and to every conversation, like a config that is edited
#: between calls — rebuilding the provider table, its cached SDK clients, and
#: the model a new conversation starts on, every single turn.
#:
#: **The machine file is in the stamp too.**  It is optional (a missing one is
#: the built-in endpoints), but editing it changes `config.server(...)`, the
#: tunnel and the broker for every home — so a home's cached object must be
#: rebuilt when it changes, or a shared plugin would keep serving the old
#: address until restart.
#:
#: **And so is the organization document a broker-sourced home read.**  It is
#: the third level of configuration, and a shared profile edited by the
#: publisher must reach a reader that never touched its own file — the peer
#: plugin rewrites the cache, and this is what makes the next call see it.  The
#: path is stored rather than recomputed: it comes from the namespace the config
#: just parsed, and a config whose file changed is reloaded anyway.
_latest: dict[
    tuple[Path, Path],
    tuple[tuple[_Stamp, _Stamp], Path | None, _Stamp, Config],
] = {}


def load_cached(explicit: str | Path | None = None) -> Config:
    """`load`, re-reading the files only when one changed since the last call.

    **Identity is the staleness test, and that is the whole point.**  While the
    home file and the machine file are untouched this hands back the *same*
    `Config` object, so a reader asks "did an edit happen" with one `is`
    comparison — no watcher, no version counter, no lock.
    `slife2.libs.host.configfile` swaps the home file atomically and never
    writes identical bytes, so both `st_mtime_ns` and `st_size` move on a real
    edit and neither does on a no-op; a local edit by hand is picked up the same
    way, which is the point of caching on the file rather than on a call.  The
    machine file is stat'd on the same path (and a missing one is a stable
    `None`), so creating or editing it reaches the next call.

    A missing home file is a `ConfigError`, exactly as in `load`: there is no
    built-in configuration a home may run on (SDD Appendix C).  A missing
    machine file is the defaults, not an error.  A file that is there but
    cannot be *stat'd* raises, naming the path, rather than being read as
    "changed" and quietly answered with a fresh object (SDD Appendix C).

    **And the answer follows the caller's home, like every other read a shared
    plugin makes.**  `find_config_path` resolves in `slife2.libs.host.paths.home`,
    so a daemon serving two data directories reads two `slife2.yaml` — each
    cached on its own file, which is what keeps "has this config changed?" the
    one `is` comparison its readers rely on rather than a question that a second
    home's traffic keeps answering "yes" to.
    """
    global _latest
    path = find_config_path(explicit)
    machine_path = machine_config_path()
    stamp = (
        _stamp(path, missing_ok=False),
        _stamp(machine_path, missing_ok=True),
    )
    # **The key is the canonical spelling.**  Two clients may reach one home
    # through a symlink, a junction, a `..` or a different case, and this cache
    # is read by identity (`config is not self._config` in
    # `slife2.plugins.llm.server_common.LiveProviders`).  Keyed by the spelling,
    # one home alternating between two spellings would hand back a different
    # object on every call, and the caller would rebuild and retire its SDK
    # client pool for an edit that never happened.  `paths.home_key` is the same
    # rule the conversation key uses — and the machine path is keyed the same
    # way, because an operator can move it through the environment.
    key = (path.resolve(), machine_path.resolve())
    cached = _latest.get(key)
    if cached is not None:
        cached_stamp, document_path, document_stamp, config = cached
        if cached_stamp == stamp and (
            document_path is None
            or _stamp(document_path, missing_ok=True) == document_stamp
        ):
            return config
    config = load(path)
    document_path = config.organization.document_path
    document_stamp = (
        _stamp(document_path, missing_ok=True) if document_path is not None else None
    )
    _latest[key] = (stamp, document_path, document_stamp, config)
    return config


def for_the_call(source: Callable[[], Config] | None, injected: Config) -> Config:
    """The config the call in front of us is served from.

    **A shared server reads the caller's home's file; a server that was handed a
    config keeps it.**  Those are the only two cases and they are one line apart,
    which is why this is a function rather than each server deciding for itself:
    what a process serves is *the world's* configuration (`slife2.libs.host.paths.home`),
    and the one thing that outranks it is a config somebody injected — every test
    in this suite builds its server with one, and a server that went looking for
    a file instead would be a test that reads a developer's own `slife2.yaml`.

    `source` is `load_cached` in production, which is what makes an edit to the
    file — by a model or by hand — reach the *next* call without a restart.  It
    is a callable rather than a flag so that the reader is resolved at the moment
    of use: `load_cached` answers per home (`slife2.libs.host.paths.home`), so the
    same `source` serves every home this process is asked about.
    """
    return injected if source is None else source()


#: Every top-level key `slife2.yaml` may write.  One set rather than the reader's
#: own list, because the same rule holds here as inside a section: a key nobody
#: reads is a switch nobody throws, and a misspelt section name is a refusal at
#: load rather than a section that is silently absent.
_TOP_LEVEL_KEYS = (
    "providers",
    "agent",
    "agent-task",
    "subagent",
    "embeddings",
    "context",
    "tui",
    "tool_load",
    "tool_result",
    "a2ui",
    "organization",
    "mcp",
    "rest-api",
    "cli",
    "skills",
    "media",
    "peer_agent",
)

#: The sections that belong to the machine, not to a home.  The plugins are one
#: set per machine, so their addresses, the one tunnel and the WSL port shift
#: are read from the machine config (`~/.slife2/machine.yaml`) and a home's file
#: that writes one is refused rather than allowed to disagree.
_MACHINE_KEYS = ("servers", "file-tunnel", "wsl_port_offset", "broker")


def _build(
    raw: dict[str, Any],
    config_dir: Path | None = None,
    source: Path | None = None,
    *,
    machine_raw: dict[str, Any] | None = None,
    machine_source: Path | None = None,
    fetch_shared: bool = False,
) -> Config:
    """Assemble a Config from the home mapping and the machine mapping.

    `config_dir` is where a relative `system_prompt` is looked for, so a
    template can sit next to the config that names it.  `source` is the file
    the home mapping was read from, so a refusal names **which** config it is —
    a machine serves several homes, and `slife2.yaml` alone does not say whose.
    `machine_raw` is the machine config's mapping (`servers:`, `file-tunnel:`,
    `wsl_port_offset`), and `machine_source` is the file it came from.

    **A section's refusal is a `ConfigError`.**  The section readers raise
    `SectionError` (``slife2.libs.host.section``), and this is the one boundary
    every section passes through — one conversion rather than one per reader.
    """
    try:
        return _assemble(
            raw,
            config_dir,
            source,
            machine_raw or {},
            machine_source,
            fetch_shared=fetch_shared,
        )
    except SectionError as exc:
        raise ConfigError(str(exc)) from exc


#: One tuple per level of `organization:`; each is also that level's allow-list.
#: There is no `active:`: the profile is the run's choice (`--post post.profile`),
#: and one home may host two agents taking posts from two profiles.
_ORGANIZATION_KEYS = ("profiles", "source", "publish")
_PROFILE_KEYS = ("mode", "mesh", "posts")
_POST_KEYS = ("description", "principal", "approvals")
_MESH_NAMESPACE_KEYS = ("org", "unit")

#: The two places an `organization:` section's profiles may come from.
ORGANIZATION_FILE = "file"
ORGANIZATION_BROKER = "broker"
ORGANIZATION_SOURCES = (ORGANIZATION_FILE, ORGANIZATION_BROKER)


def parse_organization_profiles(
    raw: Any, where: str = "organization.profiles"
) -> dict[str, ProfileSettings]:
    """One `profiles:` mapping, read with the same rules wherever it came from.

    **The file and the broker document are one shape, so they are one reader.**
    A tool publishing profiles and a home writing them under `organization:`
    cannot disagree about what a profile is, and a domain document that this
    build would have refused as a file is refused as a document too.
    """
    try:
        profiles_raw = read_mapping(raw, where)
        profiles: dict[str, ProfileSettings] = {}
        for name, spec in profiles_raw.items():
            name = str(name)
            if not is_profile_name(name):
                raise ConfigError(
                    f"{where}.{name}: {name!r} is not a profile name — a profile "
                    f"is named in `--post POST.PROFILE`, split at its last dot, "
                    f"so it is letters, digits, `_` and `-`"
                )
            profiles[name] = _profile(spec, f"{where}.{name}")
        return profiles
    except SectionError as exc:
        raise ConfigError(str(exc)) from exc


def organization_profiles_mapping(
    profiles: Mapping[str, ProfileSettings],
) -> dict[str, Any]:
    """`profiles:` as the file and the document write it.

    The inverse of `parse_organization_profiles`, kept beside it for the same
    reason: a publisher's payload and a tool's written config are one shape, and
    a second serializer would be a second answer to which empty keys are written.
    """
    written: dict[str, Any] = {}
    for name, profile in profiles.items():
        # `mode: org` is the default and the only live shape; writing it would
        # be a key that says what its absence already says.  The legacy
        # `mode: classic` still travels, because a document read by an older
        # build must still be the profile that build understood.
        entry: dict[str, Any] = {"mode": profile.mode} if profile.mode != "org" else {}
        mesh = {
            key: value
            for key, value in (
                ("org", profile.mesh.org),
                ("unit", profile.mesh.unit),
            )
            if value
        }
        if mesh:
            entry["mesh"] = mesh
        if profile.posts:
            entry["posts"] = {
                post_name: {
                    "description": post.description,
                    **({"principal": post.principal} if post.principal else {}),
                    **({"approvals": dict(post.approvals)} if post.approvals else {}),
                }
                for post_name, post in profile.posts.items()
            }
        written[name] = entry
    return written


def _organization(
    raw: Any,
    *,
    peer_agent: A2ASettings | None = None,
    fetch_shared: bool = False,
) -> OrganizationSettings:
    """The `organization:` section: named profiles of posts.

    **An absent section is no organization**, not an error: a run without
    `--post` is classic, and one that names a post has nothing to take.  The
    section is optional because the classic behavior is the default.

    **`source: broker` reads the domain's document, not this file.**  The pair
    that locates it is `peer_agent.org/unit` — the profile's `mesh:` is inside
    the document, so it cannot be what tells a consumer where to read the
    document from.  The cache is the peer plugin's
    (`organization_doc.cache_path`); a consumer with no cache is refused, and
    the CLI's first run is the one caller that fetches instead (`fetch_shared`).

    **`publish: true` is the other end of the same fact.**  The home's
    `profiles:` are authoritative and the peer plugin keeps them published;
    it cannot also read the document it writes, so the two are refused together
    rather than resolved in one direction.
    """
    if peer_agent is None or not peer_agent.configured:
        # A section may still be a local one; the domain fields stay empty and
        # the broker cases below refuse by name.
        document_org = ""
        document_unit = ""
    else:
        document_org, document_unit = peer_agent.org, peer_agent.unit
    if raw is None:
        return OrganizationSettings(
            document_org=document_org, document_unit=document_unit
        )
    section = read_mapping(raw, "organization")
    if "active" in section:
        # A named refusal rather than the generic unknown-key sentence: this
        # one is a migration, and the fix is a command line, not a profile.
        raise ConfigError(
            "organization.active: a profile is no longer selected in the file — "
            "each run names its own with `--post POST.PROFILE` (for example "
            "`--post coder.dev`), and a run without `--post` is classic"
        )
    refuse_unknown(section, "organization", _ORGANIZATION_KEYS)
    source = (
        read_text(section.get("source"), "organization.source") or ORGANIZATION_FILE
    )
    if source not in ORGANIZATION_SOURCES:
        raise ConfigError(
            f"organization.source: {source!r} is not one of "
            f"{', '.join(ORGANIZATION_SOURCES)}"
        )
    publish = (
        read_switch(section.get("publish"), "organization.publish")
        if "publish" in section
        else False
    )
    if publish and source == ORGANIZATION_BROKER:
        raise ConfigError(
            "organization.publish: a home cannot publish the document it reads "
            "— leave `publish:` out, or set `source: file` and make this home "
            "the domain's publisher"
        )
    if publish and (peer_agent is None or not peer_agent.configured):
        raise ConfigError(
            "organization.publish: needs a `peer_agent:` section — the domain "
            "is a broker and the `{org}/{unit}` namespace it meets in"
        )
    document_path: Path | None = None
    document_publisher = ""
    document_updated_at = ""
    if source == ORGANIZATION_BROKER:
        if "profiles" in section:
            raise ConfigError(
                "organization.profiles: `source: broker` takes its profiles "
                "from the domain's document — remove `profiles:`, or set "
                "`source: file` to describe them here"
            )
        if peer_agent is None or not peer_agent.configured:
            raise ConfigError(
                "organization.source: broker needs a `peer_agent:` section — "
                "the domain is a broker and the `{org}/{unit}` namespace it "
                "meets in"
            )
        org, unit = peer_agent.org, peer_agent.unit
        host, port = peer_agent.broker_host, peer_agent.broker_port
        document_topic = organization_doc.topic(org, unit)
        try:
            document = organization_doc.read_cache(host, port, org, unit)
        except organization_doc.DocumentError as exc:
            raise ConfigError(str(exc)) from exc
        if document is None and fetch_shared:
            try:
                payload = organization_doc.fetch_retained(
                    peer_agent.broker_host,
                    peer_agent.broker_port,
                    document_topic,
                    timeout=organization_doc.fetch_timeout(),
                )
            except organization_doc.DocumentError as exc:
                raise ConfigError(str(exc)) from exc
            if payload is None:
                raise ConfigError(
                    f"organization.source: broker, but there is no organization "
                    f"document at {document_topic} on {peer_agent.address}. "
                    f"Publish one from a home whose `organization:` section sets "
                    f"`publish: true`."
                )
            try:
                document = organization_doc.decode(payload, document_topic)
            except organization_doc.DocumentError as exc:
                raise ConfigError(str(exc)) from exc
            try:
                organization_doc.write_cache(host, port, org, unit, payload)
            except OSError as exc:
                raise ConfigError(
                    f"the organization document at {document_topic} was read, "
                    f"but {organization_doc.cache_path(host, port, org, unit)} "
                    f"could not be written: {exc}"
                ) from exc
        if document is None:
            raise ConfigError(
                f"organization.source: broker, but no organization document is "
                f"cached for {org}/{unit} on {peer_agent.address} at "
                f"{organization_doc.cache_path(host, port, org, unit)}. The peer "
                f"plugin keeps it from {document_topic} on "
                f"{peer_agent.address}; a first run fetches it, so start "
                f"`slife2` again if this home has never been on that domain."
            )
        document_path = organization_doc.cache_path(host, port, org, unit)
        document_publisher = str(document["publisher"])
        document_updated_at = str(document["updated_at"])
        profiles = parse_organization_profiles(
            document["profiles"],
            f"{document_topic} (the domain's organization document)",
        )
    else:
        profiles = parse_organization_profiles(
            section.get("profiles"), "organization.profiles"
        )
    if not profiles:
        raise ConfigError(
            "organization.profiles: needs at least one profile — name one and "
            "take a post from it with `--post POST.PROFILE`"
        )
    return OrganizationSettings(
        profiles=profiles,
        source=source,
        publish=publish,
        document_org=document_org,
        document_unit=document_unit,
        document_path=document_path,
        document_publisher=document_publisher,
        document_updated_at=document_updated_at,
    )


def _profile(raw: Any, where: str) -> ProfileSettings:
    """One profile: an optional mesh namespace and its posts.

    **A profile is a post catalog, and `mode: org` is what a post catalog is.**
    The default is therefore `org`, and `mode: classic` remains only so a file
    written for the old active-profile model still loads: it has no posts and
    no run can take one from it.
    """
    section = read_mapping(raw, where)
    refuse_unknown(section, where, _PROFILE_KEYS)
    mode = read_text(section.get("mode"), f"{where}.mode") or "org"
    if mode not in ("classic", "org"):
        raise ConfigError(f"{where}.mode: {mode!r} is not classic or org")
    if mode == "classic":
        # **A classic profile is the current behavior.**  A mesh override or a
        # post would be a fact nothing in classic reads; refusing them by name
        # is the difference between a switch that does nothing and a mistake.
        for key in ("mesh", "posts"):
            if key in section:
                raise ConfigError(
                    f"{where}.{key}: a classic profile has no {key} — set "
                    f"{where}.mode: org to use the organization model"
                )
    posts_raw = read_mapping(section.get("posts"), f"{where}.posts")
    posts: dict[str, PostSettings] = {}
    for name, spec in posts_raw.items():
        name = str(name)
        if not is_member_name(name):
            raise ConfigError(
                f"{where}.posts.{name}: {name!r} is not a post name — a post is "
                f"named in `_approve` and in `--post POST.PROFILE`, so it is "
                f"letters, digits, `_`, `.` and `-`"
            )
        posts[name] = _post(spec, f"{where}.posts.{name}")
    mesh = (
        _mesh_namespace(section.get("mesh"), f"{where}.mesh")
        if "mesh" in section
        else MeshNamespace()
    )
    return ProfileSettings(mode=mode, mesh=mesh, posts=posts)


def _post(raw: Any, where: str) -> PostSettings:
    """One post's charter; a description is the one thing it cannot do without."""
    section = read_mapping(raw, where)
    refuse_unknown(section, where, _POST_KEYS)
    description = read_text(section.get("description"), f"{where}.description")
    if not description:
        raise ConfigError(
            f"{where}: a post needs a description — the card and the prompt show it"
        )
    principal = read_text(section.get("principal"), f"{where}.principal") or ""
    return PostSettings(
        description=description,
        principal=principal,
        approvals=_approvals(section.get("approvals"), f"{where}.approvals"),
    )


def _approvals(raw: Any, where: str) -> dict[str, str]:
    """A post's approval rules: class -> machine/human, plus `default`."""
    if raw is None:
        return {}
    section = read_mapping(raw, where)
    found: dict[str, str] = {}
    for name, value in section.items():
        key = str(name).strip()
        if not key:
            raise ConfigError(f"{where}: an approval class needs a name")
        level = read_text(value, f"{where}.{key}")
        if level not in APPROVAL_LEVELS:
            raise ConfigError(
                f"{where}.{key}: {level!r} is not machine or human — an "
                f"approval level is one of those two words"
            )
        found[key] = level
    return found


def _mesh_namespace(raw: Any, where: str) -> MeshNamespace:
    """A profile's optional mesh namespace; an empty half inherits `peer_agent:`."""
    section = read_mapping(raw, where)
    refuse_unknown(section, where, _MESH_NAMESPACE_KEYS)
    return MeshNamespace(
        org=read_text(section.get("org"), f"{where}.org") or "",
        unit=read_text(section.get("unit"), f"{where}.unit") or "",
    )


def _assemble(
    raw: dict[str, Any],
    config_dir: Path | None = None,
    source: Path | None = None,
    machine_raw: dict[str, Any] | None = None,
    machine_source: Path | None = None,
    *,
    fetch_shared: bool = False,
) -> Config:
    base = default_config()
    machine = machine_raw or {}
    machine_path = machine_source or machine_config_path()
    # **The machine-level sections are not a home's to write.**  The plugins are
    # one set per machine (`launcher._reuse`), so a per-home copy of their
    # addresses, the one tunnel or the WSL shift could only disagree; the
    # refusal names the file that owns them.
    for key in _MACHINE_KEYS:
        if key in raw:
            raise ConfigError(
                f"{source if source is not None else DEFAULT_CONFIG_NAME}: `{key}` is "
                f"machine-level; move it to {machine_path} (or set SLIFE2_MACHINE_CONFIG)"
            )
    refuse_unknown(
        raw, str(source) if source is not None else DEFAULT_CONFIG_NAME, _TOP_LEVEL_KEYS
    )
    refuse_unknown(machine, str(machine_path), _MACHINE_KEYS)

    servers = dict(base.servers)
    for name, spec in read_mapping(machine.get("servers"), "servers").items():
        if name not in LOCAL_SERVERS and name not in API_BACKENDS:
            raise ConfigError(
                f"servers.{name}: not a server this system runs "
                f"(known: {', '.join(LOCAL_SERVERS)}, {', '.join(API_BACKENDS)})"
            )
        servers[str(name)] = _server(
            spec, servers.get(str(name), ServerSettings()), f"servers.{name}"
        )

    # **`providers:` is required, and an empty one is refused.**  There is no
    # built-in provider: the file is the description, and a file that names no
    # provider describes a machine with no models.  `providers: {}` is refused as
    # well, because an empty section is a statement, and the statement is "none".
    providers_raw = dict(read_mapping(raw.get("providers"), "providers"))
    # **The default model is a key of the providers it names.**  `default:`
    # sits beside the table it chooses from; it is taken out before the entries
    # are built, because every other key here is a provider name.
    nested_default = providers_raw.pop("default", None)
    if nested_default is not None and not isinstance(nested_default, str):
        raise ConfigError("providers.default: expected a `provider/model` reference")
    if not providers_raw:
        raise ConfigError(
            "providers: needs at least one provider — the file is the machine's "
            "description, and there is no built-in provider to run on without one"
        )
    providers = {
        str(name): _provider(spec, str(name)) for name, spec in providers_raw.items()
    }

    # **`server` is not a key of `agent:`** — it comes from `servers:`, where
    # every process's address lives — so the base carries the one this config
    # just read and `_agent_fields` declares the section's own two keys.
    agent = parse_section(
        raw.get("agent"),
        "agent",
        replace(base.agent, server=servers["agent"]),
        _agent_fields(config_dir),
    )

    # **A name in both sections is refused rather than resolved**, and this is
    # the only place both are known: each is read by the plugin that owns it, so
    # neither can check the other.  Both would become one entry called
    # `{name}__{tool}` in the model's tool list, so which of the two won would be
    # invisible at every point a person could look.
    mcp = _mcp_servers(raw)
    rest_apis = _rest_servers(raw)
    for name in rest_apis:
        if name in mcp:
            raise ConfigError(
                f"rest-api.{name}: already configured under `mcp:`; the two "
                f"would collide as tool names"
            )
    # **A document source's name is not an entry's either.**  The hub merges a
    # plugin's rows under these names, and an `mcp:` entry with the same one
    # would shadow it: the hub drops one of the two declarations, and if the
    # document plugin happened to fail that refresh the entry's whole-list
    # merge replaced the playbook or command rows.  The management tools
    # refuse the name; a hand edit reaches the loader, so the refusal is here.
    reserved = {
        SKILLS_SOURCE: "the skills plugin files its rows under it",
        CLI_SOURCE: "the cli plugin files its rows under it",
        JOB_SOURCE: "the jobs plugin files the model's code under it",
    }
    for section_name, entries in (("mcp", mcp), ("rest-api", rest_apis)):
        for name in entries:
            if name in reserved:
                raise ConfigError(
                    f"{section_name}.{name}: {reserved[name]}; an entry with this "
                    f"name would shadow that source — choose another name"
                )

    # **The subagent network is parsed first, because the remote one's broker
    # defaults from it.**  A machine has one broker by default — the local one,
    # which `subagent:` has to name — and a remote mesh that says nothing about
    # where to meet meets *there*: the two networks are two namespaces on one
    # address rather than two machines, and a file that had to write the same
    # host:port twice could write two different ones by accident.  A
    # `peer_agent:` section that names a broker keeps it (`--a2a-broker`, somebody else's,
    # likewise: it is applied inside `_a2a`, after this).
    # **The local broker is one per machine**, like the plugins: the subagent
    # network is this machine's own, and a per-home address could only put two
    # homes on two brokers while their subagents believe they share one.  The
    # machine file names it.  **`peer_agent:` is not that broker** — the global
    # mesh may meet somewhere else, so its own `broker:` stays a home key and
    # defaults to the local one when the section names none.  `--a2a-broker` is
    # still the per-session override for somebody else's.
    machine_broker_host, machine_broker_port = _read_local_broker(
        machine.get("broker"), "broker"
    )
    broker_host = machine_broker_host or base.subagent.network.broker_host
    broker_port = machine_broker_port or base.subagent.network.broker_port
    subagent = _subagent(
        raw.get("subagent"),
        base.subagent,
        broker=(broker_host, broker_port),
    )
    peer_agent = _a2a(
        raw.get(PEER_AGENT_KEY),
        base.peer_agent,
        override=A2A_BROKER_ENV_VAR,
        default_address=(broker_host, broker_port),
    )
    # **The peer network is parsed before the organization**, because a
    # broker-sourced organization is read from that network's document and the
    # `{org}/{unit}` in `peer_agent:` is its address.  The override below runs
    # after: a profile's `mesh:` is *in* the document, so it names where the
    # mesh meets, never where the document is read from.
    organization = _organization(
        raw.get("organization"),
        peer_agent=peer_agent,
        fetch_shared=fetch_shared,
    )
    # **The profile that names the remote mesh's namespace is the run's, not
    # the file's.**  `peer_agent.org/unit` is the domain's rendezvous — where
    # the organization document is read from, and what an agent with no post
    # meets — while a profile's `mesh:` is applied per member by the peer
    # plugin from the claim (`--post post.profile`).  One home can host two
    # agents whose posts meet in two namespaces, so a loader-time override
    # would have to choose one for both.  The subagent network is untouched:
    # its unit is the agent's name.
    config = Config(
        servers=servers,
        providers=providers,
        mcp=mcp,
        rest_apis=rest_apis,
        cli=_cli_tools(raw),
        skills=_skills(raw),
        agent=agent,
        agent_task=_agent_task(raw.get("agent-task"), base.agent_task),
        subagent=subagent,
        context=_context(raw.get("context"), base.context),
        tui=_tui(raw.get("tui"), base.tui),
        tool_load=_tool_load(raw.get("tool_load"), base.tool_load),
        tool_result=_tool_result(raw.get("tool_result"), base.tool_result),
        a2ui=_a2ui(raw.get("a2ui"), base.a2ui),
        organization=organization,
        embeddings=_embeddings(raw.get("embeddings")),
        media=_media(raw.get("media"), base.media),
        file_tunnel=_file_tunnel(machine.get("file-tunnel"), base.file_tunnel),
        peer_agent=peer_agent,
        default=str(nested_default or first_reference(providers_raw)),
    )
    return _with_port_offset(config, port_offset(machine.get("wsl_port_offset")))


def _agent_fields(config_dir: Path | None) -> tuple[Field, ...]:
    """The `agent:` section's three keys.

    A function rather than a tuple because `system_prompt` is a path resolved
    against the file that named it.  `server` is not a key here: it comes from
    `servers:`, where every process's address lives.
    """
    return (
        Field(
            "max_iterations",
            read_int,
            check=bound(
                lambda count: count >= 0,
                "{value} is not an iteration count — leave the key out or "
                "write 0 for no cap",
            ),
        ),
        Field(
            "compact_at",
            read_number,
            check=bound(
                lambda fraction: 0 <= fraction <= 1,
                "{value} is not a window fraction (0 <= compact_at <= 1)",
            ),
        ),
        Field(
            "system_prompt",
            lambda value, where: _template(value, where, config_dir),
        ),
    )


def _template(value: Any, where: str, config_dir: Path | None) -> Any:
    """`agent.system_prompt` as a template file, refused if it is not there.

    A relative path is looked for beside the config that named it — the useful
    place for a prompt somebody is editing — and a path that is not there is a
    config mistake refused once at load rather than on every turn.
    """
    raw = read_text(value, where)
    if raw is None:
        return None
    path = Path(raw)
    if not path.is_absolute():
        path = (config_dir / path) if config_dir else path
    if not path.is_file():
        raise SectionError(f"{where}: no such template: {path}")
    return str(path)


def _cap(what: str) -> Check:
    """A cap of at least one — the bound both `max_running:` keys share.

    Zero is refused rather than accepted as "none": a cap of zero is a tool the
    model can see, can call, and can never be answered by, which is a
    configuration nobody wants and a failure that would arrive as a refusal
    rather than as the config mistake it is.
    """
    return bound(
        lambda count: count >= 1,
        f"{{value}} would refuse every {what} — set at least 1, or leave the "
        f"section out",
    )


def _read_broker_host(value: Any, where: str) -> Any:
    """A broker's host, stripped of the brackets a pasted IPv6 address carries.

    The same fold `broker_address` makes for the flag: a broker's host is an
    address, and `[::1]` and `::1` are one machine.
    """
    host = read_text(value, where)
    if host is not None and host.startswith("[") and host.endswith("]"):
        return host[1:-1]
    return host


#: A `broker:` mapping, through the same loader one level down: an unknown key
#: in a nested mapping is the same mistake, and `broker: localhost:1883` written
#: as a scalar is refused with the section's name rather than by a `str`
#: object's `.get` failing somewhere further down.
_BROKER_FIELDS: tuple[Field, ...] = (
    Field("host", _read_broker_host),
    Field(
        "port",
        read_int,
        check=bound(
            lambda port: 0 < port < 65536,
            # **The flag refused this and the file did not.**  `broker_address`
            # refuses `host:0` and `host:70000` for `--a2a-broker`, and the
            # section that overrides is written in the same shape but was read
            # straight through, so `broker: {port: 0}` loaded and the mesh
            # dialled `localhost:0` at every start.  Zero is the value that
            # costs the most and reads the least like a mistake: nobody binds
            # this end, so it is a connection to a port no process can hold, and
            # the dial hangs until its timeout rather than failing on the line
            # that named it.
            "{value} is not a port (1-65535); leave it out for the default",
        ),
    ),
)


def _read_broker(value: Any, where: str) -> tuple[Any, Any]:
    """A `broker:` mapping, into `(host, port)`; a half not written is absent."""
    found = read_section(value, where, _BROKER_FIELDS)
    return found.get("host"), found.get("port")


def _read_broker_provider(value: Any, where: str) -> None:
    """A `provider:` naming the one broker this build speaks, and nothing stored.

    **The key is a constraint, not a setting.**  It exists so a file cannot name
    a broker this build does not implement and be answered by a mesh that is
    silently off — the same rule `file_tunnel.default` states (SDD §12.1): a
    name in a file a person edits is either one this build has or a mistake to
    report.  With exactly one accepted name there is nothing for the settings to
    carry, so the reader answers None and `parse_section` leaves the dataclass
    alone.
    """
    name = read_text(value, where)
    if name is None:
        return None
    if name != _BROKER_PROVIDER:
        raise SectionError(
            f"{where}: {name} is not a broker this build speaks to (the only "
            f"one is {_BROKER_PROVIDER}); leave the key out, or leave the "
            f"section out to stay off the mesh"
        )
    return None


#: The machine config's `broker:` section: the local broker's address **and the
#: provider that speaks it**.  The provider is a machine fact here — the local
#: network has one broker implementation, shared by every home — while
#: `peer_agent.broker:` keeps the plain address (its provider sits on the
#: section, because the global broker is the section's own connection).
_LOCAL_BROKER_FIELDS: tuple[Field, ...] = (
    Field("provider", _read_broker_provider),
    *_BROKER_FIELDS,
)


def _read_local_broker(value: Any, where: str) -> tuple[Any, Any]:
    """The machine's local `broker:`, into `(host, port)`; the provider checked."""
    found = read_section(value, where, _LOCAL_BROKER_FIELDS)
    return found.get("host"), found.get("port")


#: The keys either mesh section reads.  `peer_agent:` and `subagent:` are two
#: namespaces on one broker (`Net`), so a `provider:`/`broker:`/`org:` means the
#: same thing in both; `unit:` is the remote one's alone and `max_running:` the
#: local one's, so each section adds those from its own tuple.
def _refuse_machine_broker(value: Any, where: str) -> None:
    """`subagent.broker:` — the local broker moved to the machine config.

    **`peer_agent.broker:` is not this key.**  The remote mesh may meet on a
    global broker somewhere else; the local subagent network is one broker on
    this machine, shared by every home, so its address is the machine's.
    """
    raise SectionError(
        f"{where}: `broker:` is machine-level; put the local broker in the "
        f"machine config (`~/.slife2/machine.yaml`, or `SLIFE2_MACHINE_CONFIG`). "
        f"`peer_agent:` keeps its own broker — that one may be global"
    )


def _refuse_machine_provider(value: Any, where: str) -> None:
    """`subagent.provider:` — the local broker's implementation is the machine's.

    The remote section keeps its `provider:` because that broker is the global
    mesh's connection; the local one is the machine's single broker, and its
    implementation belongs beside its address in the machine config.
    """
    raise SectionError(
        f"{where}: `provider:` is machine-level; put it in the machine "
        f"config's `broker:` section (`~/.slife2/machine.yaml`, or "
        f"`SLIFE2_MACHINE_CONFIG`). `peer_agent:` keeps its own provider"
    )


_PROVIDER_FIELD = Field("provider", _read_broker_provider)
_ORG_FIELD = Field("org", read_text)
_BROKER_FIELD = Field("broker", _read_broker, attrs=("broker_host", "broker_port"))

#: `unit:` is the remote namespace's second segment.  The local network refuses
#: it: a subagent mesh is one per agent, so its unit is the agent's own name and
#: there is nothing a written one could be right about.
_UNIT_FIELD = Field("unit", read_text)


def _refuse_unit(value: Any, where: str) -> Any:
    """`subagent.unit:` — refused with the reason, not as an unknown key.

    Read as an override it would be a knob that cannot be right, and read as
    nothing at all it would be a key an operator wrote and nobody told them
    about, which is the failure this module refuses everywhere.
    """
    raise SectionError(
        f"{where}: {value!r} is not a setting — a subagent network is one mesh "
        f"per agent, so its unit is the agent's own name (the org is this "
        f"network's, and may be written to group meshes)"
    )


#: The local network's section: a cap, the mesh namespace it groups its members
#: by, and the one key it takes only to say there is nothing it could mean.  Its
#: `broker:` is the machine's (`_refuse_machine_broker`): one local broker serves
#: every home.
_SUBAGENT_FIELDS: tuple[Field, ...] = (
    Field("max_running", read_int, check=_cap("subagent the model names")),
    Field("provider", _refuse_machine_provider),
    Field("broker", _refuse_machine_broker),
    _ORG_FIELD,
    Field("unit", _refuse_unit),
)

#: The remote network's: the mesh keys plus the namespace's unit.  **Its
#: `broker:` is its own**, because the global mesh may meet somewhere else; it
#: defaults to the machine's local broker when the section names none.
_PEER_AGENT_FIELDS: tuple[Field, ...] = (
    _PROVIDER_FIELD,
    _BROKER_FIELD,
    _ORG_FIELD,
    _UNIT_FIELD,
)


def _a2a(
    raw: Any,
    base: A2ASettings,
    *,
    override: str = "",
    default_address: tuple[str, int] | None = None,
) -> A2ASettings:
    """The `peer_agent:` section, defaulted — and the one place `configured` is set.

    **`default_address` is what a broker key left out means**, and it is the
    caller's rather than this function's: a machine meets its own subagents
    somewhere, and a remote mesh that does not say where it meets meets there —
    one address, two namespaces, and no second host:port to keep in step.  It is
    threaded in rather than read here because which section is parsed first is
    the caller's order, and a fallback that reached for `config.subagent` from
    inside this function would make the two sections' parse order load-bearing
    in a place nothing states it.

    **`override` names an environment variable only the remote section is
    given.**  The local network's broker is this machine's own and is the file's
    to say (`--a2a-broker` names somebody else's, and a subagent has no business
    on one); passing it here and not in `_subagent` is the whole of that rule.

    **Absent means off**, so the built-in answer comes back with
    `configured=False` and the plugin opens no mesh.  The shape is `broker:`
    nested with `host` and `port` under it, so a config file that already says
    where the broker is needs no rewriting.

    **`--a2a-broker` is applied here, after the file**, so the flag wins over the
    section it is an override of and everything downstream sees one answer.  It
    cannot *make* a mesh where the section was left out: the section's presence is
    the switch, and a flag that turned it on would be a second way of saying the
    same thing — so on a machine with no `peer_agent:` the flag is refused, by
    name, rather than answered with a mesh nobody asked the file for.
    """
    # **Read through the parameter, which is the whole of who gets it.**  Naming
    # the environment variable here would make the parameter dead and send
    # `--a2a-broker` to *both* networks: the local mesh would be dialled at
    # somebody else's broker, and its own broker would no longer be started.  A
    # subagent has no business on anybody else's broker.
    override = os.environ.get(override, "").strip() if override else ""
    if raw is None:
        # **The override is not a section.**  The env var is process-wide, and a
        # shared daemon loads every home's config: failing here made one home's
        # `--a2a-broker` refuse every *other* home's file, which has no
        # `peer_agent:` section because it is not on the mesh.  The command
        # that owns the flag refuses it against its own config instead
        # (`slife2.main`), which is the only file the operator asked about.
        return base
    if default_address is not None:
        base = replace(
            base, broker_host=default_address[0], broker_port=default_address[1]
        )
    settings = replace(
        parse_section(raw, PEER_AGENT_KEY, base, _PEER_AGENT_FIELDS),
        configured=True,
        overridden=bool(override),
    )
    if override:
        host, port = broker_address(override)
        settings = replace(
            settings, broker_host=host, broker_port=port, overridden=True
        )
    return settings


def _agent_task(raw: Any, base: AgentTaskSettings) -> AgentTaskSettings:
    """The `agent-task:` section, defaulted — one number, and it has to be real."""
    return parse_section(raw, "agent-task", base, _AGENT_TASK_FIELDS)


_AGENT_TASK_FIELDS: tuple[Field, ...] = (
    Field("max_running", read_int, check=_cap("task the model starts")),
)


def _subagent(
    raw: Any,
    base: SubagentSettings,
    *,
    broker: tuple[str, int] | None = None,
) -> SubagentSettings:
    """The `subagent:` section, defaulted — a cap and a network.

    **The broker is the machine's**, so the section's `org` is the only mesh
    key it carries; a written `broker:` is refused by `_refuse_machine_broker`.
    The cap is this section's own key and lands on the section, and the rest
    lands on the network.

    **A `unit:` is refused rather than ignored** — `_refuse_unit` says why there
    is nothing it could mean — which is the one key the two sections take
    differently.
    """
    if broker is not None:
        base = replace(
            base,
            network=replace(base.network, broker_host=broker[0], broker_port=broker[1]),
        )
    if raw is None:
        return base
    found = read_section(raw, "subagent", _SUBAGENT_FIELDS)
    return SubagentSettings(
        max_running=found.pop("max_running", base.max_running),
        network=replace(base.network, configured=True, **found),
    )


def _autoload_keeps_the_required_set(names: tuple[str, ...], where: str) -> None:
    """**The autoload list has to keep the names the system works by.**

    `REQUIRED_AUTOLOAD` is the set a request cannot run without — a harness pair
    naming a tool the request does not declare is a 400 the model could not
    avoid — so a config that drops one is refused here rather than at that turn.
    Writing the section without `autoload` keeps the default set; writing it
    adds to the required set only by being a superset, never by replacing it.
    """
    if any(not name.strip() for name in names):
        raise SectionError(f"{where}: a tool name cannot be blank")
    missing = [name for name in REQUIRED_AUTOLOAD if name not in names]
    if missing:
        raise SectionError(
            f"{where}: missing {', '.join(missing)} — the system works by "
            f"these, so they must stay in the list"
        )


_TOOL_LOAD_FIELDS: tuple[Field, ...] = (
    Field(
        "threshold",
        read_int,
        # A threshold of zero is a tool list that is always empty, which is not
        # a configuration to accept quietly: the model would have `tool_search`
        # and no way to keep what it found.
        check=bound(
            lambda count: count >= 1,
            "{value} would evict every tool the model loads, leaving it a "
            "search it cannot keep",
        ),
    ),
    Field("autoload", read_list, check=_autoload_keeps_the_required_set),
)


def _tool_load(raw: Any, base: ToolLoadSettings) -> ToolLoadSettings:
    """The `tool_load:` section, defaulted."""
    return parse_section(raw, "tool_load", base, _TOOL_LOAD_FIELDS)


def _migrated_to_bytes(value: Any, where: str) -> Any:
    """`tool_result.tokens:` — the key's old name, with the sentence that says so.

    Declared as a field so it is refused with that sentence rather than as an
    unknown key: the operator's file is one release behind, and the reason is
    what tells them what to write.
    """
    raise SectionError(
        f"{where} is now `tool_result.bytes` — the bound is a size, not a token "
        f"budget; 32 KiB is 32768, or leave the section out"
    )


_TOOL_RESULT_FIELDS: tuple[Field, ...] = (
    # `tokens` first, so a file that still says it gets the migration sentence
    # rather than a bound about `bytes`.
    Field("tokens", _migrated_to_bytes),
    Field(
        "bytes",
        read_int,
        # A budget below the window's own address is a reader that can return no
        # line at all and a truncation that can keep no head: the model is left
        # with a marker naming a file it is not allowed to read.
        check=bound(
            lambda size: size >= MIN_TOOL_RESULT_BYTES,
            "{value} is smaller than the window's own address — set at least "
            f"{MIN_TOOL_RESULT_BYTES} (the default is "
            f"{DEFAULT_TOOL_RESULT_BYTES}), or leave the section out",
        ),
    ),
)


def _tool_result(raw: Any, base: ToolResultSettings) -> ToolResultSettings:
    """The `tool_result:` section, defaulted."""
    return parse_section(raw, "tool_result", base, _TOOL_RESULT_FIELDS)


def _a2ui(raw: Any, base: A2uiSettings) -> A2uiSettings:
    """The `a2ui:` section, defaulted — a catalog name/path and a size bound."""
    return parse_section(raw, "a2ui", base, _A2UI_FIELDS)


_A2UI_FIELDS: tuple[Field, ...] = (
    Field("catalog", read_text),
    Field(
        "max_bytes",
        read_int,
        # A surface below a kilobyte cannot hold a form's labels and a button;
        # the bound exists to keep a surface off an unbounded notification, not
        # to make a useful one impossible.
        check=bound(
            lambda size: size >= 1024,
            "{value} is smaller than a usable surface — set at least 1024, "
            "or leave the section out",
        ),
    ),
)


def _media(raw: Any, base: MediaSettings) -> MediaSettings:
    """The `media:` section.  Absent is empty, and empty is a working system.

    **Refused rather than skipped**, which is right for where the parsing
    happens.  A plugin that read the section itself at call time would have to
    skip a bad entry — refusing would take the whole plugin down over one
    provider.  Here the config is parsed once, at load,
    where this project's rule is that the loader is the judge: a `media:` entry
    naming no model is a typo worth refusing before anything is asked of a
    provider, and the file a person reads is the file that would have to be
    fixed either way.
    """
    settings = parse_section(raw, "media", base, _MEDIA_FIELDS)
    # **A default is a name, and a name that resolves to nothing is refused.**
    # The loader is the judge (this module's rule), so a stale or wrong-kind
    # `defaults:` entry fails here, naming the section — not at a provider,
    # where it would have been silently replaced by the first model of the kind
    # and paid for.
    for kind, reference in settings.defaults.items():
        try:
            settings._named(reference, kind)
        except ConfigError as exc:
            raise ConfigError(f"media.defaults.{kind}: {exc}") from exc
    return settings


def _media_providers(value: Any, where: str) -> dict[str, MediaProviderSettings]:
    """The `media.providers:` table — one endpoint each, keyed by its name."""
    return {
        str(name): _media_provider(spec, str(name))
        for name, spec in read_mapping(value, where).items()
    }


def _media_defaults(value: Any, where: str) -> dict[str, str]:
    """The `defaults:` table — one `provider/model` per kind of media."""
    defaults: dict[str, str] = {}
    for kind, written in read_mapping(value, where).items():
        kind = str(kind)
        if kind not in MEDIA_KINDS:
            raise SectionError(
                f"{where}.{kind}: not a kind of media (known: {', '.join(MEDIA_KINDS)})"
            )
        reference = read_text(written, f"{where}.{kind}")
        if reference is not None:
            defaults[kind] = reference
    return defaults


_MEDIA_FIELDS: tuple[Field, ...] = (
    Field("providers", _media_providers),
    Field("defaults", _media_defaults),
)


def _file_tunnel(raw: Any, base: FileTunnelSettings) -> FileTunnelSettings:
    """The `file-tunnel:` section.

    **Every name is checked against this build's providers**, and a malformed
    shape is refused the same way: both are mistakes in a file a person edits,
    and the module refuses both at load rather than at the call that finds them.
    `default:` cannot degrade to another provider — which tunnel a machine
    publishes through is the operator's decision, not a default to fall back on.
    """
    return parse_section(raw, "file-tunnel", base, _FILE_TUNNEL_FIELDS)


def _tunnel_providers(value: Any, where: str) -> dict[str, dict]:
    """The tunnel providers' own options, kept as written.

    **Its entries are options, not schemas**: a binary name, a host, a protocol
    — vendor words that belong to the tunnel rather than to this project, and
    read by the provider that understands them (`slife2.plugins.file_tunnel.providers`).
    A typed field per option would put three vendors' vocabulary in this module
    and change it every time a tunnel learns a flag.

    **A reference is kept as written**, and resolved by `options_for` when the
    provider is about to be started: `${VAR}` here is a token or a binary path,
    and the process that understands the option is the one that should pay its
    lookup — not every server that loads this file.
    """
    known = ", ".join(sorted(KNOWN_TUNNEL_PROVIDERS))
    providers: dict[str, dict] = {}
    for name, spec in read_mapping(value, where).items():
        if str(name) not in KNOWN_TUNNEL_PROVIDERS:
            raise SectionError(f"{where}.{name}: not a tunnel provider; known: {known}")
        if not isinstance(spec, dict):
            raise SectionError(
                f"{where}.{name}: expected a mapping of that provider's own "
                f"options (`{name}: {{}}` is a complete entry)"
            )
        providers[str(name)] = {
            str(key): defer_secret(one) for key, one in spec.items()
        }
    return providers


_FILE_TUNNEL_FIELDS: tuple[Field, ...] = (
    Field(
        "default",
        read_text,
        attrs="active",
        check=bound(
            lambda name: name in KNOWN_TUNNEL_PROVIDERS,
            "{value} is not a tunnel provider; known: "
            + ", ".join(sorted(KNOWN_TUNNEL_PROVIDERS)),
        ),
    ),
    Field("providers", _tunnel_providers),
)


#: The refusal sentence for a provider that has a key and nowhere to send it.
#:
#: **One sentence, because it is one mistake.**  Every provider here — chat,
#: embedding, media — is a base URL and a key, and a key with no URL makes the
#: SDK fall back to its **own** default host: the key goes to somebody else's
#: server, and for a chat provider the whole conversation goes with it.  The
#: reason is identical in the three places, so the sentence is written once;
#: what varies is only the prefix naming the entry (`Field.required` completes
#: it) and whether the conversation travels alongside the key.
#:
#: It was three copies, and they had already drifted — two said "client" and
#: one "SDK" for the same fallback, and the third was added *after* a review
#: noticed the check was missing entirely from the chat providers, which is
#: what a sentence in two places that a third caller cannot reach looks like.
_NEEDS_BASE_URL = (
    "needs `base_url` — without one the SDK sends this provider's key{also} to "
    "its own default host"
)

#: The chat family's, where the conversation travels with the key.
_NEEDS_BASE_URL_CHAT = _NEEDS_BASE_URL.format(also=" and the conversation")
#: The two families whose request carries the key alone.
_NEEDS_BASE_URL_ONLY = _NEEDS_BASE_URL.format(also="")


def _media_url(value: Any, where: str) -> Any:
    """An endpoint, with the trailing slash a copy-paste leaves off."""
    url = read_text(value, where)
    return url.rstrip("/") if url is not None else None


_MEDIA_NEEDS_MODELS = (
    "needs `models` — a provider with no model is a key and an endpoint "
    "nobody can ask for anything"
)


def _media_models(value: Any, where: str) -> tuple[MediaModelSettings, ...]:
    """A provider's `models:` list — what this endpoint can be asked for."""
    if not isinstance(value, list) or not value:
        raise SectionError(f"{where}: {_MEDIA_NEEDS_MODELS}")
    return tuple(_media_model(entry, where) for entry in value)


_MEDIA_PROVIDER_FIELDS: tuple[Field, ...] = (
    Field(
        "api",
        read_text,
        # `api` is a *wire*, not a brand: it selects the adapter that speaks to
        # this endpoint, and a name with no adapter behind it is refused here
        # rather than silently falling back to another one at the first call.
        required="needs `api` — the wire adapter that speaks to this endpoint",
    ),
    Field("base_url", _media_url, required=_NEEDS_BASE_URL_ONLY),
    Field("models", _media_models, required=_MEDIA_NEEDS_MODELS),
    Field("api_key", read_scalar, attrs="api_key_ref"),
)


def _media_provider(raw: Any, name: str) -> MediaProviderSettings:
    """One `media.providers:` entry: an endpoint, a key and what it can do."""
    return MediaProviderSettings(
        name=name,
        **read_section(raw, f"media.providers.{name}", _MEDIA_PROVIDER_FIELDS),
    )


def _media_params(value: Any, where: str) -> dict[str, Any]:
    """`params:` is the model's own vocabulary — kept as written."""
    return {str(key): one for key, one in read_mapping(value, where).items()}


_MEDIA_MODEL_FIELDS: tuple[Field, ...] = (
    Field("model", read_text, required="an entry needs `model`"),
    Field(
        "kind",
        read_text,
        required="an entry needs `kind` — one of " + ", ".join(MEDIA_KINDS),
        # `kind` is checked here rather than at the call: an entry whose kind
        # nothing knows is a model no tool can ever ask for, and finding that
        # out at load is the difference between a typo and a capability that
        # quietly does not exist.
        check=bound(
            lambda kind: kind in MEDIA_KINDS,
            "`kind` must be one of " + ", ".join(MEDIA_KINDS) + " — not {value!r}",
        ),
    ),
    Field("params", _media_params),
    Field("voice", read_text),
)


def _media_model(raw: Any, where: str) -> MediaModelSettings:
    """One entry of a provider's `models:` list."""
    return MediaModelSettings(**read_section(raw, where, _MEDIA_MODEL_FIELDS))


def _tui(raw: Any, base: TuiSettings) -> TuiSettings:
    """The `tui:` section, defaulted — the window's display mode."""
    return parse_section(raw, "tui", base, _TUI_FIELDS)


_TUI_FIELDS: tuple[Field, ...] = (
    Field(
        "display",
        read_text,
        check=bound(
            lambda mode: mode in ("classic", "live"),
            "{value!r} is not a display mode — write `classic` or `live`",
        ),
    ),
)


def _context(raw: Any, base: ContextSettings) -> ContextSettings:
    """The `context:` section, defaulted and bounded.

    **The ceiling is a fraction of the window, within (0, 1].**  A fraction above
    one is a budget larger than the window it is a fraction of.  An absent
    section is the default, as everywhere else; an *explicit* zero is refused
    rather than read as absent, because `read_number` keeps a written zero.
    """
    return parse_section(raw, "context", base, _CONTEXT_FIELDS)


def parse_context_settings(raw: Any) -> ContextSettings:
    """A `context:` section standing on its own, defaulted and bounded.

    **One reader for the section, two files that write it.**  `slife2.yaml` reads
    it through `_context` with the rest of the home's config; the development
    research config (`context.yaml`, `slife2.lab.context_config`) reads its own
    `context:` section through this function, so a bound or a bad value is the
    same sentence in both.  An absent section (`None`) is the defaults.
    """
    return _context(raw, ContextSettings())


_CONTEXT_FIELDS: tuple[Field, ...] = (
    Field(
        "policy",
        read_text,
        check=bound(lambda name: bool(name.strip()), "{value!r} is not a policy name"),
    ),
    Field(
        "ceiling",
        read_number,
        check=bound(
            lambda fraction: 0 < fraction <= 1,
            "{value} is not a window fraction (0 < ceiling <= 1)",
        ),
    ),
    Field(
        "recall_page_limit",
        read_int,
        check=bound(lambda page: page >= 1, "{value} recalls nothing"),
    ),
    # **A cosine is a similarity in [0, 1]**, so `min_similarity: 2` is a gate
    # nothing can pass — and it would recall nothing from the meaning leg
    # *silently*, since a keyword hit is exempt and the turn would simply run
    # on less context than the operator asked for.
    Field(
        "min_similarity",
        read_number,
        check=bound(
            lambda score: 0 <= score <= 1,
            "{value} is not a similarity (0-1)",
        ),
    ),
    Field(
        "keyword_weight",
        read_number,
        check=bound(lambda weight: weight >= 0, "{value} is negative"),
    ),
    Field(
        "rerank_min_score",
        read_number,
        check=bound(
            lambda score: 0 <= score <= 1,
            "{value} is not a score (0-1)",
        ),
    ),
)


def _embeddings(raw: Any) -> EmbeddingsSettings:
    """The `embeddings:` section, which a file must have.

    **Required, and there is no built-in one.**  A file that left the section
    out used to run the built-in local embedder — bge-m3 on `127.0.0.1:17347`,
    an endpoint the file never named and the machine may not have.  The section
    is the only place a vector's identity comes from (the address, the model,
    the width), so it is stated like the providers are (SDD §4.1).  A section
    that *is* there may not be empty, for the same reason: there is no
    configuration in which a store runs without an embedding model.

    **A `default` this config does not define is refused, naming the providers
    that do exist.**  It used to fall back to the first provider, so vectors
    came from an endpoint nobody chose and the index's recorded identity
    changed underneath — a name the config does not define is not a vote for
    the first name that does (SDD Appendix C).  A section that names no
    `default` still takes the first, which is the designed default and not a
    substitution.
    """
    if raw is None:
        raise ConfigError(
            "embeddings: is required — slife2 stores vectors from the provider "
            "this section names, and there is no built-in embedder to run on "
            "without one"
        )

    settings = parse_section(
        raw, "embeddings", EmbeddingsSettings(), _EMBEDDINGS_FIELDS
    )
    if not settings.active:
        # Naming none is the designed default: the first provider, not a
        # substitution for a name that does not exist.
        settings = replace(settings, active=next(iter(settings.providers)))
    elif settings.active not in settings.providers:
        known = ", ".join(sorted(settings.providers))
        raise SectionError(
            f"embeddings.default: {settings.active!r} is not a configured "
            f"provider; it has: {known}"
        )
    return settings


_EMBEDDINGS_NEEDS_PROVIDERS = (
    "needs at least one provider — there is no mode in which slife2 stores "
    "turns it cannot search semantically"
)


def _embedding_providers(
    value: Any, where: str
) -> dict[str, EmbeddingProviderSettings]:
    """The `embeddings.providers:` table — one endpoint each."""
    entries = read_mapping(value, where)
    if not entries:
        raise SectionError(f"{where}: {_EMBEDDINGS_NEEDS_PROVIDERS}")
    return {
        str(name): _embedding_provider(spec, str(name))
        for name, spec in entries.items()
    }


_EMBEDDINGS_FIELDS: tuple[Field, ...] = (
    Field(
        "providers",
        _embedding_providers,
        required=_EMBEDDINGS_NEEDS_PROVIDERS,
    ),
    Field("default", read_text, attrs="active"),
)


def _embedding_provider(raw: Any, name: str) -> EmbeddingProviderSettings:
    """One `embeddings.providers:` entry: an OpenAI-compatible endpoint.

    Its address is required, and not only its key.  That closes a real hole
    rather than a hypothetical one: an entry carrying a key
    with nowhere to send it makes the OpenAI client fall back to its **own**
    default host, which means the key and every document in the history are
    posted to somebody else's server.
    """
    return EmbeddingProviderSettings(
        name=name,
        **read_section(raw, f"embeddings.providers.{name}", _EMBEDDING_PROVIDER_FIELDS),
    )


_EMBEDDING_PROVIDER_FIELDS: tuple[Field, ...] = (
    Field("base_url", read_text, required=_NEEDS_BASE_URL_ONLY),
    Field(
        "model",
        read_text,
        required="needs `model` — the id sent as `model` on /embeddings",
    ),
    Field("api_key", read_scalar, attrs="api_key_ref"),
    Field("rerank_model", read_text),
)


#: The proxy a `rest-api:` entry is expanded into when it does not name a command
#: of its own: an OpenAPI document in, an MCP server out.  Both halves are what
#: the ecosystem actually publishes — there is no other well-known tool that
#: does this — and keeping them in one place is what lets the *hub* stay
#: ignorant of REST entirely.
OPENAPI_PROXY_COMMAND = "uvx"
OPENAPI_PROXY_ARGS = ("mcp-openapi-proxy",)

#: The environment the proxy reads, under the names the proxy knows.
OPENAPI_SPEC_URL = "OPENAPI_SPEC_URL"
OPENAPI_SERVER_URL = "SERVER_URL_OVERRIDE"
OPENAPI_API_KEY = "API_KEY"


def _mcp_servers(raw: dict[str, Any]) -> dict[str, ToolServerSettings]:
    """The `mcp:` section, as upstreams: an MCP server written out."""
    return {
        str(name): _tool_server(spec, str(name))
        for name, spec in read_mapping(raw.get("mcp"), "mcp").items()
    }


def _rest_servers(raw: dict[str, Any]) -> dict[str, ToolServerSettings]:
    """The `rest-api:` section, as upstreams: a REST API *expanded* into one.

    `spec:` becomes the `uvx mcp-openapi-proxy` command that serves it, which is
    done here rather than by the plugin that holds it: turning a declarative
    entry into a runnable command is the config layer's business, and a plugin
    that did it would have to learn a second entry shape to validate.

    **The two sections are checked against each other and kept apart.**  Both
    would become one entry called `{name}__{tool}` in the model's tool list, so a
    name in both is refused rather than resolved — and they are two mappings
    rather than one because each is read by the plugin that owns it.
    """
    return {
        str(name): _rest_api(spec, str(name))
        for name, spec in read_mapping(raw.get("rest-api"), "rest-api").items()
    }


def _tool_server(raw: Any, name: str) -> ToolServerSettings:
    """One `mcp:` entry, through the canonical `McpConfig`.

    The parser here is `slife2.libs.host.tool_config.load_mcp`'s; what remains
    is the projection onto `ToolServerSettings` and the secret deferral the
    runtime settings need.  The same object is what `mcp_get` returns and
    `mcp_set` accepts, so a typo is one refusal rather than three.
    """
    try:
        cfg = load_mcp(raw, where=f"mcp.{name}")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return ToolServerSettings(
        name=name,
        description=cfg.description,
        command=cfg.command or "",
        args=tuple(cfg.args or ()),
        env=_deferred_secrets(cfg.env, f"mcp.{name}.env"),
        url=cfg.url or "",
        headers=_deferred_secrets(cfg.headers, f"mcp.{name}.headers"),
        cwd=cfg.cwd,
        enabled=cfg.enabled,
    )


def _deferred_secrets(raw: Any, where: str) -> dict[str, str]:
    """A section's mapping, with ``${VAR}`` kept for the process that uses it.

    The entries this reads are loaded by every server process but consumed by
    one: a tool server's are dialled by the gateway
    (`slife2.clients.gateway.mcp_config`), a skill's are handed over by the
    skills plugin (`SkillSettings.resolved_env`).  Resolving at load would make
    the whole stack pay for credentials only that one uses — and a keyring that
    refuses would fail every load on the machine, including `slife2 down`.
    """
    return {
        str(key): defer_secret(value) for key, value in read_mapping(raw, where).items()
    }


def _rest_api(raw: Any, name: str) -> ToolServerSettings:
    """One `rest-api:` entry, expanded into the stdio upstream that serves it.

    Two spellings, one mechanism.  Writing `spec:` gets the standard proxy
    (an OpenAPI document in, an MCP server out) with the three environment
    variables it reads filled in from this entry; writing `command:` gets
    whatever proxy you have, for the cases the standard one does not cover — a
    pinned version, a private fork, a spec that needs an argument.

    What is *not* available is neither: an entry with no `spec` and no `command`
    describes a REST API nobody can reach, and finding that out at load says so
    once instead of on every turn.
    """
    if not isinstance(raw, dict):
        raise SectionError(f"rest-api.{name}: expected a mapping")

    command = read_text(raw.get("command"), f"rest-api.{name}.command")
    spec = read_text(raw.get("spec"), f"rest-api.{name}.spec")
    if command is None and spec is None:
        raise SectionError(
            f"rest-api.{name}: needs `spec` (the OpenAPI document's URL or "
            f"path) or an explicit `command`"
        )

    if command is None:
        # The declarative form goes through the canonical object — the same one
        # `rest_api_get` / `rest_api_set` use.  The `command:` form below is a
        # different spelling, with a proxy of one's own, and keeps its own reader.
        try:
            cfg = load_rest_api(raw, where=f"rest-api.{name}")
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        env: dict[str, Any] = {
            OPENAPI_SPEC_URL: cfg.spec,
            **_deferred_secrets(cfg.env, f"rest-api.{name}.env"),
        }
        args = (*OPENAPI_PROXY_ARGS, *(cfg.args or ()))
        if cfg.base_url:
            env[OPENAPI_SERVER_URL] = cfg.base_url
        if cfg.api_key:
            env[OPENAPI_API_KEY] = defer_secret(cfg.api_key)
        return ToolServerSettings(
            name=name,
            kind="rest",
            description=cfg.description,
            command=OPENAPI_PROXY_COMMAND,
            args=args,
            env=env,
            cwd=cfg.cwd,
            enabled=cfg.enabled,
        )

    # **A key this form does not read is refused, not ignored.**  The `command:`
    # branch builds its environment by hand, so a misspelt `base-url` would load
    # cleanly and then let the proxy call the host the spec names — a mistake
    # nothing reports.  The declarative branch gets this from `load_rest_api`'s
    # own model; the field tuple below is the same judgement for the spelling
    # that has no model.
    found = read_section(raw, f"rest-api.{name}", _REST_COMMAND_FIELDS)
    env = dict(found.get("env") or {})
    # These two are the proxy's, and they are written from the entry rather than
    # into `env:` because they are what the entry is *about*: which API, and
    # where, is not an environment variable a person should have to spell.
    if base_url := found.get("base_url"):
        env[OPENAPI_SERVER_URL] = base_url
    if (key := found.get("api_key")) is not None:
        env[OPENAPI_API_KEY] = key
    return ToolServerSettings(
        name=name,
        kind="rest",
        description=found.get("description", ""),
        command=found["command"],
        args=found.get("args", ()),
        env=env,
        cwd=found.get("cwd", ""),
        enabled=found.get("enabled", True),
    )


def _spec_needs_the_declarative_form(value: Any, where: str) -> Any:
    """`spec:` on an entry that also names a `command:` — two spellings at once.

    A `command:` entry carries its spec in `args:` or `env:`, and a `spec:`
    beside it is a key this form does not read: the proxy would call whatever
    the command says with nothing reporting the spec the operator wrote.
    """
    raise SectionError(
        f"{where}: belongs to the declarative form — a `command:` entry carries "
        f"its spec in `args:` or `env:`"
    )


def _deferred_secret(value: Any, where: str) -> Any:
    """One ``${VAR}`` value, kept as written until the process that uses it."""
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        raise SectionError(f"{where}: expected a scalar, got {type(value).__name__}")
    return defer_secret(value)


_REST_COMMAND_FIELDS: tuple[Field, ...] = (
    Field("command", read_text),
    Field("args", read_list),
    Field("env", _deferred_secrets),
    Field("base_url", read_text),
    Field("api_key", _deferred_secret),
    Field("cwd", read_text),
    Field("description", read_text),
    Field("enabled", read_switch),
    # Declared rather than unknown, so an entry that writes both spellings is
    # told which one owns the spec instead of being handed a list of keys.
    Field("spec", _spec_needs_the_declarative_form),
)


def _cli_tools(raw: dict[str, Any]) -> dict[str, CliToolSettings]:
    """The `cli:` section — programs already on this machine, by name.

    Absent means empty rather than an error, like every other section here: a
    config written before this existed still loads, and there is a configuration
    in which slife2 runs with no external command at all — which is the one it
    ships with.
    """
    return {
        str(name): _cli_tool(spec, str(name))
        for name, spec in read_mapping(raw.get("cli"), "cli").items()
    }


def _cli_tool(raw: Any, name: str) -> CliToolSettings:
    """One `cli:` entry, through the canonical `CliConfig`.

    Only `command` is required, and it is required loudly.  An entry naming no
    program is not a disabled entry — it is one that can never work, and saying
    so at load names the entry once instead of failing at every call.

    The parser is `slife2.libs.host.tool_config.load_cli`'s; `cli_get` and
    `cli_set` read and write the same object.
    """
    try:
        cfg = load_cli(raw, where=f"cli.{name}")
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    return CliToolSettings(
        name=name,
        command=cfg.command,
        description=cfg.description,
        install=cfg.install,
        source=cfg.source,
        enabled=cfg.enabled,
    )


def _skills(raw: dict[str, Any]) -> dict[str, SkillSettings]:
    """The `skills:` section — what each playbook in `<data>/skills/` is given.

    Absent means empty, like every other section, and there is no requirement
    that a name here exist on disk: the directory is the truth about what is
    installed (`slife2.plugins.skills.playbooks`), and an entry for a skill somebody has not put
    in the folder yet is a key waiting for its lock rather than a mistake.

    **An entry that is not a mapping is refused**, as it is in every other
    section that holds entries (`_cli_tools`, `_tool_server`).  Read as an empty
    enabled entry it dropped the operator's key with nothing said, and the model
    later ran a playbook that died on the credential this section exists to
    supply (SDD Appendix C).
    """
    entries = read_mapping(raw.get("skills"), "skills")
    return {str(name): _skills_entry(spec, str(name)) for name, spec in entries.items()}


def _skills_entry(spec: Any, name: str) -> SkillSettings:
    """One `skills:` entry — the environment it is handed, and its switch.

    **An entry that is not a mapping is refused**, as it is in every other
    section that holds entries (`_cli_tools`, `_tool_server`).  Read as an empty
    enabled entry it dropped the operator's key with nothing said, and the model
    later ran a playbook that died on the credential this section exists to
    supply (SDD Appendix C).  A `null` entry is that case: `read_section` reads
    an absent *section* as empty, and an entry written with nothing is a mistake
    rather than an absent one.
    """
    if not isinstance(spec, dict):
        raise SectionError(f"skills.{name}: expected a mapping")
    return parse_section(spec, f"skills.{name}", SkillSettings(), _SKILL_FIELDS)


_SKILL_FIELDS: tuple[Field, ...] = (
    # Deferred, and resolved by `SkillSettings.resolved_env` in the skills
    # plugin: the section is loaded by every process and used by one.
    Field("env", _deferred_secrets),
    Field("enabled", read_switch),
)


def first_reference(providers: Mapping[str, Any], reference: str = "") -> str:
    """The `provider/model` *reference* names, read off the raw `providers:` mapping.

    **A provider named alone means its first model**, the reading `Config.resolve`
    gives `default:` and `--model`; and no reference at all is the fallback
    `default:` gets when the file names none — the first model of the first
    provider that has one, or `""`.

    **Raw dicts, because that is what both callers hold.**  The loader defaults
    `default:` while it still has the file's mapping, and the agent's model tools
    re-read the section after each edit so the answer reflects the file rather
    than the config they booted with.  One function over that shape is what keeps
    those two readings of the rule from drifting.
    """
    if reference:
        name, slash, model_id = reference.partition("/")
        if slash and model_id:
            return reference
        model_id = _first_model(providers.get(name))
        return f"{name}/{model_id}" if model_id else reference
    for name, entry in providers.items():
        model_id = _first_model(entry)
        if model_id:
            return f"{name}/{model_id}"
    return ""


def _first_model(entry: Any) -> str:
    """The `model:` of a raw `providers:` entry's first model, or `""`."""
    models = entry.get("models") if isinstance(entry, dict) else None
    if isinstance(models, list) and models and isinstance(models[0], dict):
        return str(models[0].get("model") or "")
    return ""


def _server_host(value: Any, where: str) -> Any:
    """A host, read stripped and refused unless it is a bare address.

    **The padding is not part of the host.**  A quoted `" localhost "` — an
    easy paste — passed `is_loopback_host`, which strips before judging, and
    then built `http:// localhost :24000/mcp`, which is not an URL anything can
    dial; `read_text` strips, so the address and the judgement are about the
    same string.

    **A `/` is refused**, because it moves the path into the address and the
    port is then not there at all: `host: 0.0.0.0/x`.

    **An IPv6 literal is allowed**, because a loopback address is exactly what
    `_loopback` asks for and `::1` is one; `ServerSettings.url` brackets it.
    Anything else with a colon is still a host that cannot be parsed, and is
    refused here with the field's own sentence.
    """
    host = read_text(value, where)
    if host is None:
        return None
    if "/" in host:
        raise SectionError(
            f"{where}: {host!r} is not a host — a `/` belongs in `path:`"
        )
    if ":" in host:
        try:
            ipaddress.ip_address(host)
        except ValueError:
            raise SectionError(
                f"{where}: {host!r} is not a host — an IPv6 address or `localhost`"
            ) from None
    return host


def _loopback(host: str, where: str) -> None:
    """**Loopback is the security boundary, not a default.**

    A bind on `0.0.0.0` reads as "make it reachable" and lets the network call
    `job_set`, `mcp_set`, `model_set` — arbitrary code and configuration edits —
    with no credential.  The broker refuses wildcards for its own listener
    (`slife2.plugins.a2a.broker`); this is the same rule for every server.
    """
    if not is_loopback_host(host):
        raise SectionError(
            f"{where}: {host!r} is not loopback — {LOOPBACK_BOUNDARY}; "
            f"use `localhost` or a loopback address"
        )


def _server_path(value: Any, where: str) -> Any:
    """An endpoint path, which has to start with `/`.

    **The third field, and the one that was copied through.**  `path: mcp` was
    accepted and `ServerSettings.url` concatenates the two halves with nothing
    between them: the endpoint became `http://127.0.0.1:24005mcp`, whose *port*
    is the string `24005mcp`.  Nothing raised at load — the typo arrived as a
    `ValueError` out of the start-up loop, after some servers were already up
    and running.
    """
    path = read_text(value, where)
    if path is not None and not path.startswith("/"):
        raise SectionError(
            f"{where}: {path!r} is not a path — the endpoint is the address and "
            f"the path together, so it has to start with `/`"
        )
    return path


_SERVER_FIELDS: tuple[Field, ...] = (
    Field("host", _server_host, check=_loopback),
    Field(
        "port",
        read_int,
        # Refused rather than defaulted: a port is how the launcher finds this
        # server again — it probes the address it decided before starting
        # anything — so `port: 0` would bind whatever the kernel liked and then
        # be probed at a port nobody is on.
        check=bound(
            lambda port: 0 < port < 65536,
            "{value} is not a port (1-65535); leave it out for this server's default",
        ),
    ),
    Field("path", _server_path),
)


def _server(raw: Any, default: ServerSettings, where: str) -> ServerSettings:
    """One `servers:` entry — where one process listens, defaulted from its row."""
    return parse_section(raw, where, default, _SERVER_FIELDS)


def _provider_models(value: Any, where: str) -> dict[str, ModelSettings]:
    """A provider's `models:` list, validated against the canonical object."""
    if not isinstance(value, list) or not value:
        raise SectionError(f"{where}: needs a non-empty `models:` list")
    models: dict[str, ModelSettings] = {}
    for entry in value:
        try:
            cfg = load_model(entry, where=where)
        except ValueError as exc:
            raise SectionError(str(exc)) from exc
        if cfg.model in models:
            raise SectionError(f"{where}.{cfg.model}: the model is listed twice")
        models[cfg.model] = _model_settings(cfg)
    return models


_PROVIDER_FIELDS: tuple[Field, ...] = (
    Field(
        "api",
        read_text,
        required="needs `api` — the wire protocol this provider speaks",
        check=bound(
            lambda api: api in API_BACKENDS,
            "{value} is not an api this build speaks; known: "
            + ", ".join(API_BACKENDS),
        ),
    ),
    # The entries before the endpoint: a model entry missing its own `model:` is
    # the more specific mistake, and a file with both that and no endpoint
    # should name the model.
    Field("models", _provider_models, required="needs a non-empty `models:` list"),
    Field("base_url", read_text, required=_NEEDS_BASE_URL_CHAT),
    Field("api_key", read_scalar, attrs="api_key_ref"),
)


def _provider(raw: Any, name: str) -> ProviderSettings:
    """One `providers:` entry: a wire protocol, an endpoint and its models."""
    found = read_section(raw, f"providers.{name}", _PROVIDER_FIELDS)
    found.setdefault("api_key_ref", "")
    return ProviderSettings(**found)


def _model_settings(cfg: ModelConfig) -> ModelSettings:
    """The runtime's view of one canonical model config.

    **The one place `compat` is flattened.**  The file and the model-facing
    object spell it nested; the adapters read the four values directly, so this
    is a projection and not a second definition.  `None` becomes `""` for the
    two string fields, which is how `ModelSettings` spells "absent".
    """
    return ModelSettings(
        model=cfg.model,
        name=cfg.name,
        reasoning=cfg.reasoning,
        input=tuple(cfg.input),
        context_window=cfg.context_window,
        max_tokens=cfg.max_tokens,
        temperature=cfg.temperature,
        top_p=cfg.top_p,
        thinking=cfg.compat.thinking or "",
        stream_usage=cfg.compat.stream_usage or "",
        store=cfg.compat.store,
        cache_control=cfg.compat.cache_control or "",
    )


__all__ = [
    "A2UI_SERVER_NAME",
    "AGENT_SERVER_NAME",
    "AGENT_TASK_SERVER_NAME",
    "API_BACKENDS",
    "API_SERVER_NAMES",
    "CABINET_SERVER_NAME",
    "CLI_SERVER_NAME",
    "CONTEXT_SERVER_NAME",
    "DEFAULT_AGENT",
    "DEFAULT_CONFIG_NAME",
    "EMBEDDINGS_SERVER_NAME",
    "JOB_SERVER_NAME",
    "LOCAL_SERVERS",
    "MCP_TOOLS_SERVER_NAME",
    "MEDIA_KINDS",
    "MEDIA_SERVER_NAME",
    "MODEL_TOOL",
    "PLUGINS",
    "RESTAPI_TOOLS_SERVER_NAME",
    "SKILLS_SERVER_NAME",
    "TOOLHUB_SERVER_NAME",
    "WECHAT_SERVER_NAME",
    "AgentSettings",
    "AgentTaskSettings",
    "A2uiSettings",
    "CliToolSettings",
    "Config",
    "ConfigError",
    "ContextSettings",
    "EmbeddingProviderSettings",
    "EmbeddingsSettings",
    "MediaModelSettings",
    "MediaProviderSettings",
    "MediaSettings",
    "ModelSettings",
    "Plugin",
    "ProviderSettings",
    "ServerSettings",
    "SkillSettings",
    "ToolLoadSettings",
    "ToolResultSettings",
    "ToolServerSettings",
    "TuiSettings",
    "default_config",
    "find_config_path",
    "for_the_call",
    "load",
    "load_cached",
    "parse_context_settings",
    "resolve_secret",
]
