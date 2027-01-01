# slife2

[中文](README.zh-CN.md) · [Changelog](CHANGELOG.md)

**slife2 is a terminal-based general-purpose AI agent.** It runs a conversation
with a language model, exposes tools to that model over the Model Context
Protocol (MCP), and reaches the outside world through local plugin processes.
The terminal window is only a client: the agent loop, the tool hub, the model
backends, memory, and every capability are MCP servers that slife2 starts and
shares.

It doubles as a **context-engineering research and experimentation platform**.
Context engineering is a tree of surfaces in `context.yaml` — each surface
defining and selecting its own policy, with no overall context policy — and
the `slife2.lab.*` tools make it observable and measurable: rebuild traces,
offline counterfactual replay, relevance-labeled recall metrics, paired
statistics, and a live eval matrix over named policies running through the real
turn pipeline. The lab is the same agent, not a separate mode: experiments use
the same config surface and the same turn pipeline production runs.

This file is the user manual. The design is in [SDD.md](SDD.md). Every statement
here is something a reader can act on; an explanation that does not change what
a reader does belongs in the design document.

**Contents**

- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Command-line interface](#command-line-interface)
- [Using the terminal UI](#using-the-terminal-ui)
- [Interactive surfaces (A2UI)](#interactive-surfaces-a2ui)
- [Configuration](#configuration)
- [Context engineering lab](#context-engineering-lab)
- [Capabilities](#capabilities)
- [Data locations](#data-locations)
- [Development](#development)
- [Known limitations](#known-limitations)
- [License](#license)

### Terminology

| Term | Meaning |
|---|---|
| **Plugin** | One of slife2's own MCP servers, started and shared by the launcher. An external MCP server is not a plugin. |
| **Agent** | An identity named by `--agent NAME`. One name has one live holder per machine. |
| **Conversation id** | `(agent, subagent)`: the identity a call is for. |
| **Conversation** | One agent's own history, or one of its subagents'. |
| **Turn** | One exchange: the input, the model's answer, and the tool calls it made. |
| **Plan** | The model's list of steps for one conversation, stored beside it and replayed every turn. |
| **Channel** | Where a message arrived: `tui`, `wechat`, `peer_agent:<peer>`, `peer_agent_group:<group>:<sender>`, `agent:<name>`, `subagent:<name>`, `subagent_group:<group>:<sender>`, `agent-task:<name>`, or `async-tool:<name>`. |
| **Marker** | The machine-readable prefix a sender adds to a message, e.g. `[Wechat:{…}]`. Stored with the message, removed only for display. |
| **Family** | A plugin that owns one configuration section or folder and declares its rows to the hub. |
| **Catalogue** | Every tool, playbook, job, and command the model may discover. |
| **Job** | One Python function in `jobs/`, exposed as the tool `job__<name>`. |
| **Dump** | A tool output stored whole in the cabinet because it was too large for the conversation. |
| **Home** | A data directory: configuration (`slife2.yaml`, `context.yaml`), skills, jobs, agents. |
| **Runtime directory** | The machine-wide records, locks, and logs of the shared servers. |

## Requirements

- **Python 3.13 or newer**
- **[uv](https://docs.astral.sh/uv/)** for dependency management and execution

slife2 is tested on Windows, macOS, and Linux.

### SQLite extension support

The vector index is a SQLite extension (`sqlite-vec`), and the interpreter must
be able to load extensions. Windows and Linux builds normally can. On macOS,
neither uv's managed CPython nor Apple's `/usr/bin/python3` can; use Homebrew's:

```bash
brew install python@3.13
uv venv --python "$(brew --prefix python@3.13)/bin/python3.13"
uv sync
```

Without extension loading the database cannot be opened, no plugin starts, and
the first command fails with `this Python's sqlite3 cannot load extensions`.

### External programs (required when configured)

Every program named by a configured server, tunnel, or skill is required. The
installer provides each one at the user level and stops with the configuration
entry named when a program is unavailable.

A `cli:` entry is the exception: its `install:` line is a prompt, not an
instruction. When such a program is missing and the installer cannot provide it,
the run prints that line at the end and still succeeds. A `cli:` entry with no
`install:` line is still required.

| Program | Named by | Provided by the installer |
|---|---|---|
| `mosquitto` | `a2a_peer_agent:` / `a2a_subagent:` broker | A broker already on `127.0.0.1:1883` is used; otherwise Debian/Ubuntu packages unpack under `~/.local`, macOS uses Homebrew, and Windows uses a running broker or prints the manual command. |
| `cloudflared` | `file-tunnel.providers.cloudflare` | The official binary in `~/.local/bin` (or `%LOCALAPPDATA%\slife2\tools`); Homebrew on macOS |
| `ssh` | `file-tunnel.providers.localhost.run` | The system OpenSSH client |
| `npx` | `mcp:` entries with `command: npx` | The official Node.js LTS archive under `~/.local/lib/nodejs` (or `%LOCALAPPDATA%\slife2\tools\node`); its packages download on first use |
| `uvx` | `mcp:` entries with `command: uvx`, and `rest-api:` entries | uv |
| `yt-dlp` | `cli:yt-dlp` | `uv tool install yt-dlp` |
| `browser-harness` | `cli:browser-harness` | `uv tool install --python 3.12 browser-harness` |

A skill may also declare programs in its header (`requires.bins`); those are
required as well. The included `baidu-search` skill, for example, declares
`python3`. On Windows, `python3` comes from uv's `--default` launchers in
`%USERPROFILE%\.local\bin`.

## Installation

### One-click installation

macOS or Linux:

```bash
curl -fsSL https://raw.githubusercontent.com/juzcn/slife2/main/scripts/install.sh | bash
```

Windows 10/11 (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -Command "irm https://raw.githubusercontent.com/juzcn/slife2/main/scripts/install.ps1 | iex"
```

The command downloads the latest `main`, installs slife2 into an isolated
environment, and installs the external programs the **shipped** configuration
requires. Data and configuration live in `~/.slife2`; binaries and libraries in
`~/.local` (`%LOCALAPPDATA%\slife2` on Windows). Running it again upgrades.

An already-open shell keeps the `PATH` it started with; the installer's last
lines print the `source` line to run, or open a new terminal.

Python 3.13 is installed only when the machine has none; `uv python upgrade 3.13`
moves it to a newer patch. The installer seeds the bundled `skills/` and `jobs/`
into the data directory, **overwriting files of the same name**; a skill or job
you added under another name stays untouched. `slife2.yaml`
and `context.yaml` follow the release: when the shipped copy changes, your
current file is renamed to `slife2-deprecated.yaml` or `context-deprecated.yaml`
and the shipped one takes its place. What the installer installs is read from
the **shipped** `slife2.yaml` (with its `context.yaml`) and `machine.yaml`,
never your home's file: an upgrade does not depend on your edits. The machine
config follows the release too: when the shipped copy changes, your current
file is renamed to `machine-deprecated.yaml` and the shipped one takes its
place.

From a source checkout, run the installer there:

```bash
./scripts/install.sh
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install.ps1
```

`scripts\install.cmd` also starts the installer. A source directory uses its own
`slife2.yaml` and `.venv`.

| Option | Meaning |
|---|---|
| `--dry-run` | Report the planned actions. |
| `--help` | Show usage and options. |

To uninstall:

```bash
curl -fsSL https://raw.githubusercontent.com/juzcn/slife2/main/scripts/install.sh | bash -s -- uninstall
```

```powershell
powershell -ExecutionPolicy Bypass -Command "& ([scriptblock]::Create((irm https://raw.githubusercontent.com/juzcn/slife2/main/scripts/install.ps1))) uninstall"
```

`uninstall` removes the components the installer added; components that were
present before installation stay. A component that could not be removed stays
recorded, and a later `uninstall` retries it.

### Manual installation

```bash
git clone https://github.com/juzcn/slife2.git
cd slife2
uv sync
```

Store the API key of the provider you intend to use, in the OS keyring through
`credstore` or as an environment variable:

```bash
uv run credstore set DEEPSEEK_API_KEY
# or
export DEEPSEEK_API_KEY=...
```

`slife2.yaml` and `context.yaml` beside it are required — there is no built-in
configuration or context policy. The installer seeds both shipped files into a
new home; a checkout uses the `slife2.yaml` and `context.yaml` beside its code.
The machine-level file `machine.yaml` is seeded beside the default home
(`~/.slife2/machine.yaml`) only when absent; a checkout reads its own
`machine.yaml`.

### Docker

A container distribution is built from a checkout. It runs the project's own
installer and uses the shipped `slife2.yaml` unchanged.

```bash
docker build -f docker/Dockerfile -t slife2:local .
```

The image runs as the non-root user `slife2`; its checkout and data directory
are `/opt/slife2`, and its runtime directory is
`/home/slife2/.slife2/runtime`. It is about 3 GB because it contains the
programs the full configuration names.

The image has no OS keyring, so its keys are environment variables. The build
runs the same `scripts/install.sh` as a host install, so its log lists every
credential the shipped configuration names; write those into an env file and
pass it with `--env-file` (not `-e KEY=...`, which puts the value in the process
table). Run one prompt and exit:

```bash
docker run --rm -it --env-file slife2.env \
  slife2:local 'Use the shell tool to run pwd and report the output.'
```

Or start the agent headless and keep it running:

```bash
docker run --rm -it --env-file slife2.env slife2:local
```

Keys are environment variables, not command-line arguments. A mounted
`slife2.yaml` whose values are literals is the other supported source. Mount
`/opt/slife2/agents` and `/home/slife2/.slife2` if conversations and logs
should outlive the container. See [docker/README.md](docker/README.md) for the
credential setup, the one-shot prompt, and the container-specific notes.

## Quick start

After the one-click installer, the dependencies are synced and `credstore` is
installed. Set the key and start the window:

```bash
credstore set DEEPSEEK_API_KEY
slife2
```

From a source checkout, start it with `uv run slife2`. A manual installation
starts one step earlier:

```bash
uv sync
uv run credstore set DEEPSEEK_API_KEY
uv run slife2
```

`slife2` starts the MCP servers the configuration needs, reuses any already
running, opens the terminal UI, and stops the servers when the last instance
exits.

```bash
slife2 status    # what this configuration's servers are doing
slife2 down      # stop them
```

## Command-line interface

```text
slife2 [COMMAND] [OPTIONS]

Commands:
  run       Ensure the servers are available, then run the TUI (default).
  status    Report what each server named by the configuration is doing.
  down      Stop the servers named by the configuration.
  logs      Read a server's log, or list the logs that exist.
  probe     Ask a running agent one task over the peer network.
```

`down` stops the shared servers and the broker; it does not close open windows.
A window left open reconnects on its next prompt once the servers are started
again, and its conversation is restored. Its agent name stays claimed until the
window exits, so a new instance with the same `--agent` name is refused until
then. `down` also refuses while another live client is using the servers;
`--force` stops them anyway and interrupts that client's in-flight turns.

Options:

| Option | Meaning |
|---|---|
| `--data-dir DIR` | Use `DIR` as the data directory. Overrides `SLIFE2_DATA_DIR`. |
| `--agent NAME` | Run as `NAME`, or ask `NAME` with `probe`. Default: `slife2`. One live instance per name per machine. |
| `--model PROVIDER/MODEL` | Start on this model. A bare provider selects its first model. Default: the configuration's `default`. `run` only. |
| `--url URL` | Connect the window to an agent server at `URL`. |
| `--post POST.PROFILE` | Clock this run into a post — `coder.dev` is post `coder` in profile `dev`. Without it the run is classic. The post must exist in the profile; a bare post uses the home's only profile. `run` only. |
| `--keep-servers` | Leave the shared servers running after this instance exits. |
| `--headless` | Run the same window, servers, connections, and turns without a display. The agent remains reachable on the peer network. Exit with Ctrl+C. |
| `--lang {en,zh}` | Set the window's language. Without the flag, it is detected from the operating system. |
| `--json` | Print `status` as JSON (`ok`, `servers`, `brokers`; each row has its log path). |
| `--force` | Stop the shared servers even when another client is using them. `down` only. |
| `--prompt TEXT` | The task to ask a running agent. `probe` only. |
| `--timeout SECONDS` | How long `probe` waits for the completed reply. Default: 3600. |
| `--channel {a2a,agent-task,tui}` | Which road a `probe` asks on: the A2A peer network (default), an agent task's delivered answer, or the window's own turn. |
| `--lines N`, `-n N` | How many log lines `logs` shows; `0` reads the whole log. Default: 50. |
| `--all` | With `logs`, print every configured server's log under its own header. |
| `--version` | Print the version and exit. |

`status` and `down` exit 0 only when the stack is fully usable: `status` returns
2 if any configured server or the broker is not running, and `down` returns 2 if
a server or the broker did not stop, or the command was refused because another
client is live. `run` returns 2 when a server cannot start.

`--headless` is the same window with no display, not a different kind of agent.
The system prompt is told that nobody is watching, and because nobody can answer
there, its turns are unattended: `_approve` follows the no-person rule and a
blocking surface is refused at once.

`slife2 probe --agent NAME --prompt '…'` asks a running agent — headless or an
open window — one task. `--channel a2a` (the default) is a mock peer: it sends a
`task_request` on the peer network, the target runs the turn, and the model's
`task_response` is the answer; it requires a `a2a_peer_agent:` section. `--channel
agent-task` asks through an agent task, and the task's delivered `agent-task:<name>`
message is the answer — not the window's assistant text, which answers everything
folded into its turn. `--channel tui` submits the message to the agent's window
exactly as a person's typing (`tui`), and the next turn that ends after the
submission is the answer — the turn it started, or the running turn that folded
it in. All modes exit 0 on a completed answer, 2 on a usage error, and 3 when no
completed answer comes back. The container's one-shot mode runs the default A2A
road.

`--lang` affects the window only: labels, harness lines, panels, the model picker,
the approval row, and the status bar. System prompts, tool schemas, and log lines
remain English. External text passes through in its original language.

### Plugin executables

Each plugin can also be started directly, for a process manager or for debugging
one server.

| Executable | Server | Default port |
|---|---|---|
| `slife2-agent` | Agent loop and conversations | 24000 |
| `slife2-llm-openai` | OpenAI-compatible chat completions | 24001 |
| `slife2-llm-anthropic` | Anthropic Messages | 24002 |
| `slife2-llm-openai-responses` | OpenAI Responses | 24003 |
| `slife2-llm-embeddings` | Embeddings | 24004 |
| `slife2-tui` | Terminal inbox, one session per agent | 24005 |
| `slife2-context` | Turn log and context decisions | 24010 |
| `slife2-toolhub` | Tool catalogue and model tool list | 24020 |
| `slife2-wechat` | WeChat login and messaging | 24030 |
| `slife2-skills` | Playbooks and `skill_use` | 24031 |
| `slife2-cli` | The `cli:` section | 24032 |
| `slife2-jobs` | Code-defined tools (`job__<name>`) | 24042 |
| `slife2-mcp-tools` | The `mcp:` section | 24033 |
| `slife2-restapi-tools` | The `rest-api:` section | 24034 |
| `slife2-cabinet` | Notes, diary, files, reports; a turn's dumps and images | 24035 |
| `slife2-media` | Image, video, speech, transcription | 24036 |
| `slife2-agent-task` | Background agent tasks | 24037 |
| `slife2-file-tunnel` | Public HTTPS URL for a local file | 24038 |
| `slife2-schedule` | Scheduled tasks and their ledger | 24039 |
| `slife2-a2a` | Peer-agent network over MQTT | 24040 |

The subagent network runs the same implementation through its own entry module,
`python -m slife2.plugins.a2a.local_server`, on port 24041; it has no separate
console script.

**On WSL2 with `networkingMode=mirrored`, the WSL instance shifts these ports by
100** (agent 24100, toolhub 24120). The local MQTT broker is not shifted: both
stacks share it. Mirrored mode makes the Windows and WSL loopbacks one, so a WSL
stack on the default ports would be visible to — and silently reused by — a
Windows instance. `wsl_port_offset` in the machine config changes the shift:
default 100, `0` disables it, and it is ignored outside mirrored mode.

## Using the terminal UI

### Keys

| Key | Action |
|---|---|
| `Enter` | Send the message. |
| `Shift+Enter` | Insert a line break. |
| `Esc` | Interrupt the running turn. |
| `Ctrl+C` | Copy when something is selected; otherwise interrupt; otherwise quit. |
| `Ctrl+N` | Clear the conversation's context and start a new conversation under the same name. |
| `Ctrl+S` | Open the model picker. `↑`/`↓` move, `Enter` selects, `Esc` closes. |
| `Ctrl+O` | Open the picker for subagents and running agent tasks; choosing one opens a read-only view. `Esc` closes it. |
| `Ctrl+L` | Toggle the display mode between `classic` and `live`; the status bar names the mode and the choice is written to `tui.display:`. |
| `Ctrl+Q` | Quit (Textual's binding; not shown because terminals with flow control may consume it). |
| `PageUp` / `PageDown` | Page the transcript. |
| `Home` / `End` | Jump to the start or end of the transcript. |
| `Ctrl+A` / `Ctrl+E` | Move to the start or end of the draft. |

The mouse wheel scrolls the transcript. Scrolling up holds the view while new
tokens arrive; sending a message returns it to the end.

### Display modes

The terminal has two display modes, chosen by `tui.display:` (`classic` by
default) and toggled with `Ctrl+L`. The agent runs identically in both; only
the view differs.

- **`classic`** is the existing transcript: events are drawn as they arrive,
  and a context rebuild or a compaction edits the model's view without
  redrawing the window.
- **`live`** follows the model's live view: a context rebuild that changes the
  context redraws the history from the conversation the turn now runs on, and a
  context compaction hides the messages it removed from the view (a rebuild or the
  next turn shows them again).

Both modes draw the restored conversation when the window opens. Switching back
to classic shows the classic transcript again — a turn a rebuild dropped and a
message a compaction hid come back. The status bar shows the current mode, and
`Ctrl+L` writes the chosen mode back to `tui.display:` so the next start
restores it.

### Sending messages

A message sent while a turn is running waits in the queue. The running turn
takes it at its next iteration boundary and folds it into that turn; a message
the turn does not reach runs as its own turn when its place comes. The status
bar shows the queue depth. `Esc` interrupts the running turn but leaves the
waiting messages intact.

### The plan

The model can keep a plan for the work in front of it. Each item is one line of
text with a status — `pending`, `active`, `done` or `blocked` — and the model
writes the whole list with `plan_write`. The list rides the `[TURN-PROMPT:{…}]`
marker at the start of every turn, so a context rebuild cannot drop it, and the
strip above the prompt shows it. The statuses are the model's own claims, not
the harness's observations. The plan is stored as `plan.yaml` in the
conversation's own directory; an empty write removes it.

### Model selection

`Ctrl+S` lists every model under `providers:` and marks the one in use.
Selecting one calls the same `model_switch` tool the model can call. The
conversation keeps its history and moves to the new model on its next turn; a
turn in progress finishes on the model it started with.

### Watching a subagent or agent task

`Ctrl+O` lists the subagents this agent has made and the agent tasks it is
running, and opens a read-only view of the one you choose. The view shows the
stored conversation and then the live turn — including a turn already in
progress when you open it. A task has no stored conversation: its view opens
with the description it was given, then its one turn. `Esc` returns. The view
is read-only: watching does not make you the subagent's window, the prompt is
not shown, and an approval request is not put to you. In the watched
conversation the message that woke it wears `Agent(<name>)>`; a message from a
sibling wears `Subagent(<name>)>`; a task's words wear `AsyncTask(<name>)>`.

Only running tasks are offered. A task that stops between the picker and the
choice opens on its final status and the sentence its ending carried. Watching
never makes a task finished: its answer still reaches the conversation by
hand-over.

### Restoring a conversation

Closing and reopening the window, restarting the servers, or an idle sweep does
not start a new conversation. The transcript is restored with its timestamps,
tool calls, and results; reasoning is folded where it was folded live. **`Ctrl+N`**
is what starts a genuinely new conversation.

The status bar opens with the run's name: `jack`, or `jack.coder.dev` while the
run holds post `coder` in profile `dev`. It reports the context size left by
the last model call and its fraction of the **prompt budget** (the model's
window minus its `max_tokens`, which the provider counts against the same
window). At the start of each turn,
`_context_rebuild`'s answer names what the context decision kept and what it
recalled. It also reports `tools 26/358`: the hub's loaded set, then the
catalogue's size. Skills, jobs, and CLI entries count in the total, and so do
the tools of a server that is down; the loaded half is what the next request
carries. Both come from the same ask.

Beside them, `servers 18/19` is the MCP and REST servers you configured: how
many answered (`ready`) out of how many are switched on. slife2's own plugins
and the jobs folder are not counted — a broken plugin is a failed turn, not a
missing server. A single failing server is named (`✗desk`); several are
counted. A switched-off entry (`enabled: false`) is left out of the denominator.
The window reads the hub's own `servers` answer at start-up and after each
turn, and repeats the read while a server is still connecting — a cold start's
`2/19` settles to `19/19` rather than waiting for the next turn.

### Clearing the context

`Ctrl+N` clears the current conversation's context without deleting its turns:
the window empties, the plan strip is cleared, and the next message starts from
the system prompt alone. The stored live context is cleared too, so a restarted
window does not bring the old context back. A turn in flight and any messages
waiting behind it are stopped.

Use it when a conversation has grown past the model's context window and the
provider answers 400 — every later turn would resend the same overflowing list.
The turns stay in the turn log: the model can still find them with `turn_list`
and `turn_search`.
A reset the server refuses, such as one a turn still holds, leaves the
transcript up and shows the reason.

### Images

Name an image file in a sentence:

```text
What is wrong with this layout? D:\shots\screenshot.png
```

The model calls `attach_image` for it. There is no special syntax. A call can
take a local path, an `http(s)` URL, or a `data:` URI, and several at once. A
source that cannot be read is named in the answer without failing the rest. A
URL is passed to the provider, which fetches it.

Images are available only when the model's entry lists `image` under `input`.
The live conversation carries the pixels; the turn log keeps the sentence, the
tool call and answer, and an `[Image:…]` reference to a cabinet copy. A later
turn calls `attach_image` with the reference's key or the image's URL. A
provider that refuses an image drops it and says so; that turn's row is
note-only. A transient failure — a timeout, a dropped connection, a rate limit,
a 5xx — keeps the picture for the retry.

## Interactive surfaces (A2UI)

The model can show a confirmation, a short form, or a choice in the terminal
with `ui_catalog` and `ui_surface`. The screen is described by declarative A2UI
JSON and drawn with native terminal widgets; the user's submission returns to
the model as the tool result.

- **Catalog**: `a2ui.catalog` defaults to `terminal`, the shipped
  `https://slife2.local/a2ui/terminal/catalog.json`; a path names a custom JSON
  document. The supported components are Text, Row, Column, Card, Divider,
  Button, TextField, CheckBox, ChoicePicker, and Slider.
- **Who can see it**: only the terminal window showing the conversation
  (`watched` turn). A WeChat, peer, scheduled, headless, or subagent turn has no
  person to draw for and the call is refused.
- **Lifetime**: the tool call waits for the user's submission and returns their
  `action`; `Esc` returns `The user cancelled the surface.` The surface is
  drawn above the prompt, like the model picker, and is ephemeral — a restart
  keeps the tool call and its result, not an open screen.
- **Limits**: no images, video, audio, or icons; v1 supports `action.event`, not
  `action.functionCall`; a blocking surface must contain at least one Button
  with an `action.event`, and one without it is refused.

## Configuration

### Location

The configuration files are `slife2.yaml` and `context.yaml` inside the data
directory. The data directory is the working directory when it is this checkout
— its `pyproject.toml` names the project — otherwise `~/.slife2`. Use
`--data-dir DIR` or `SLIFE2_DATA_DIR` to override it.

`slife2.yaml` is required, and it must name at least one provider under
`providers:` and one embedding provider under `embeddings:`. A missing file
stops the start with a one-line error naming the directory or file; a file that
cannot be loaded stops it naming the file and the mistake.

**`context.yaml` sits beside it** and holds the home's context engineering: a
tree of surfaces, each surface defining its own named policies and selecting
one. There is no overall context policy. Today `tool_schema` holds `tool_load`
(the autoload list and cap), and `messages` holds `tool_result` (how an
oversized tool result keeps its window — head, or head and tail — and is
dumped to a file) and `live_context`
(the dual-granularity contract: a turn-granularity rebuild and a
message-granularity compaction, used together). Each definition is
a `kind` (an implementation package under that surface's `slife2.libs.<surface>.kinds/`,
loaded on demand by its registry) plus that surface's parameters; the same kind may be defined twice under different names
to compare two settings. `context.yaml` is required, seeded by the installer,
and loaded with `slife2.yaml`; a surface, a selection or a parameter it cannot
read is refused at load. **Editing `context.yaml` takes a restart**: the file
is read when slife2 starts, so a policy switch or edit is applied by restarting
slife2; a running stack keeps the policies it started with (the selected
policy owns the harness tools and endpoints the servers register, and each
conversation snapshots its policy when it starts). A leftover `agent:`,
`agent-task:`, `context:`,
`tool_load:` or `tool_result:` in `slife2.yaml` is refused as an unknown key. Its optional
`trace:` (off by default) and `eval:` sections configure the context lab
described below.

**A machine has one more configuration file**: `machine.yaml` at
`~/.slife2/machine.yaml` (or the file `SLIFE2_MACHINE_CONFIG` names); in the
development environment — the working directory is this checkout — the
checkout's own `machine.yaml` is the one read. It holds
the machine-singleton settings — `servers:`, `file-tunnel:` and
`wsl_port_offset:` — one set of plugin endpoints, one tunnel, and the port shift
for every home on the machine, because the plugins are shared by design. A home
`slife2.yaml` that writes one of those keys is refused by name. The file is
optional; its absent sections are the built-in defaults.

When an upgrade brings a changed `slife2.yaml`, the installer renames the old
one to `slife2-deprecated.yaml` and installs the shipped one; `context.yaml`
follows the same rule, the replaced file kept as `context-deprecated.yaml`.
`machine.yaml` follows the release the same way: a changed shipped copy replaces
the live one, which is kept as `machine-deprecated.yaml`.

The model's guide to its tools is not a home file: it is the `guide.j2`
template in `slife2/libs/turn/templates/`, rendered per conversation for the
selected `messages.live_context` policy and included in the system prompt.  Its
harness-tool paragraph lists `_check_new_input` plus that policy's
`model_visible_tools()` — `_context_rebuild` / `_context_compact` under
`dual_granularity`, `_context_select` / `_context_trim` under
`message_granularity`.

`slife2.yaml` and `context.yaml` are safe to check in. They should contain no
secrets; every credential is a `${VAR}` reference resolved at runtime.

### Sections

| Section | Purpose |
|---|---|
| `providers:` | Chat providers and their models; `providers.default:` names the model a new conversation starts on, as `provider/model`. |
| `embeddings:` | Embedding providers used by the turn, tool, and cabinet indexes; `embeddings.default:` selects the one in use, and each may name an optional `rerank_model` for the recall's rerank stage. |
| `media:` | Image, video, speech, and transcription providers. |
| `mcp:` | External MCP servers (stdio or HTTP). |
| `rest-api:` | OpenAPI documents exposed as tools. |
| `cli:` | Commands already installed on the machine. |
| `skills:` | Environment for playbooks under `skills/`. |
| `tui:` | The window's display mode (`display: classic` or `live`). |
| `a2a_subagent:` | The local subagent network: its broker (`provider`, `host`, `port`) and `org`; its presence enables the network. |
| `a2a_peer_agent:` | The remote peer-agent network: optional broker (`provider`, `host`, `port`), `org` and `unit`; its presence enables the network. |
| `organization:` | Organizations, one per profile: its optional mesh namespace and its posts with their description, principal and approval rules. Where the profiles come from (`file` or the domain's retained document) and whether this home publishes them. |

`servers:`, `file-tunnel:` and `wsl_port_offset:` are not sections of this file:
they are the machine config's (see [Location](#location)).

There is no `wechat:`, `cabinet:`, or `schedule:` section. A WeChat login is
created by scanning a QR code and stored under the agent's directory. The
cabinet, scheduler, and terminal inbox are enabled by their servers and by the
data they hold.

### Secrets

A value may be a literal string, used as written; or `${VAR}`, resolved through
the shell environment, then [credstore](https://pypi.org/project/credstore/)'s
OS keyring.

**Only credstore-managed secrets are protected from output.** A credential
slife2 resolves from credstore is shown masked — first four and last four
characters when at least as many stay hidden, otherwise `***` — in tool results,
tool listings, and log lines. A value shorter than eight characters is not
registered. An environment variable or a literal is the operator's own. Keep
every secret in credstore: it is the one store whose values slife2 masks
everywhere.

Resolution is lazy and lenient. A provider or media call refuses before use when
its credential did not resolve. A tool server's `env:` or `headers:` entry that
still holds its reference is omitted with a warning, so the child's own missing-key
policy decides: some servers run keyless, others refuse in their own words.

### Example

```yaml
tui:
  display: classic           # classic | live (Ctrl+L toggles and saves)

mcp:
  serper:
    command: npx
    args: [-y, serper-search-scrape-mcp-server]
    env:
      SERPER_API_KEY: ${SERPER_API_KEY}

rest-api:
  github:
    spec: https://raw.githubusercontent.com/github/rest-api-description/main/descriptions/api.github.com/api.github.com.yaml
    base_url: https://api.github.com
    api_key: ${GITHUB_TOKEN}

cli:
  yt-dlp:
    command: yt-dlp
    description: Download video from 1000+ sites, subtitles and playlists.
    install: uv pip install yt-dlp
```

`context.yaml` is the tree of surfaces. Each leaf surface has `policy:` (the
selected definition) and `policies:` (named definitions, each a `kind` and that
surface's parameters). For example:

```yaml
version: 2
tool_schema:
  tool_load:
    policy: default
    policies:
      default:
        kind: autoload_unload
        threshold: 100       # loaded-tool cap; past it the LRU are evicted
        autoload: [tool_search, tool_list, ...]  # start loaded, never evicted
messages:
  tool_result:
    policy: keep_head_tail_dump
    policies:
      keep_head_dump:
        kind: keep_head_dump
        bytes: 32768         # keep the head only, truncate, dump the whole output
      keep_head_tail_dump:
        kind: keep_head_tail_dump
        bytes: 32768         # keep head and tail evenly, omit the middle, dump all
  live_context:
    compact_at: 0.9            # surface-level shared parameter; 0 disables automatic compaction
    policy: message_granularity
    policies:
      dual_granularity:
        kind: dual_granularity
        ceiling: 0.8           # of the prompt budget (window - max_tokens)
        recall_page_limit: 80
        min_similarity: 0.52
        keyword_weight: 1.0
        rerank_min_score: 0.3
      message_granularity:
        kind: message_granularity
        ceiling: 0.8
        decision_output: 1024
trace:
  enabled: false             # true writes one JSONL event per rebuild
  path: runtime/context-trace
eval:
  policies: [dual_granularity, message_granularity] # defaults for slife2.lab.replay and the eval lane
  ceiling_sweep: []
  out: runtime/eval-report.json
```

The `slife2.yaml`, `context.yaml` and `machine.yaml` files are annotated in
place and are the reference for every key.

### Context engineering lab

`context.yaml` is also where context experiments are configured; nothing runs
unless you turn it on. Production is the general agent and the lab shares its
config surface rather than a separate mode, so a policy definition measured
here is the one the agent runs. With `trace.enabled: true`, the context plugin
writes one JSONL event per rebuild under the trace path — event id, slife2
version, policy name, kind and settings, the decision, embedding and reranker
model facts, ranked candidates with similarity and rerank scores, per-turn
costs, budget arithmetic, selection and rendered estimate — outside `turns.db`.

`python -m slife2.lab.replay --home <data> [--policy NAME ...] [--ceiling F ...]
[--labels FILE]` replays those events offline through the named `messages`
definitions — ceiling, `min_similarity`, `rerank_min_score`, cost, fit and
render (or, for `message_granularity`, the recalled funnel re-gate, closure,
message budget and budget trim) — and writes
the report named by `eval.out`: decision counts, the turn-corpus profile and
composition, per-policy overflow, token, turn, over-budget, headroom and match
counts with bootstrap intervals, and paired comparisons across policies.
`keyword_weight` and `recall_page_limit` come from the recorded retrieval and a
definition that changes them is flagged; an event is replayed only by its own
kind. `--labels` adds relevance-labeled recall metrics, `--csv` and `--outcomes`
export summary and per-event tables.

`python -m slife2.lab.eval --home <data> --cases <file> [--policy NAME ...]
[--repeat N] [--tag TAG ...]` runs the eval lane: every case goes through the
real turn pipeline under each named `messages.live_context` policy, with
recorded model calls, per-policy rebuild traces and labels, and per-policy
success, context recall and cost metrics (including paired comparisons over
success, recall and every cost measure). Each condition runs that definition's
rebuild arithmetic with the `messages.live_context` surface's shared
`compact_at` compaction threshold — and the report's provenance records the
cases file and digest, the context config, the configured model and embeddings,
the definition's settings, the surface settings and the selected policies of
every surface. A case may carry `tags`; each row records them and `--tag`
keeps the cases carrying any named tag. A case file is YAML:

```yaml
version: 1
cases:
  - id: recall-the-code
    history:
      - user: "the code is 4417"
        assistant: "noted"
    context: []              # omitted keeps every history turn in hand
    turns: ["what was the code?"]
    expect:
      contains: ["4417"]
    relevant: [1]            # history turns the context should hold
```

The reference `context.yaml` leaves tracing off. A runnable example case suite is
`context-eval/eval-cases.yaml`.

### Editing the configuration

The configuration is edited by hand or by the model. Each section or folder has
its own tools:

| Section or folder | Tools |
|---|---|
| `mcp:` | `mcp_get`, `mcp_set`, `mcp_list`, `mcp_remove`, `mcp_set_enabled` |
| `rest-api:` | `rest_api_get`, `rest_api_set`, `rest_api_list`, `rest_api_remove`, `rest_api_set_enabled` |
| `cli:` | `cli_get`, `cli_set`, `cli_list`, `cli_remove`, `cli_set_enabled` |
| `skills:` | `skill_draft`, `skill_set`, `skill_edit`, `skill_list`, `skill_remove`, `skill_set_enabled` |
| `jobs/` (a folder) | `job_set`, `job_list`, `job_read`, `job_run`, `job_remove` |
| `providers:` (including its `default:`) | `model_get`, `model_set`, `model_list`, `model_remove`, `model_switch` |

All writes go through one module (`slife2.libs.host.configfile`) under a
cross-process lock. The write preserves comments, and the result is validated by
the same loader used at startup. An entry the loader refuses is put back and the
caller is told why.

`set` writes the whole entry: a field left out is removed. For `model`, `mcp`,
`rest-api` and `cli`, read the matching `*_get` first: it returns the whole
object, `*_set` takes it back with every field required, and a field left out is
a schema error rather than a removal. `set_enabled` changes only `enabled`.
There is no approval gate before a write.

## Capabilities

### Conversation and memory

A conversation does not accumulate an unbounded context. At the first boundary
of each turn the harness asks the decision model which historical turns to keep
and which to recall from the log (`keep`/`recall`), then runs the turn on those
selections plus the turn itself. The model can call `_context_rebuild` itself.
The budget is the prompt budget (the window minus `max_tokens`); the kept turns
are the conversation's in-hand context and run as chosen, and the recall may
spend what they leave below the selected `messages.live_context` policy's `ceiling` (in
`context.yaml`) — when they already use it, no recall runs and the report says
so.

A turn over the `messages.live_context` surface's shared `compact_at` (default 0.9) of that budget
hides what it no longer needs from its own view with `_context_compact`; the
answer reports the view's remaining size as `estimated message tokens ~N (P%)`,
the log keeps everything, and the next turn starts from the full conversation.
The model can ask `context_usage` at any point for the last model call's
measured token usage and the automatic threshold, instead of carrying a figure
in every request.

`turn_list`, `turn_search`, `turn_read` and `turn_summarize` browse the model's
own history. `turn_search`, `cabinet_search` and `tool_search` share one answer
shape: `keywords` and `sentences` in, `results`, `best`, `confidence`, `browsed`
and `limit` out.

A turn opens with `[TURN-PROMPT:{…}]` (`now`, and `plan` when there is one); a
rebuilt turn carries a `[TURN:{…}]` footnote. A turn that did not end on its
answer closes with the harness's `[TURN-FAILED:{…}]` or `[TURN-INTERRUPTED:{…}]`.
Capitalized markers are harness annotations; a word-shaped marker such as
`[Wechat:{…}]` was written by the sender and is stored with the message.

### Tools

`slife2-toolhub` owns the model's tool list. `slife2-mcp-tools` holds the `mcp:`
connections and `slife2-restapi-tools` the `rest-api:` connections; the hub
merges what they declare, names the tools, gates them, and routes calls back.

The hub serves four set-level tools:

- `tool_search` searches the whole catalogue by keyword and meaning;
  `unloaded_only` leaves out tools already in the list.
- `tool_list` pages the catalogue with `category`/`source` filters.
- `func_tool_load` puts tools into the list shown to the model; loading past
  the cap evicts the least recently used tool(s) and names them in `unloaded`.
- `func_tool_unload` removes the named tools; `names` is required and a
  callable tool in `tool_load`'s `autoload` is refused.

A model can call any catalogued name without loading it: the harness loads it
and runs the call in the same turn, so a name it knows from its history still
works after the budget evicts it. The catalogue row is the authority that the
tool exists; the tool's own server judges the arguments, and its refusal is the
answer. Loading keeps the tool — and its current declaration — in the list sent
with every request. `tool_schema.tool_load`'s `autoload` names the tools that
start loaded; everything else is discovered on demand.

The loaded set survives a restart. It is bounded by `tool_schema.tool_load`'s
`threshold` (default 100); over the limit, the least recently used or loaded are
unloaded, and nothing in its `autoload` is ever evicted or unloadable by the
model.

Tool names: an `mcp:` tool is `{server}__{tool}`; a plugin's own tools use bare
names. Two tools that would present one name are refused.

A tool result is a JSON object, except `_check_new_input` (a person's message
verbatim) and `skill_use` (the playbook text). A listing answers `{"<noun>": [],
"total": N, "limit": L, "offset": O}`; a refusal raises a `ToolError`. An
oversized output is stored as a dump (see [Cabinet](#cabinet)).

#### Tool call options

Every function tool accepts three meta-parameters, added to every advertised
schema and stripped before dispatch.

| Parameter | Effect |
|---|---|
| `_timeout` | Seconds for this call, overriding the tool's default. Any value that is not a positive finite number — `0`, a negative, text — fails the call; it is never read as "no limit" or as the default. A tool with its own `timeout` argument enforces it itself. |
| `_async` | Run the call in the background. The model receives a `task_id`; the result arrives with an `[AgentToolResult:{…}]` marker on the `async-tool:<tool>` channel. `check_async` reports the state; `cancel_async` abandons it. An agent task is one turn: its prompt tells the model not to use `_async` or start another task. |
| `_approve` | Ask before running. `true` asks the local window; when this run holds a post, a post name delegates, or `{"post": ..., "class": ...}` names the action's class. The approver's charter decides: a `machine` class may be answered by a machine-staffed post, a `human` class is signed by a person at the approver's terminal, and a headless post cannot sign it. The terminal draws an inline row (`y` approves, `n` or `Esc` denies) and answers with `answer_approval`. If the channel has no person behind it, the call runs without asking. A caller that can answer says so with `watched=true`. |

#### Skills and commands

Playbooks live in `<data>/skills/<name>/SKILL.md`. `skill_use` returns the
playbook's text preceded by its directory. A skill is instructions, not code;
nothing in slife2 executes it. Its header may declare environment requirements,
resolved from the `skills:` section; `skill_use` reports a missing key before
the model depends on it. `skill_draft` turns a workflow into a `SKILL.md`
without writing anything; `skill_set` installs a skill, and `skill_edit` writes
only the files it names. `skill_remove` deletes the folder and its `skills:`
entry.

`cli:` entries describe programs already installed. Every entry is a catalogue
row (`cli:yt-dlp`) found by `tool_search`, but not a callable tool and with no
load state: the model runs the command through a shell tool in its own set (the
shipped configuration provides `desktop-commander`). An entry's `install:` line
is shown when the program is missing. `enabled: false` keeps an entry configured
but never connects it; the value must be a real YAML boolean (`no`, `off` and
`'false'` are strings under YAML 1.2 and are refused).

#### Jobs

`job_set` writes a **job** — one Python file in `<data>/jobs/`, one module-level
function named after the file — and that function becomes `job__<name>`. The
docstring and typed signature are the tool definition; there is no manifest. The
same call replaces a job, restoring the previous version if the new file does not
load. `job_remove` deletes it; `job_list`, `job_read` and `job_run` list, read
and test one.

A job reaches the system through `slife2.job`: `call_tool(name, arguments)`
reaches the hub's catalogue by the name the model calls, and `call(server, tool,
arguments)` reaches any server in `servers:` by its key. The code runs in the
jobs plugin with the caller's identity, is not sandboxed, and the top-level tool
call is the approval point. The `job-coding` skill is the authoring guide.

### Media

The `media:` section provides four capabilities:

- `generate_image` — draw an image from a prompt.
- `generate_video` — render a video from a prompt or an image.
- `text_to_speech` — say `text`, or read a text file named in `input`, into an audio file.
- `transcribe_audio` — transcribe the audio file named in `input`; `output` writes the transcript to the path you name, while without `output` the transcript is the answer and a long one is kept as a dump.

Each generation tool writes into the agent's media directory by default; `output`
names the file instead (a relative path is relative to this conversation's work
directory). Every tool answers with the file's path as text, or — for
`transcribe_audio` without `output` — the transcript.

Each model declares what it is for:

```yaml
media:
  defaults:
    image: bailian_personal/wan2.7-image
    video: bailian_personal/happyhorse-1.1-t2v
  providers:
    bailian_personal:
      api: dashscope-aigc
      base_url: https://token-plan.cn-beijing.maas.aliyuncs.com/api/v1
      api_key: ${QWEN_TOKEN_PLAN_PERSONAL}
      models:
        - {model: wan2.7-image, kind: image}
        - {model: happyhorse-1.1-t2v, kind: video, params: {resolution: 720P, duration: 5}}
        - {model: qwen-audio-3.0-tts-plus, kind: tts, voice: longanhuan_v3.6}
        - {model: qwen-audio-3.0-asr-flash, kind: asr}
```

The supported `api:` values are `dashscope-aigc` (images, video, speech,
transcription) and `openai-images` (image generation only). Choosing a model that
does not support the requested kind is refused.

Generated files are written under `<data>/agents/<agent>/media/` by default. Each
generation tool also takes an `output` path: a relative one is relative to the
conversation's work directory, an absolute one is used as written. A long-running
video call that exceeds its timeout is refused with the provider's job id rather
than its result.

### File tunnel

`slife2-file-tunnel` publishes a local file at a public HTTPS URL:

```text
expose_local_file(path)      -> https://<tunnel>/share/<token>
unexpose_local_file(token)   -> the URL stops working
```

The file is served from its original location. A link stops working when the file
changes, when `unexpose_local_file` is called, or when the process exits. A share
outlives the turn that created it. Private keys, `.env` files, and saved
passwords are refused by name. `path` is an absolute path, or one relative to the
data directory — where the agent's own tools run.

The tunnel is pointed at a loopback listener that serves only `/share/<token>`;
the MCP endpoint is not published, so knowing the hostname does not let a caller
run tools.

Three providers are supported. Exactly one is active; the others may stay
configured and inert.

| Provider | Requirement | URL behavior |
|---|---|---|
| `ngrok` | `NGROK_AUTHTOKEN` | One stable development domain per account; the free tier shows an interstitial page to browsers. |
| `localhost.run` | An `ssh` client | A random `*.lhr.life` hostname that rotates every few hours; TLS terminates at the provider. |
| `cloudflare` | The `cloudflared` binary | A `*.trycloudflare.com` hostname stable for the process's lifetime. |

The built-in default is `ngrok`. The reference `machine.yaml` selects `cloudflare`,
which needs no account; set `default:` to `localhost.run` if `cloudflared` is not
installed. A tunnel that is not up, or whose URL cannot be reached, is refused
rather than handed out. The `tunnel_status` tool reports the state, URL,
reachability, edge address, and binary in use; it is an internal diagnostic and
is not exposed to the model.

### Cabinet

The cabinet is a per-agent store of notes, diary entries, saved files, reports,
dumps, and images. The first four are its corpus; meaning search covers notes,
diary days and reports by their whole file text, while a saved file is found by
words only and dumps and images are addressed by the markers in the turn.

A note, diary day and report share four verbs: `{kind}_write` creates and refuses
an existing key (naming `_read` and `_update`), `{kind}_read` reads,
`{kind}_update` replaces the whole document, and `{kind}_remove` deletes it.

| Kind | Key | What a write means |
|---|---|---|
| `note` | A subject chosen by the user | Creates the note under that subject. |
| `diary` | A date | Creates that day's entry; one day is one document. |
| `file` | Its path inside the cabinet | `file_save` copies a local file or fetches an `http(s)` URL in; `file_read`, `file_grep` and `file_remove` read, search and delete it. |
| `report` | A title | Creates the report under that title. |
| `dump` | The tool call that produced the output | Written by the harness; a second write of one call replaces it. |
| `image` | Its content digest | Written by the harness; bytes in `pictures/`; one digest is one row. |

A replacement is the whole document; an omitted tag or period is cleared.

A dump is a tool output too large for the conversation. It is stored whole in its
file, keyed by the tool call id; the conversation carries a marked window within
the selected `messages.tool_result` policy's `bytes` — `keep_head_tail_dump`
keeps the head and the tail evenly and omits the middle,
`keep_head_dump` keeps the head only. `dump_read` reads any
part by line or character, and
`dump_grep` finds a literal within one line and answers both addresses.

A saved file is read and searched with the same readers (`file_read`,
`file_grep`) over its decoded text. Both stream, so memory is the window, not the
file; the file is never truncated and `next` asks for the following window. A
PDF, image or archive is shown as a bounded escaped rendering of its bytes.

An image is stored whole under `pictures/`, keyed by its content digest, and the
turn carries an `[Image:…]` reference; `attach_image` is how the model sees it
again.

A note, diary entry and report live once as a file under
`agents/<agent>/cabinet/`; the row is the address, and the file's text is what
the meaning leg embeds. Every answer carries `path`, the file relative to the
data directory, so the model can hand it to `pandoc` or `rg`.

`file_save` copies a local file (never moving it) or fetches an `http(s)` URL.
Each source stands alone: the answer lists what was saved and what failed. A
fetched URL reaches the public internet only — credentials, `localhost` and
non-globally-routable literal addresses are refused — and is capped at 50 MiB.

### WeChat

`slife2-wechat` connects one WeChat account per agent through iLink's hosted
bridge. A login is scanned rather than configured. `wechat_login` returns a QR
code; scanning it saves a token to `agents/<agent>/wechat.yaml`, where the next
start reads it. A login lasts about a day; `wechat_check_status` reports the
remaining time.

One WeChat account holds one live login. Scanning the same account for a second
agent or on a second machine silently retires the first login, which then
receives `session timeout` from the bridge. The first agent's window shows
`[✗ Wechat offline]`, and `wechat_check_status` gives the reason. Scanning again
takes the account back.

| Tool | Purpose |
|---|---|
| `wechat_login` | Fetch a QR code and start watching for the scan. |
| `wechat_check_status` | Report connection state, remaining time, and the peer to reply to. |
| `wechat_send_message` | Send text, an image, a file, or a combination to a peer. |
| `wechat_logout` | Forget this agent's login. |

The connection's arrival and departure are drawn as harness lines (`[⚡ Wechat
online]`, `[✗ Wechat offline]`), not turns.

A message from WeChat becomes a turn in that agent's conversation and is drawn in
the window showing it. It is recorded with channel `wechat` and a `[Wechat:{…}]`
prefix naming the sender. Replying is the model's job: nothing auto-dispatches an
answer. The model calls `wechat_send_message` with the peer and the
`context_token` from the marker. While the turn runs, the other person sees a
typing indicator. Each agent logs in separately; a subagent does not, and the
plugin is one shared process.

Inbound images, voice notes and files are retrieved and decrypted from the
bridge: an image becomes an attachment on the turn, a voice note a transcription
(via the media plugin when WeChat sent no text), and a file a document saved in
the agent's cabinet. A reply can carry text, an image and/or a file — a local
path or a `data:` URI — through the same `wechat_send_message` tool.

### Agent tasks

An agent task is a separate turn of the calling conversation — the agent's own or
one of its subagents' — started with a name and a description and answered later
by a message. It is one turn: its prompt tells it not to use `_async` or start
another task, because a result arriving later has nowhere to go.

| Tool | Purpose |
|---|---|
| `agent_task_start` | Start a task and return its id immediately. |
| `agent_task_status` | Report what a task is doing. Never returns its result. |
| `agent_task_list` | List this conversation's tasks, running first. |
| `agent_task_cancel` | Stop a task and report its state after the call. |

A task runs as the conversation that started it: an agent's task uses the agent's
system prompt, model, tools, and its own context decision; a subagent's task uses
the subagent's prompt, role, and model. **The context is a clone**: the task
reads the conversation's context and chooses what its turn runs on, and the
conversation's stored context is unchanged when the task ends. It does not have
the turn that started it, so the description must restate the relevant context.
Its answer arrives with an `[AgentTaskResult:{…}]` marker on the
`agent-task:<name>` channel and is drawn as `AsyncTask(<name>)>`. Whoever calls
gets the result back: the handle (`agent_task_list`, `status`, `cancel`) and the
answer belong to the conversation that started the task. An agent task's answer
goes to its window; a subagent has no window, so a subagent's task answer
becomes a turn of the subagent's own conversation. If no window is showing the
agent when its task stops, the task ends `failed` — the answer is the product
and is not kept — and the log says why.

### Scheduled tasks

A scheduled task is a name, a description, and a cron expression written by the
model. `slife2-schedule` fires it while slife2 is running. When a task comes due,
the scheduler asks whether a window is showing that agent: a window that is not
there ends the run as `missed` — the answer would have nowhere to go — and a
window that is there starts the work directly as an agent task. Each run's work
is an agent task named `<task>@<due time>`, so two overlapping runs of one task
are two tasks rather than one name answering for both. No turn is opened and no
model call is spent. A terminal that cannot be asked, or a dispatch that fails,
ends the run as `failed` with the reason recorded.

| Tool | Purpose |
|---|---|
| `schedule_set` | Write or replace a task: name, description, cron, timezone. |
| `schedule_remove` | Remove a task and all of its runs. |
| `schedule_list` | List tasks and their next due times. |
| `schedule_runs` | List the ledger: one row per fire. |
| `schedule_run_now` | Start this run's work now; with `due_at`, backfill a missed or failed run. |
| `schedule_run_skip` | Close a run that will not happen, with a reason. |

A run is one fire, named by the moment it was due. Its state moves from
`pending` to `ran`, `failed`, `missed`, or `skipped`. `ran` means the task
finished and its answer reached the conversation; a task that could not deliver
is `failed` and can be re-run. The row is written before the window is asked, so
a fire cannot repeat on the next poll. The clock is a poll: a fire can start up
to 30 seconds after its due moment, and a finished run closes on the next pass;
`ran_at` is the task's own finish time.

Tasks fire only while slife2 is running. On startup, the sweep closes runs left
open by a stopped process — a run that never started is `missed`, one that names
a task is `failed` — and the poll records the newest missed fire for each task.
`schedule_runs(status="missed")` and `status="failed"` list them; either can be
re-run with `schedule_run_now(name, due_at)` or closed with `schedule_run_skip`.

The ledger is `<data>/agents/<agent>/schedule.db`. There is no configuration
section. A task's `timezone` is an IANA name; leaving it out uses the machine's
current clock, which does not follow a daylight-saving change.

### Peer agents

**A post is a role, not an agent name.** An `organization:` profile is one
organization's catalog of posts, each with a description, an optional principal,
and approval classes. A run takes one with `--post coder.dev` — post `coder` in
profile `dev` — and **without `--post` the run is classic**: no charter, no
approval rules, today's behavior. The agent's name is its memory and its mesh
identity; the post is what it is doing this run, so the two can change
independently. `peer_agent_take_post` clocks a running agent into a post and
`peer_agent_leave_post` clocks it out; the next turn's prompt, card, roster and
`_approve` schema follow. Clocking in is the same binding as `--post`: the
broker holds the post's session while the window is away, and its approvals
have the durable inbox that outlives a restart; clocking off returns the run
to a clean session.

`_approve` may name a post and a class; the requester resolves the post to the
agent currently holding it, and that agent's charter decides whether a machine
may answer or a person must sign. `peer_agent_list` rows carry each post's
description, staffing (`attended` / `unattended`) and the post name. **A post
has one holder at a time**: taking one whose card is online elsewhere is
refused, whether the take came from `--post` at launch or from
`peer_agent_take_post`; the other agent has to leave it first. Taking or leaving
publishes the retained card again, and the harness pushes the change as a `⚑`
PeerAgent-channel message to the agents that hold a post **in the same
organization (profile)** — a turn, so the prompt's staffing sentence is
re-rendered without waiting for somebody to speak to them. A classic peer, or a
member of another profile sharing the mesh, caches the card but is not woken. `organization_list` answers which posts are filled and by whom: `holders`
names each post's agent and status, `waiting_for` lists the posts nobody is on
duty for, and `staffed` is true only when every post in the run's organization
has an online holder — the gate a leader waits on before distributing work. The
`organization_*` tools list, read, change and
remove posts; a home that publishes is the domain's single writer. A file with
no section has no posts, and every run is classic unless it names one.

An agent's peers are other agents, reached over the published A2A-over-MQTT
profile (0.1, over A2A v1.0.0). A person writes `a2a_peer_agent:` in `slife2.yaml`;
the model sees `peer_agent_*` tools, and the protocol name appears in nothing it
reads.

| Tool | Purpose |
|---|---|
| `peer_agent_send_message` | Send a task (`task_request`) or a plain message; the result arrives later. |
| `peer_agent_task_response` | Settle a task a peer sent you: completed, failed, rejected, or the interrupted states that keep it open. |
| `peer_agent_continue_task` | Resume a task you sent that the peer paused for input. |
| `peer_agent_cancel_task` | Withdraw a task this agent sent. |
| `peer_agent_list` | List this agent first, then every peer by name. |
| `peer_agent_task_list` | List open tasks: those waiting for an answer and those still owed one. |
| `peer_agent_broadcast` | Send a fire-and-forget event to every peer. |
| `peer_agent_group_set` | Create a group and pull in the members you name; you become its owner. |
| `peer_agent_group_list` | List the groups this conversation knows, with owner and your role. |
| `peer_agent_group_member_list` | List a group's owner and members. |
| `peer_agent_group_remove` | Disband a group you own. |
| `peer_agent_group_leave` | Leave a group; as owner, ownership passes to the first remaining member. |
| `peer_agent_group_send_message` | Send a fire-and-forget message to every other member. `@name` and `@all`/`@所有人` address members, as in a WeChat group. |
| `organization_list` | List the organizations (one per profile), their posts, and the post this run holds. |
| `organization_get` | Read all organizations, one profile, or one post's charter. |
| `organization_set` | Add or replace one post and publish the domain document. |
| `organization_remove` | Remove one post, or a profile, and publish. |
| `organization_create` | Write a whole organization document at once (the first publish, or a takeover). |
| `peer_agent_take_post` | Clock in: take a post for the rest of the run. |
| `peer_agent_leave_post` | Clock off: return the run to classic. |

A `task_request` returns an id immediately; the result arrives later with a
`[PeerAgent:…]` marker. The id and `status: "unverified"` describe acceptance,
not delivery; a send nothing answers ends as an unreachable notice. A peer that
accepted a task but could not hand it to its conversation answers `rejected`. A
peer may pause a task and ask for input: continue it with
`peer_agent_continue_task` or withdraw it with `peer_agent_cancel_task`; do not
send a new task. A task a peer sends you is settled with
`peer_agent_task_response` (`completed`, `failed` or `rejected`; the interrupted
states pause it).

A send may carry files: `peer_agent_send_message`, `peer_agent_continue_task`,
`peer_agent_task_response` (with `completed`) and
`peer_agent_group_send_message` take `files` — local paths or `http(s)` URLs. A
local file travels as bytes (A2A's `Part.raw`), a URL as a reference; at most 8
files, 8 MB each and 16 MB together. The receiver stores each file under
`agents/<agent>/a2a-files/` and the delivered message names its path, so a
`file_save`, a shell or `attach_image` can open it. A delegated `_approve`
attaches the files the gated call names, so a file can be approved by reading
it, and a `human` signature row lists them.

There is one mesh per agent; a second live instance under one name is refused. A
subagent is not on this network. Presence is a harness line, not a turn, and the
roster is `peer_agent_list`; an agent is online while a window (or `--headless`)
holds its `join` call. Task state is in memory, so a restart starts with none.

A group is a named roster with an owner; no invitation is involved. Group
messages are fire-and-forget to every other member, on the
`peer_agent_group:<group>:<sender>` channel. **A group chat is casual**: no
member owes an answer and `sent` confirms the send, not that anyone read it; use
the direct send tool when you need an answer. A member offline when a message is
sent misses it.

The broker is started when the configured one is local and absent, and stopped
with the stack only if slife2 started it. `provider: mosquitto` is the only
supported value.

```yaml
a2a_peer_agent:
  provider: mosquitto
  host: localhost
  port: 1883
  org: default
  unit: default
```

If the broker keys are omitted, the peer network uses `a2a_subagent`'s address;
with neither broker the file is refused. Omitting `a2a_peer_agent:` keeps the
machine off the network. A restart drops working rounds and paused
tasks alike; a peer still waiting sees the task in its own
`peer_agent_task_list` and can cancel or re-send it.

### Subagents

A subagent is a headless agent attached to its maker: it has the maker's tool
set, its own role-specific system prompt, and its own conversation and memory,
but no process, no window, no claim on an agent name, and no external identity
of its own. Its turns are unattended (it is not a post and keeps the classic
`_approve` branch). It runs on the local subagent network when something sends
it a message. For one piece of work beside the conversation, use an agent task.

A subagent is created with `subagent_create` and removed with `subagent_remove`.
Once created, it is addressed over the local network under `subagent_*` names:
`subagent_send_message`, `subagent_task_response`, `subagent_continue_task`,
`subagent_cancel_task`, `subagent_list`, `subagent_task_list`,
`subagent_broadcast`, and the six group tools.

| Key | Meaning |
|---|---|
| `name` | The subagent's name and directory. |
| `model` | `provider/model`; empty uses the maker's model. |
| `role` | A word included in the subagent's prompt. |

A subagent lives in `agents/<maker>/subagents/<name>/` with its own `turns.db`,
`subagent.yaml`, cabinet, and media directory. It has no identity outside that
conversation: `peer_agent_*` and `wechat_*` calls act on the maker's session and
login, and its schedule tools write the maker's ledger (a fire is the maker's
agent task). Whoever calls gets the result back: a task the subagent starts —
its prompt, model, context and plan — and a background-call result both come
back to the subagent's own conversation, and the subagent's `agent_task_list`,
`status`, and `cancel` address its own tasks. A subagent cannot create or
remove a subagent, or take or leave a post.

Removing a subagent first tells the local network to release its place, then
stops its loop, then deletes its directory. If the network notification cannot be
made, the subagent is left unchanged.

The local network is configured under `a2a_subagent:` — its broker's
`provider`, `host` and `port` (all required) and `org`, which may be set to group
meshes. That section's presence enables the network; `unit` is always the
agent's name, and writing one is refused.

```yaml
a2a_subagent:
  provider: mosquitto
  host: localhost
  port: 1883
  org: subagent
```

## Data locations

A machine's one `machine.yaml` sits beside the default home, not inside one:
`~/.slife2/machine.yaml`, or the path `SLIFE2_MACHINE_CONFIG` names; a checkout
reads its own `machine.yaml` instead. A data directory (a **home**) contains:

```text
<data>/
  slife2.yaml                  configuration; required
  context.yaml                 context surfaces and their policies; required
  skills/                      <name>/SKILL.md playbooks
  jobs/                        <name>.py code-defined tools
  agents/
    tools.db                   the shared tool catalogue for this home
    <agent>/
      turns.db                 the conversation and its live context
      schedule.db              scheduled tasks and their run ledger
      cabinet/                 notes/, diary/, reports/, saved files, .index.db
      media/                   generated images, video, and audio
      wechat.yaml              this agent's WeChat login
      subagents/
        <name>/                a subagent's turns.db, subagent.yaml,
                               cabinet/ and media/
```

The tool catalogue sits beside the agent directories because it belongs to the
whole home, not to one agent.

### The runtime directory

The machine's shared-server bookkeeping is kept in `~/.slife2/runtime`:

```text
<runtime>/
  servers/        one record per running server
  logs/           each server's output
  locks/          per-endpoint start locks
  agents/         agent-name claims
  clients/        which clients are using the shared servers
  homes/          data directories this machine has used
```

`SLIFE2_RUNTIME_DIR` overrides the location. The runtime directory is
reconstructible: deleting it causes the next start to rebuild what it needs.

Each server logs at INFO by default. `SLIFE2_LOG_LEVEL=DEBUG` raises the level for
every server started with it; per-call durations, tool calls and connection
detail live there, and a value that is not a level falls back to INFO with a line
saying so. A log that outgrows its ceiling is rotated to `<log>.1` at the next
start. An external `mcp:` entry's stdio child writes its own file under `logs/`.

### Multiple data directories

A data directory may hold several agents. They share its `slife2.yaml`, its
`context.yaml`, its `skills/`, and its `agents/tools.db`, so they run on the
same tool set. A tool loaded by one is loaded for the other.

Agent identity is independent of the directory. `--agent jack --data-dir D` names
the agent and says where its files go. The name is claimed once per machine, so a
second live `jack` in another data directory is refused. Which directory a name
used previously is not remembered.

Servers are shared across data directories. A server started for one home serves
every home on the machine, and each call is resolved against the home it came
from. An external `mcp:` entry is one server per name regardless of how many
homes configure it; if two homes give the same name different commands, the log
reports the disagreement and the running server is used.

## Development

From a checkout:

```bash
uv run pytest                  # fast lane: unit and integration, parallel
uv run pytest -m unit          # unit tests only
uv run pytest -m integration   # tests that bind a socket or spawn a process
uv run pytest -m e2e           # full stack as processes
uv run ruff check . && ruff format --check .
uv run pyright
```

On Windows, `uv run pytest` cannot run beside a live stack: `uv` rewrites the
entry points in `.venv\Scripts\` on every run, and a running instance holds
`slife2.exe` open (`os error 32`). Use the environment's interpreter instead:

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The test lanes, CI matrix, project structure, and the plugin registry are in
[SDD.md](SDD.md) §13 and Appendix B.

## Known limitations

- A skill is instructions and a `cli:` entry is a command: slife2 serves no
  runner for either. The model reads the playbook and runs commands through the
  shell its tool set provides.
- Jobs are code: they run in `slife2-jobs` with the caller's identity and are
  not sandboxed. The top-level tool call is the approval point.
- There is no approval gate before a configuration edit, including `mcp_set`
  with a `command:` that records a program slife2 will start.

## License

MIT + NO CLAUDE License (MITNC-1.0): MIT-style terms for everyone except
Anthropic, PBC, who are granted no rights. See [LICENSE](LICENSE).
