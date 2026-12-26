# Changelog

All notable changes to slife2 are recorded here from 2026-12-17 onward.
Earlier history is in the git log and release tags.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- The `message_granularity` `messages.live_context` kind: the same
  keep → recall → screen logic with the message as the selection unit. The
  decision model reads an in-memory, paged message document (header: full
  system prompt, budget/usage, current work, in-hand turn index; one JSON row
  per message: id, role, kind, tokens, full message text) and answers a
  keep-list;
  the harness closes legality (a tool exchange whole, a kept message keeps its
  turn's opening, fixed rows always kept) and enforces the message budget
  (whole atoms trimmed earliest-first, never refused). Both keeps page every
  row under the decision model's context limit; recall has no budget control
  of its own, and the screen pages the merged rows in priority order — the
  first keep's messages first, then the recalled turns by hit rank; a message
  larger than one page splits into numbered parts carrying the same id so the
  decision model sees every character. The agent never sees a message id: its
  tools are parameterless (`_context_select`, `_context_trim`, `context_usage`).
  Settings add `decision_output` to the shared six. Both
  `dual_granularity` and `message_granularity` are defined in the shipped
  `context.yaml` and selected with `live_context.policy:`; `autoload` carries
  both kinds' harness tools so switching changes only that one line.
- `messages.tool_result` gains the `keep_head_tail_dump` kind: an oversized
  tool result keeps its head and tail (the bytes left after the `[DUMP:…]`
  address are split evenly between the two ends, by UTF-8 bytes), omits the
  middle with a bracketed line naming the omitted character count, and still
  dumps the whole output. `ToolResultPolicy` now owns the fitting (`fit`), and
  the runtime, agent tasks and the built-in default dispatch through the
  selected policy. The shipped `context.yaml` selects `keep_head_tail_dump`
  and keeps `keep_head_dump` as a selectable definition.

### Changed

- Switching `messages.live_context.policy` between `dual_granularity` and
  `message_granularity` keeps existing conversations: each codec reads the
  other shipped kind's persisted state as its equivalent selection (kept
  message addresses name their turns; dual turn ids join the message kind as
  whole turns and expand on restore), with no turn-store deletion or migration.
- A conversation's live context is now the `messages.live_context` kind's own
  opaque JSON value (the schema and the `context.turn_ids` column are
  unchanged — no file needs deleting, and the store stays policy-transparent).
  The kind's codec stamps its kind beside its state
  (`{"kind": ..., "state": ...}`): the store stores and returns the JSON value
  without reading it, a save advances it in the turn's transaction
  (`LiveAppend` → `on_turn_saved`), a restore or save under another kind is
  refused with the remedy, and the dual kind's codec reads a pre-stamp bare
  turn-id list as its own `{"turn_ids": [...]}` state, so existing turn stores
  open with no migration.
- The `messages.live_context` flow is the kind's runtime
  (`MessagesRuntime` in `slife2.libs.live_context.contract`): the live state
  codec and view (`present`, `live_id`), the turn-boundary calls
  (`boundary_call`, `trim_call`), the tool bodies (`apply_tool`), and the
  store-side `restore`/`rebuild`/`trim`/decision shaping the context plugin
  dispatches to. Hosts — the context plugin, the agent server, the agent-task
  server, `TurnRuntime`, the eval lane, the offline replay — resolve it from
  `policy.kind` via `registry.kind_runtime` and import no kind package; the
  live state is one runtime-owned object on `Loop`/`TaskTurn` (`live_state`).
  The dual kind's flow moved into `kinds/dual_granularity/runtime.py` with no
  behaviour change. Offline replay is per kind: the dual kind keeps its replay
  arithmetic in its package; `message_granularity` events are reported
  unreplayable until it has one.
- `messages.live_context` kinds are now isolated library packages under
  `slife2/libs/live_context/kinds/`: the registry builds a kind lazily by name
  and the kind owns its policy rules, settings class and `context.yaml`
  fields, harness tools (names, descriptions, schemas, helpers) and decision
  templates. The dual-granularity kind moved to `kinds/dual_granularity/`
  unchanged. The tool schema is policy-derived: `required_autoload(policy)` is
  the base required set plus the selected policy's tools, and the catalogue's
  model-visible harness set is the fixed base plus the policy's
  `model_visible_tools()`, so only the selected kind's harness pairs pass the
  gate.
- A home that is a checkout reads its own `machine.yaml` instead of
  `~/.slife2/machine.yaml`, by the same `checkout_root` test as `data_dir` asked
  of the home — so a client and the servers it spawns (whose home arrives as
  `--data-dir`) resolve one file. A checkout that renamed or dropped a machine
  key could otherwise be refused at startup by the older copy an installation
  had seeded.
- Context engineering is a tree of surfaces in `context.yaml` (format version
  2); there is no overall context policy. Each leaf surface defines its own
  named policies (`kind` + that surface's parameters) and selects one with
  `policy:`. Today `tool_schema` holds `tool_load` (`autoload_unload`:
  `threshold`, `autoload`), and `messages` holds `tool_result`
  (`keep_head_dump`: `bytes`) and `live_context` (`dual_granularity`).
  Future surfaces and sub-surfaces add a node without reshaping the format.
- `tool_load:` and `tool_result:` moved out of `slife2.yaml` into
  `context.yaml` (`tool_schema.tool_load`, `messages.tool_result`), and
  `slife2.yaml`'s `context:` section is gone; a leftover `context:`,
  `tool_load:` or `tool_result:` there is refused as an unknown key. The policy
  contracts split per surface: `MessagesPolicy` / `MessagesSettings` (was
  `ContextPolicy` / `PolicySettings`), `ToolLoadPolicy`, and
  `ToolResultPolicy`, each with its own kind registry.
  `Config.context_policy` is now `messages_policy` beside `tool_load_policy`
  and `tool_result_policy`. Eval and replay provenance also records the
  selected policy of every surface.
- A `messages.live_context` policy is a dual-granularity contract: a turn-granularity rebuild
  and a message-granularity compaction, used together. The `messages.live_context` policy
  interface (`slife2.libs.turn.policy.MessagesPolicy`) now covers the
  compaction's mechanical half as well as the rebuild's: `compact_view` renders
  the live view, `compact_due` decides when the selector is asked and projects
  its view and candidates, `compact_apply` hides the selection under the
  exchange rule, and `compact_usage` prices the view left. The shipped kind is
  renamed `dual_granularity` (was `whole_turn`) with `DualGranularityPolicy`;
  its rebuild and compaction behaviour are unchanged.
- `compact_at` moved from `slife2.yaml`'s `agent:` into the selected policy
  definition in `context.yaml`, beside the rebuild parameters, so policies may
  differ in their compaction threshold and the eval lane runs each definition's
  whole contract. A leftover `agent.compact_at` is refused at load; the shipped
  `dual_granularity` definition carries `compact_at: 0.9`.
- `context.yaml`'s `eval:` defaults, the context lab, replay provenance and the
  eval report now name the policy `dual_granularity` and record `compact_at` in
  their settings.
- The message-id scheme is part of the `messages.live_context` policy: a
  policy owns `turn_message_id`, `live_id`, `compact_schema`,
  `compact_selectable` and `compact_unknown` beside its compaction methods, and
  the loop's events, agent recording, the rebuild renderer, the servers and the
  `_context_compact` tool schema take the ids from the selected policy.
  `context.LIVE_REPLY` moves into the policy (`compact.live_schema` for the
  shipped kind). A compaction is defined in terms of the annotated live ids, so
  a policy kind that keeps this contract keeps the annotation too.
- An intermediate assistant message's thinking now carries its live id —
  `[MESSAGE:{"id": …}]` appended to the thinking text the model reads back,
  never to the assistant's own content — so a tool exchange is addressed and
  dropped by naming its thinking-carrying assistant message and every result.
  Empty-content tool results are annotated too (the note is their content), so
  every exchange member is nameable. The selector reads the same annotated
  view the model does (one annotation rule for both), inferring a
  thinking-less exchange leader's id the same way. A historical turn's opening user message
  is fixed, not annotated and not a drop candidate: every user message opens a
  turn, and hiding a historical opening would leave its answer without its
  question, lose the turn's `[TURN:]` footnote and could make the request start
  with an assistant message (which the Anthropic wire refuses). A historical
  turn's closing assistant message is fixed too (`compact.closing_ids`): every
  turn ends with an assistant reply, and a turn kept with its question but
  without its final reply is half a turn whether thinking is on or off, so its
  thinking is not annotated and it is not a drop candidate. A historical turn
  is dropped whole by `_context_rebuild`; compaction trims only the middle of a
  turn.
- The carried tail is one rule for both rebuild triggers: the running turn's
  messages from its opening user message on (`compact.opening`). The harness's
  automatic `_context_rebuild` right after a user message carries that one
  message; the agent's own mid-turn call carries the opening and everything
  appended since — only the message count differs, not the handling. `covered`
  as a stored loop/restore/view field is removed; the rebuilt list's `covered`
  (the opening's index in it) is the only count and drives `turn_opening`.

### Removed

- The home config's network/broker layout is now two explicit `a2a_*` sections
  in `slife2.yaml`: `a2a_subagent:` (broker `provider`/`host`/`port` plus `org`)
  and `a2a_peer_agent:` (optional broker keys plus `org`/`unit`). Their
  presence enables each network, `a2a_peer_agent` without broker keys shares
  `a2a_subagent`'s address, and `machine.yaml` loses its `broker:` section —
  it now holds only machine-singleton settings (`servers:`, `file-tunnel:`,
  `wsl_port_offset:`). A leftover `subagent:`, `peer_agent:`,
  `subagent_broker:`, `peer_agent_broker:` or machine `broker:` is refused as
  an unknown key.
- `--a2a-broker HOST:PORT` is removed from the CLI, along with its
  `SLIFE2_A2A_BROKER` environment override, `A2ASettings.overridden` and the
  “running mesh on another broker” refusal. Broker addresses come from the
  `a2a_subagent:` / `a2a_peer_agent:` config sections only.
- `agent.max_iterations` and the turn iteration cap are gone: a turn runs
  until the model answers without requesting a tool. `AgentLoop`,
  `TurnRuntime.make_loop`, `Loop` and `ToolCallStarted` no longer carry the
  cap; the tool panel's counter is the bare iteration (`(3)`); and a leftover
  `agent.max_iterations` in `slife2.yaml` is refused as an unknown key. The
  `[TURN-INTERRUPTED:…]` note remains for cancellations and other harness
  interruptions.
- The `agent:` section and `agent.system_prompt` are removed with it: the
  system prompt is always the shipped `system.j2` and is not configurable per
  home. `AgentSettings` and `Config.agent` are gone (`config.server("agent")`
  replaces `config.agent.server`), and a leftover `agent:` in `slife2.yaml` is
  refused as an unknown key.
- `agent-task.max_running` and `subagent.max_running` are removed, along with
  the `agent-task:` section (its only key) and both enforcement caps:
  `agent_task_start` no longer refuses past a concurrency limit and
  `subagent_create` no longer refuses past a subagent count. `AgentTaskSettings`,
  `Config.agent_task` and `SubagentSettings.max_running` are gone; a leftover
  `agent-task:` or `subagent.max_running` is refused as an unknown key.

## [0.8.0] - 2026-12-25

### Added

- `context.yaml` beside `slife2.yaml` defines the home's named context
  policies: each a `kind` (the implementation in `slife2.libs.turn.policy` —
  a turn's estimated cost, the recall budget, the fit, the render) plus its
  parameters (`ceiling`, `recall_page_limit`, `min_similarity`,
  `keyword_weight`, `rerank_min_score`). `slife2.yaml`'s `context.policy`
  selects one by name; the same kind can be defined twice under different
  names for comparison. The installer seeds `context.yaml` (the shipped copy
  follows the release, the old file is kept as `context-deprecated.yaml`) and
  the sdist ships it. `load_cached` stamps it, so edits reach the next call.
  The shipped `whole_turn` definition reproduces the previous behaviour
  exactly.
- The rebuild trace and offline replay: `context.yaml`'s `trace.enabled: true`
  writes one JSONL event per rebuild under `runtime/context-trace/` (decision,
  candidates with similarity and rerank scores, costs, budget, selection,
  rendered estimate, policy name and kind); `python -m slife2.lab.replay`
  replays recorded events through the named definitions and ceiling sweeps and
  writes a metrics report. Trace is off in the shipped file.
- The eval lane (`slife2.lab.cases`, `slife2.lab.eval`): a YAML case format
  with optional stored history, starting live context, task turns, a
  deterministic `expect` check and `relevant` history turns; `python -m
  slife2.lab.eval` runs the suite through the real agent/context/toolhub
  pipeline under each named policy, recording agent model calls through
  `RecordingBackend` and enabling rebuild traces per run, and reports per-run
  and per-policy success, context recall and cost (tokens, iterations, context
  size, rebuilds, wall time) plus paired comparisons and CSV exports. The CLI
  brings the machine's servers up unless `--no-start` is given.
- Relevance labels (`slife2.lab.labels`): a JSONL file maps an event id (or
  `database@at`) to the relevant turn ids; `slife2.lab.replay --labels` scores
  the recorded funnel stages (Recall@k, MRR, nDCG@k) and every replayed policy
  (context recall, precision, hit rate) and names unmatched label keys.
- Bootstrap intervals and paired comparisons in both reports
  (`slife2.lab.analysis`): `--confidence`, `--resamples`, `--seed`; continuous
  differences use a percentile bootstrap interval and a sign-flip permutation
  test, binary ones an exact McNemar test. Replay also writes `--csv` summary
  and `--outcomes` per-event tables.
- Reproducibility provenance: trace events carry an `id`, `slife2_version` and
  the recall's `embedder`/`rerank_model` facts; the replay report (version 2)
  records policy definitions/settings, trace digests and statistics settings.

### Changed

- Context replay reapplies the policy's score floors (`min_similarity`,
  `rerank_min_score`) from the recorded funnel instead of reusing the recorded
  order, and recomputes candidates it admits; `keyword_weight` and
  `recall_page_limit` shaped the live retrieval and are inherited from the
  event, with a definition that changes them flagged in `inherited_differences`.
  An event recorded under `no_headroom` (no candidate pool) replayed under a
  larger ceiling is counted as `pool_missing` rather than read as an empty
  recall.
- `slife2.yaml`'s `context:` section now reads only `policy`; the five context
  parameters moved into the selected policy definition in `context.yaml`, and
  the old keys are refused at load.

- Every turn now ends with an assistant message: a cancelled turn, or one cut
  short at `agent.max_iterations`, closes with the harness's
  `[TURN-INTERRUPTED:{"by": …, "reason": …}]` note instead of leaving the record
  on `user` or `tool`. A cancellation after the answer was appended adds
  nothing; the restored transcript draws the note as the harness's line.
- `_turn_compact` is renamed `_context_compact`, and its helper
  `__context_compact_helper`: the tool drops messages from the current context
  view, not only the running turn.
- Tool list trimming moved into loading: `func_tool_load` enforces
  `tool_load.threshold` when a load passes the cap, evicting the least recently
  used tool(s) and naming them in the answer's `unloaded` list. The harness no
  longer calls an unload tool after a turn, so a completed turn is not left
  ending with a tool pair. `_func_tool_unload` is renamed `func_tool_unload` and
  is an ordinary model tool that requires one or more names to remove; the
  budget is enforced only by loading.
- The context rebuild no longer cuts the decision's kept turns to fit the token
  budget: `keep` is the conversation's in-hand context and runs as chosen. The
  ceiling bounds only what recall may add — its budget is `ceiling × prompt
  window` minus the kept turns' estimate — and when the kept turns already use
  it, no recall runs and the report says so (`no recall: the kept turns already
  use the budget`). Recall candidates the remaining budget could not fit are
  named in the report by turn id (`over budget, not recalled`), so the agent
  knows they exist and can `turn_read` them.
- A subagent behaves as a headless agent attached to its maker. Its turns are
  unattended like a `--headless` window's, its prompt states that nobody is
  watching, and the result of a task it starts or a background call it makes
  comes back to its own conversation — the agent-task handle
  (`agent_task_list`/`status`/`cancel` and the name) is the calling
  conversation's. `peer_agent_take_post` and `peer_agent_leave_post` refuse a
  subagent caller; a `--headless` window declares its turns `watched=false`, so
  `_approve` and blocking surfaces follow the no-person rule (an unattended org
  post still refuses a local request).
- License changed from MIT to the MIT + NO CLAUDE License (MITNC-1.0):
  MIT-style terms for everyone except Anthropic, PBC and its affiliates,
  who are granted no rights. pyproject.toml declares
  LicenseRef-MITNC-1.0 and drops the OSI MIT classifier.
- Upgraded to mcp 2.4.0 and fastmcp 4.2.10 (declared floors raised to
  match). A lost link is now the SDK's `ConnectionClosedError` rather than a
  code match, so a peer error carrying the same code is treated as an answer;
  the loopback client uses FastMCP's `StreamableHttpTransport` with no HTTP
  read timeout, so a request deadline no longer closes the whole session.
- One client path for our own plugins: the toolhub's held upstream links now
  use the shared `protocol.plugin_client` and `protocol.plugin_transport`
  (modern handshake, shared HTTP clocks, no SSE ceiling) and verify the
  plugin's advertised identity, instead of the external gateway's legacy
  `mcp_config` path. External MCP servers keep the gateway client, transport
  and SSE ceiling.

### Fixed

- Context replay on a home that never enabled tracing reports zero events
  instead of failing to open the missing `runtime/context-trace` path as a file;
  an explicit missing `--trace` and a `--ceiling` outside `(0, 1]` are clean CLI
  refusals. A replay now mirrors the live recall when its budget is non-positive
  (`headroom: none`, no candidates over budget), refuses a damaged turn body,
  and counts overflow/utilization only over events with a prompt window.
- `context.yaml`'s omitted `eval.policies` defaults to the defined policy names
  (sorted), so a home whose only definition is not named `whole_turn` loads
  without writing an `eval:` section.
- The e2e stack fixture writes `context.yaml` beside `slife2.yaml`, so the
  end-to-end lane loads a home after the policy-definition split.

- MCP protocol compliance in the shared plugin layer: tool errors keep their
  kind through masking — `-32021` MissingRequiredClientCapability stays a
  JSON-RPC error with HTTP 400, an unknown tool returns `-32602`, invalid
  arguments stay tool results with `isError`, and a foreign home in `_meta` is
  `-32602` instead of `-32603`. `house_server` preserves authored JSON Schema
  2020-12 schemas as written (`$defs`, `$anchor` and `$ref` survive
  `tools/list`); generated schemas are still dereferenced so model providers
  see their constraints inline. The A2A `join` keepalive increments its
  progress value on every notification instead of repeating 0.
- Decision calls are one-shot over the conversation's text: the rebuild
  decision and the recall screen no longer read past tool calls, results or
  reasoning (so a past `_context_rebuild` pair such as an empty
  `keep.turn_ids: []` is not an example to copy), and the live selector's view
  drops past decision pairs. The agent's own conversation and record keep their
  tool pairs unchanged.
- The anthropic-messages adapter replays the model's own thinking back to it
  when the gateway signs no thinking block (bailian's Anthropic-compatible
  endpoint): a message with readable `thinking` and no opaque reasoning payload
  goes back as an unsigned `thinking` block while thinking is asked for, so a
  tool loop's next call sees the reasoning it already produced instead of
  re-thinking from content and tool pairs. Signed blocks stay bound to the
  model that produced them.

## [0.7.0] - 2026-12-19

### Added

- TUI display modes `classic` and `live` (`tui.display:`), toggled with `Ctrl+L`
  and shown in the status bar. Live mode redraws the history after a context
  rebuild and hides messages a turn compaction hides; switching back to classic
  restores the classic transcript. The toggle writes the choice back to the
  config so the next start restores it.
- The `eps-data` remote MCP server (`https://mcp.sozdata.com/mcp`, Streamable
  HTTP, Bearer auth via `SOZDATA_API_KEY`).

### Changed

- Context decision argument assembly moved into the agent-invisible helper
  tools `__context_rebuild_helper` and `__turn_compact_helper`. A helper's
  only failure is its own LLM call; that failure is written as the harness
  tool pair's result (`argument assembly failed: <reason>`), and the harness
  tool itself validates every argument it receives.
- The bundled `arxiv` MCP server installs its package from the Tsinghua PyPI
  mirror (`UV_DEFAULT_INDEX`).

### Fixed

- MCP tool results include `structuredContent` as JSON in the text unless the
  text blocks already carry it, so a server that points at the structured form
  in its text and keeps the answer only there no longer hides the data.

[Unreleased]: https://github.com/juzcn/slife2/compare/v0.8.0...HEAD
[0.8.0]: https://github.com/juzcn/slife2/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/juzcn/slife2/compare/v0.6.0...v0.7.0
