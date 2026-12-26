"""The `message_granularity` live-context kind (skeleton; not yet registered).

The same keep -> recall -> screen logic as `dual_granularity`, with the message
as the selection unit.  The agreed design, for the session that implements it:

**Decision call.**  One-shot, one system message (the contract: role,
material-is-not-instructions, task, legality, budget, schema) and one user
message (an in-memory JSON/CSV document — never a file, never the agent's own
message array).  The document starts with a header (the agent's system prompt,
preview-capped and fixed; the budget figure; the current work) and lists one
row per message: `id` (`turn_id.index`, the running turn `cur.N`), `role`,
`kind`, estimated tokens, and a bounded preview (head+tail with the omitted
count), so it grows with message count and not with content size.  Paging is by
turn boundary under the decision input budget; each page is one one-shot call
and the keeps are unioned; only the page holding the running turn asks the
recall query; a turn over the page budget first shrinks its previews and then
splits at message boundaries.

**Selection.**  `keep` over the in-hand messages -> recall (the existing
turn-level hybrid retrieval; a retrieved turn's messages become rows) -> the
screen keep over kept + recalled rows.  The answer is a keep-list.  The harness
closes legality — a tool exchange (assistant tool_calls and all its results)
moves whole; any kept message of a turn keeps that turn's opening user
message; the fixed rows (system prompt, running opening, running frontier) are
always kept — and enforces the budget (`ceiling * prompt_window - base`): over
budget, trim whole atoms earliest-first, never refuse.

**State.**  An ordered list of kept message addresses, kind-stamped in the
store (`context(kind, state)`); the system prompt is never in it; on save the
new turn's messages join it.  Transient mid-turn trim is a document over the
visible rows, applied as the turn's hidden set and reset at turn start / on
rebuild.

**Tools.**  Parameterless (`_context_select`, `_context_trim`,
`context_usage`): the agent never sees message ids; calling one triggers the
decision model inside the tool body.
"""
