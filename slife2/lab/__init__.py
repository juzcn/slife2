"""The context-engineering lab: the rebuild trace and its offline replay.

**Two pieces, both inert until asked for.**

* `slife2.lab.trace` — one JSONL event per rebuild, written by the context
  plugin when the home's `context.yaml` says `trace.enabled: true`: the
  decision, the candidate pool with its scores and costs, the budget
  arithmetic, the selection and the rendered estimate.  Research data, written
  outside `turns.db`.
* `slife2.lab.replay` — offline replay of those events through named policy
  definitions and ceiling settings, with metrics; `python -m slife2.lab.replay`.

The config itself is not here: `context.yaml` is a home file beside
`slife2.yaml`, delivered with it and read by `slife2.libs.host.context_config`;
`slife2.yaml`'s `context.policy` selects one of the definitions it holds.
Policies are implementations of `slife2.libs.turn.policy.ContextPolicy`.
"""
