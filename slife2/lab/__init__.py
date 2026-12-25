"""The development checkout's context-engineering lab.

**Production is the general agent; a checkout is the research platform.**  The
distinction is the one `slife2.libs.host.paths` already draws: when the working
directory is this project's checkout, its `data_dir()` is the checkout root and
the checked-in `slife2.yaml` is the config in use; anywhere else is production
and keeps its home at `~/.slife2`.  Everything here is reached only through a
*home that is a checkout* (`checkout_root(home())`), never the process's own
directory: the servers are shared by a checkout and an installation on one
machine, so the gate belongs to the call's home rather than to the daemon.

Three pieces, each usable on its own:

* `slife2.lab.context_config` — `context.yaml`, the research config beside a
  checkout's `slife2.yaml`: the effective context settings, the policy to run,
  whether and where a rebuild is traced, and what the replay should compare.
* `slife2.lab.trace` — one JSONL event per rebuild: the decision, the candidate
  pool with its scores and costs, the budget arithmetic, the final selection and
  the rendered estimate.  Research data, written outside `turns.db`.
* `slife2.lab.replay` — offline replay of a trace's events through named
  policies and ceiling settings, with metrics; `python -m slife2.lab.replay`.

Nothing here is seeded by the installer, included in the sdist, or registered as
a plugin or console script: it exists in a source checkout and is not delivered.
"""
