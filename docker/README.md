# slife2 container distribution

This image is the **real slife2 distribution**, not a reduced bench build:

- the source and `slife2.yaml` come from the slife2 checkout unchanged;
- the project's own `scripts/install.sh` runs inside the image (Python 3.13, the
  venv, Node/npx, cloudflared, yt-dlp, browser-harness, mosquitto, the
  configured MCP servers' launchers);
- the shipped `slife2.yaml` is used as-is, including `desktop-commander`, the
  subagent/peer broker, media, file-tunnel, skills and the full tool autoload
  list.

The shell is Desktop Commander (`desktop-commander__start_process`), running
inside this container. That is why this image can be the environment a
Terminal-Bench task runs in: commands issued by the model see the task's
filesystem, not the host's.

## Build

From the slife2 checkout:

```bash
docker build -f docker/Dockerfile -t slife2:local .
```

The Dockerfile uses the public package indexes by default. A build whose
network reaches the mainland-China mirrors better passes them explicitly:

```bash
bash docker/build-cn.sh            # macOS, Linux, Git Bash
```

```powershell
powershell -ExecutionPolicy Bypass -File docker\build-cn.ps1   # Windows
```

Both scripts pass `--build-arg` values for PyPI (Tsinghua), npm and Node
(npmmirror). `SLIFE2_IMAGE` changes the tag, and extra arguments go to
`docker build`; the Dockerfile's four `ARG`s can also be overridden directly.

### Portable runtime for older task images

The default base is `python:3.13-slim`, which is Debian 13; its Python needs
GLIBC 2.38, so a Debian 12 task image cannot run it. Building with
`BASE_IMAGE=debian:12-slim` lets `scripts/install.sh` provide a uv-managed
standalone Python 3.13, whose glibc floor is low enough for those task images.
The Terminal-Bench full in-container mode mounts this image as
`slife2:portable`:

```bash
bash docker/build-cn.sh --build-arg BASE_IMAGE=debian:12-slim -t slife2:portable
```

```powershell
powershell -ExecutionPolicy Bypass -File docker\build-cn.ps1 --build-arg BASE_IMAGE=debian:12-slim -t slife2:portable
```

The runtime is mounted into the task container at its image paths; the task
image itself supplies the task's tools. Alpine/musl task images are outside
this runtime's coverage.

`.dockerignore` keeps the virtualenv, agent data and test caches out of the
build context. The image is large (about 4.5 GB): it contains the full
installer's programs, not a minimal agent.

## Run

Start the real agent headless (the same window, without a display); the keys
come from the environment (see Credentials):

```bash
docker run --rm -it --env-file slife2.env slife2:local
```

Run one prompt and exit:

```bash
docker run --rm -it --env-file slife2.env \
  slife2:local 'Use the shell tool to run `pwd; echo CONTAINER-OK` and report the output.'
```

The one-shot mode starts the whole stack, then acts as an A2A peer: it sends
the prompt to the headless window as a `task_request`, waits for the model's
own `task_response`, prints that terminal reply, and stops the stack. The probe
is `slife2.clients.a2a`; the entrypoint's one-shot calls `slife2 probe --prompt
'…'`, and so can a shell in the image. Nothing reads the turn store: the answer
is the task's terminal frame, and the window's progress frames are its own
business. The answer is on stdout; the agent and task id are on stderr.

`slife2 probe --channel agent-task` asks through an agent task, whose delivered
`agent-task:<name>` message is the answer; `--channel tui` submits directly to
the window as a person's typing, and the next turn that ends after it is the
answer. The one-shot above runs the default A2A road.

**The retry ladder is the readiness wait.** A window joins the mesh a moment
after `slife2 run` opens it (which is after every server is ensured and the
catalogue is built); a request published before then finds no responder and is
repeated by the requester. The first attempt that lands after the window is
online is the one that runs. A task that is never completed — no window, or a
model that never sends `task_response` — fails the run.

## Credentials

The container has no OS keyring, so a key is an environment variable. The build
runs `scripts/install.sh`, whose log lists every credential the shipped
configuration names; write those into a file, one `KEY=value` per line, and
pass it with `--env-file` — not `-e KEY=...`, which puts the value in the
process table:

```bash
cat > slife2.env <<'EOF'
DEEPSEEK_API_KEY=...
SILICONFLOW_API_KEY=...
SERPER_API_KEY=...
EOF

docker run --rm -it --env-file slife2.env slife2:local
```

A mounted `slife2.yaml` whose values are literals is the other supported
source.

Useful environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `SLIFE2_PROMPT` | none | One-shot prompt for a launcher that cannot pass it as the command argument. Omit to keep the stack running. |
| `SLIFE2_AGENT` | `slife2` | The agent name (the headless window's claim and the probe's target). |
| `SLIFE2_BENCH_TURN_TIMEOUT` | `3600` | Seconds the probe waits for the task's terminal reply. |

The image runs as the non-root user `slife2`. The checkout (and therefore the
data directory) is `/opt/slife2`; the runtime directory is
`/home/slife2/.slife2/runtime`. Mount volumes there if the data should outlive
the container.

## Notes

- The full configuration names many external services (Serper, Tavily, AMap,
  Baidu, SiliconFlow, media providers, ...). Missing credentials are resolved
  lazily: the stack starts, and a tool that needs a key fails at the call. A
  basic turn needs `DEEPSEEK_API_KEY` (the default chat provider) and
  `SILICONFLOW_API_KEY` (the default embedding provider): every turn is
  embedded before it is saved, so a missing embedding key fails the turn.
- The `slife2` command in the image is the checkout's `.venv/bin/slife2`; the
  installer's `uv run slife2` is equivalent.
- Every enabled `mcp:`/`rest-api:` source is **installed** at build time by
  `docker/prewarm.py`, from the shipped config rather than a list in the file:
  an `npx` source fills the same `_npx/<hash>` tree `npx -y <spec>` would use,
  a `uvx` source builds the same environment `uvx <pkg>` reuses. The packages'
  install scripts run with them, which is what pulls Chrome for Testing into
  `~/.cache/puppeteer`. Nothing is started, so a server that ignores EOF cannot
  hang the build, and a failed install fails the build.
- Both browser sources drive the **installed Google Chrome**, not a bundled
  Chromium: `@playwright/mcp` defaults to `channel: chrome` and
  `chrome-devtools-mcp` to `stable`, and both look for
  `/opt/google/chrome/chrome`. The image installs that package with
  `playwright install chrome`. Chrome's own sandbox needs a PID namespace the
  container runtime may refuse (`Failed to move to new namespace`); where it
  does, a browser call needs `--no-sandbox`, which is a runtime decision, not an
  image one. Starting the server and listing its tools do not need a browser.
- Docker Desktop's kernel reports as WSL in `/proc/version`, so credstore would
  pick its WSL backend and look for `powershell.exe`. `sitecustomize.py` makes
  it treat the container as native Linux. It is installed **into the venv's
  site-packages**, so it travels with a filesystem copy of this image (a task
  container carries no `ENV`) and needs no `PYTHONPATH`. Missing `${VAR}`
  references then stay unresolved, which is slife2's documented lenient
  behavior; pass real values through the environment.
- This is the image the benchmark should run **inside** the task container
  (or build its task image from). The host-side bare adapter in
  `slife2-bench` is not this path.
