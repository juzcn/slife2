#
# The real slife2 distribution in a container. The build context is the slife2
# checkout, and the project's own installer runs inside the image, exactly as it
# does on macOS and Linux. The shipped slife2.yaml is used unchanged: this is
# not a reduced bench configuration.
#
# The default base supplies Python 3.13.  A task harness whose images are
# older than the base (Debian 12's glibc cannot run a Debian 13 Python) builds
# with --build-arg BASE_IMAGE=debian:12-slim; the installer then provides a
# uv-managed standalone Python 3.13, whose glibc floor is low enough for those
# task images.
ARG BASE_IMAGE=python:3.13-slim
FROM ${BASE_IMAGE}

ARG DEBIAN_FRONTEND=noninteractive

# The platform packages the installer's requirements name — curl/git/ssh, the
# tools its downloads need, mosquitto and ripgrep — are installed here. The rest
# — uv, Node 24, the venv, credstore, cloudflared, yt-dlp, browser-harness and
# every configured MCP/REST launcher — is `scripts/install.sh`'s work, the same
# one a macOS or Linux host runs. The base image supplies Python 3.13, which the
# installer checks exactly as it checks `python@3.13` on macOS. mosquitto is a
# system package so the installer does not have to unpack Debian packages into
# ~/.local as a non-root user; ssh is the localhost.run tunnel's client.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
      bash ca-certificates curl git openssh-client xz-utils unzip dpkg \
      mosquitto mosquitto-clients ripgrep \
 && ln -sf /usr/sbin/mosquitto /usr/local/bin/mosquitto \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 --shell /bin/bash slife2

WORKDIR /opt/slife2
COPY --chown=slife2:slife2 . /opt/slife2
# COPY --chown sets the copied entries; the directory WORKDIR created is still
# root's, and the installer needs to create .venv beside the sources.
RUN chown -R slife2:slife2 /opt/slife2

USER slife2
ENV HOME=/home/slife2 \
    PATH=/home/slife2/.local/bin:/opt/slife2/.venv/bin:/usr/local/bin:/usr/bin:/bin \
    SLIFE2_RUNTIME_DIR=/home/slife2/.slife2/runtime \
    PYTHONPATH=/opt/slife2-bench/py

# **The installer needs the shim too.**  Docker Desktop's kernel looks like
# WSL to credstore, and the installer reads the configuration (which resolves
# `${VAR}`) before the venv exists — so the venv copy below cannot protect it.
# The old `PYTHONPATH` placement is kept for the build; the venv copy is what a
# task container's filesystem inherits, because a snapshot carries no `ENV`.
COPY --chown=slife2:slife2 docker/sitecustomize.py /opt/slife2-bench/py/sitecustomize.py

# Package indexes the build uses.  The defaults are the public ones; a build in
# China passes the mirrors `docker/build-cn.sh` names, or the four
# --build-arg values directly.  `scripts/install.sh` uses uv, pip, Node's own
# dist server and npx; each program reads the variable named here.
ARG UV_DEFAULT_INDEX=https://pypi.org/simple
ARG PIP_INDEX_URL=https://pypi.org/simple
ARG NPM_CONFIG_REGISTRY=https://registry.npmjs.org
ARG NODE_MIRROR=https://nodejs.org/dist
ENV UV_DEFAULT_INDEX=$UV_DEFAULT_INDEX \
    PIP_INDEX_URL=$PIP_INDEX_URL \
    npm_config_registry=$NPM_CONFIG_REGISTRY \
    NODE_MIRROR=$NODE_MIRROR

# The project's installer: Python 3.13, the venv, the external programs the
# shipped configuration names, and the credential hints. Running it is the
# point; a hand-built venv would be a different distribution.
RUN bash scripts/install.sh

# Docker Desktop's kernel looks like WSL to credstore; this shim makes it use
# the native Linux backend instead of trying powershell.exe. See the file.
# **Inside the venv, not on `PYTHONPATH`.**  A task container is built from this
# image's filesystem, and a filesystem snapshot carries no `ENV` — so a shim
# reached only through an environment variable disappeared with it, and the
# first credential lookup in that container died on `powershell.exe`.  A
# `sitecustomize` in the venv's own site-packages is inherited by every
# interpreter that uses the venv, with nothing to export.
RUN site="$(/opt/slife2/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" \
 && cp /opt/slife2/docker/sitecustomize.py "$site/sitecustomize.py"

# Install **every** external source's package, and the browsers.  The bench's
# task containers unpack this image and its tool gate waits for each source to
# report ready; a cold `npx`/`uvx` install is exactly what a 180 s connect
# budget cannot cover, and a source that misses it fails the trial.  The list is
# the config's, not this file's — see docker/prewarm.py — and a failure fails
# the build rather than leaving an invisible hole.
COPY --chown=slife2:slife2 docker/prewarm.py /opt/slife2-bench/prewarm.py
RUN /opt/slife2/.venv/bin/python /opt/slife2-bench/prewarm.py

# **Both browser sources drive the installed Google Chrome.**  @playwright/mcp
# defaults to `channel: chrome` and chrome-devtools-mcp to `stable`; both look
# for /opt/google/chrome/chrome, and a tool call against a bundled Chromium
# fails with "Chromium distribution 'chrome' is not found".  The package
# install needs root; its own npm cache and HOME keep the slife2 user's
# `_npx` tree and `~/.cache` user-owned, which is what the tar ships.
USER root
RUN HOME=/root npm_config_cache=/tmp/root-npm \
      npx -y playwright@latest install chrome \
 && rm -rf /tmp/root-npm /root/.cache
USER slife2

COPY --chown=slife2:slife2 docker/entrypoint.sh /usr/local/bin/slife2-entrypoint
RUN chmod +x /usr/local/bin/slife2-entrypoint

EXPOSE 24000
ENTRYPOINT ["/usr/local/bin/slife2-entrypoint"]
