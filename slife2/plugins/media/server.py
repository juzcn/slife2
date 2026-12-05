"""slife2-media — generation: an image, a video, speech, and a transcript.

The `media` plugin, and the four capabilities are the whole of it:

    generate_image      draw a picture from a prompt
    generate_video      render a video, optionally from one
    text_to_speech      say something out loud
    transcribe_audio    write down what an audio file says

**A plugin, by SDD §2.4's test.**  It holds a provider's key and speaks to
somebody else's endpoint, so it is a process rather than a library — the same
row of that table as the model backends and the embeddings server, and for the
same reason: a library would put the key in every importer.

**One section, several vendors, and the config says which speaks what.**  The
`media:` section is a provider table like `providers:` or `embeddings:`, with one
difference that shapes this module: an *entry* here declares what each of its
models is for (`kind: image`), because "which model draws pictures" is a fact
about a model rather than about a vendor.  `MediaSettings.resolve` is the four
step search that answers it, and `slife2/plugins/media/adapters.py` is the translation
layer — so this file never learns a vendor's name either.

**The four tools carry no provider addressing of their own.**  A caller names a
model only to override the configured default, and an `output` only to name the
file; everything else — endpoint, key, the model's own parameters — is the
config's, which is what makes "switch to the cheap image model" a config edit
rather than a new call.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import re
import tempfile
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastmcp import Context, FastMCP
from fastmcp.exceptions import ToolError

from slife2.libs.host.config import (
    MEDIA_SERVER_NAME,
    Config,
    ConfigError,
    MediaProviderSettings,
    for_the_call,
    load_cached,
)
from slife2.libs.host.paths import local_path, work_dir
from slife2.libs.plugin.audience import FOR_THE_MODEL
from slife2.libs.plugin.protocol import conversation_reader, house_server, serve_plugin
from slife2.plugins.media.adapters import (
    MediaAdapter,
    MediaAdapterError,
    create_adapter,
    media_dir,
    merge_params,
)

logger = logging.getLogger(__name__)

#: Whose directory a call writes into, refused rather than guessed.  One
#: process serves every agent, so the conversation is a fact only the caller has.
conversation_of = conversation_reader("agent directory to write into", "the directory")

SERVER_NAME = MEDIA_SERVER_NAME

#: This server's key in the config's `servers:` table, and the section it owns.
CONFIG_KEY = "media"

INSTRUCTIONS = (
    "Generation: images, video, speech and transcripts, from the `media:` "
    "providers. Each tool writes where `output` names — a relative path is "
    "relative to this conversation's work directory — or into the media directory. The two "
    "file-to-file tools are `transcribe_audio` (an audio `input`, answered as "
    "text or written to `output`) and `text_to_speech` (a text file in `input` "
    "when `text` is empty). `generate_video` can take minutes; a long render "
    "times out on the wait while the job keeps running at the provider."
)

# ── The one bound a caller can be wrong about ────────────────────────────────
# An image size is the argument a model gets *plausibly* wrong — "2048x2048" for
# a model whose floor is 768 — and the vendor's own refusal arrives after the
# call has been paid for.  The *spelling* is checked here, because `WIDTH*HEIGHT`
# is what every tool documents and every adapter takes.  The pixel *range* is a
# vendor's own fact, so it is checked in the adapter that knows it
# (`DashScopeAIGCAdapter.generate_image`): one provider's numbers refused in
# another's name is a sentence that lies about the provider actually called.

#: `1024*1024`, `1024x1024`, `1024 X 1024` — the three ways this gets written.
_SIZE = re.compile(r"^(\d+)\s*[xX*]\s*(\d+)$")


def check_size(size: str) -> str:
    """A size the caller wrote, or a sentence saying why it is not one.

    Empty passes: "whatever the model defaults to" is a valid thing to want, and
    the config's own `params` may already say it.  The grammar is the whole of
    this check — whether the pixels are a range the provider takes is the
    adapter's question, asked where the provider is known.
    """
    if not size.strip():
        return ""
    matched = _SIZE.match(size.strip())
    if matched is None:
        raise ToolError(
            f"{size!r} is not a size. Write it as `WIDTH*HEIGHT`, "
            f"two whole numbers — `1024*1024`."
        )
    return size.strip()


class Media:
    """The config, and one adapter per provider that has been used.

    **Adapters are built on first use and kept**, because each holds an HTTP
    client with a connection pool: rebuilding one per call would handshake for
    every image.  The map is keyed by provider name, so two calls that name the
    same provider share a client and two providers never do — which is also what
    keeps one vendor's `Authorization` header off another's connection.
    """

    def __init__(
        self,
        config: Config,
        *,
        source: Callable[[], Config] | None = None,
        adapters: dict[str, MediaAdapter] | None = None,
    ) -> None:
        #: The config this process started on; `source` is what makes the
        #: **caller's** home's `media:` the one a call is served from.  A
        #: shared server started in one home must not answer another home's
        #: call with the first home's providers.
        self._config = config
        self._source = source
        self._injected = dict(adapters or {})
        #: `(config object, provider name)` -> adapter.  The key carries the
        #: config because two homes may name a provider the same and mean
        #: different endpoints or keys; one client per name would cross them.
        self._adapters: dict[tuple[int, str], MediaAdapter] = {}
        #: Keep each config alive while its adapters are held: `id` is the key,
        #: and a collected object could hand its id to the next home's config.
        self._held: dict[int, Config] = {}

    def _current(self) -> Config:
        """The config this call is served from — the caller's home's."""
        config = for_the_call(self._source, self._config)
        self._held[id(config)] = config
        return config

    def adapter(self, provider: MediaProviderSettings) -> MediaAdapter:
        """The adapter for one provider in one config, built on first use."""
        if (injected := self._injected.get(provider.name)) is not None:
            return injected
        config = self._current()
        key = (id(config), provider.name)
        found = self._adapters.get(key)
        if found is None:
            found = create_adapter(provider)
            self._adapters[key] = found
        return found

    def resolve(self, kind: str, model: str) -> tuple[MediaProviderSettings, Any]:
        """`(provider, model entry)` for one call, or a refusal to read.

        `ConfigError` is turned into a `ToolError` here rather than at each tool:
        "no image model configured" is the same sentence whichever of the four
        asked, and the config's own words for it are already the right ones.
        """
        try:
            return self._current().media.resolve(kind, model)
        except ConfigError as exc:
            raise ToolError(str(exc)) from exc

    def output(self, ctx: Context) -> Path:
        """The default place for this call's artifact: `agents/<agent>/media/`.

        The agent comes from the call, like every other per-agent fact in this
        system: one process serves every agent, so "whose work is this" is
        something only the caller can say — and a call that does not say is
        refused rather than written under somebody else's name.  A caller that
        named an `output` path does not use this.
        """
        agent, subagent = conversation_of(ctx)
        return media_dir(agent, subagent)

    async def close(self) -> None:
        for adapter in self._adapters.values():
            try:
                await adapter.close()
            except Exception:  # noqa: BLE001 — a close on the way out
                logger.debug("media adapter did not close cleanly", exc_info=True)


def _input_path(ctx: Context, value: str) -> Path:
    """A local path as the agent's working directory sees it.

    A relative path is resolved against that directory — the one its own tools
    run in — because this process serves every agent and has no cwd of its own
    to mean.  An absolute path is used as written.

    The rule is `slife2.libs.host.paths.local_path`'s, with this conversation's
    work directory as its base — the drive-relative refusal included, which
    arrives as a `ValueError` and is a tool's to answer as a `ToolError`.
    """
    agent, subagent = conversation_of(ctx)
    try:
        return local_path(value, base=work_dir(agent, subagent))
    except ValueError as exc:
        raise ToolError(str(exc)) from exc


def _reference_path(ctx: Context, value: str) -> str:
    """A reference image as the adapter takes it: URL/URI, or a local path."""
    if not value or value.startswith(("http://", "https://", "data:")):
        return value
    return str(_input_path(ctx, value))


def _output_path(ctx: Context, output: str) -> Path | None:
    """The file the caller named, or None for the media directory."""
    if not output.strip():
        return None
    return _input_path(ctx, output)


async def _make_parent(target: Path) -> None:
    try:
        await asyncio.to_thread(target.parent.mkdir, parents=True, exist_ok=True)
    except OSError as exc:
        raise ToolError(f"could not create {str(target.parent)!r}: {exc}") from exc


async def _read_text(ctx: Context, value: str) -> str:
    """A text file the caller named, read off the event loop."""
    path = _input_path(ctx, value)
    try:
        return await asyncio.to_thread(path.read_text, encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        # A `UnicodeDecodeError` is not an `OSError`, and a text file saved in
        # the machine's own codepage is the ordinary case this refusal is for.
        raise ToolError(f"could not read {value!r} as UTF-8 text: {exc}") from exc


async def _place(written: str, target: Path) -> None:
    """Move one adapter's artifact to the path the caller named.

    **The old file is replaced by a complete one or not at all.**  The move is
    `Path.replace`, a rename in the destination's own directory: every adapter
    writes into `outputs_dir`, and the caller sets that to `target.parent`, so
    source and target are on one filesystem by construction.  The previous
    order removed `target` first and then moved, so a failed move left the
    caller with neither the old file nor the new one; and the `shutil.move`
    fallback it kept could copy half a file over the old one before failing.
    A same-directory replace is atomic, so a refusal leaves the old document
    exactly as it was and the artifact at its generated name.
    """

    def move() -> None:
        source = Path(written)
        if source == target:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        source.replace(target)

    try:
        await asyncio.to_thread(move)
    except OSError as exc:
        raise ToolError(f"could not write {str(target)!r}: {exc}") from exc


def build_server(
    config: Config,
    *,
    source: Callable[[], Config] | None = None,
    adapters: dict[str, MediaAdapter] | None = None,
) -> FastMCP:
    """Build the media server.

    `adapters` is the seam, and it is the one worth having: every test of the
    four tools drives a fake adapter, so what is under test is the *tool* half
    (which provider, which model, which parameters, which output path) with no
    HTTP anywhere.  The adapters' own shapes are tested against a fake transport in
    `tests/plugins/media/test_media.py`, which is the other half.
    """
    media = Media(config, source=source, adapters=adapters)

    @asynccontextmanager
    async def lifespan(_server: FastMCP):
        try:
            yield {}
        finally:
            await media.close()

    mcp: FastMCP = house_server(
        SERVER_NAME, instructions=INSTRUCTIONS, lifespan=lifespan
    )

    @mcp.tool(name="generate_image", meta=FOR_THE_MODEL)
    async def generate_image(
        ctx: Context,
        prompt: str,
        model: str = "",
        size: str = "",
        image: str = "",
        output: str = "",
    ) -> str:
        """Draw an image from a description, and answer where it was written.

        The picture is a file on this machine: copy it, or save it into the
        cabinet, to keep it.

        Args:
            prompt: What the image should be.
            model: `provider/model`, or a bare name. Empty uses the configured
                default for images.
            size: `WIDTH*HEIGHT`, e.g. `1024*1024`. Empty uses the model's own
                default.
            image: A picture to work from — a local path, an `http(s)` URL or a
                `data:` URI. A relative path is relative to this conversation's
                work directory. For models that take a reference image.
            output: A file path for the image. A relative path is relative to
                this conversation's work directory. Empty writes a generated name into your
                media directory.

        Returns:
            The file's path, as text.
        """
        wanted = check_size(size)
        provider, entry = media.resolve("image", model)
        params = merge_params(entry.params, {"size": wanted} if wanted else {})
        reference = _reference_path(ctx, image)
        target = _output_path(ctx, output)
        if target is None:
            outputs_dir = media.output(ctx)
        else:
            await _make_parent(target)
            outputs_dir = target.parent
        written = await _run(
            "image",
            lambda: media.adapter(provider).generate_image(
                model=entry.model,
                prompt=prompt,
                size=wanted,
                image=reference or None,
                outputs_dir=outputs_dir,
                extra_params=params,
            ),
        )
        if target is None:
            return written
        await _place(written, target)
        return str(target)

    @mcp.tool(name="generate_video", meta=FOR_THE_MODEL)
    async def generate_video(
        ctx: Context,
        prompt: str,
        model: str = "",
        image: str = "",
        resolution: str = "",
        ratio: str = "",
        duration: int = 0,
        output: str = "",
        # The model's own argument rather than a budget of ours: it is the
        # schema's default, the tool reads it, and there is nothing here to
        # route through the registry.
        timeout: float = 0,  # timeouts: the model's number, not ours
    ) -> str:
        """Render a video from a description, and answer where it was written.

        A render takes minutes: one that outruns `timeout` fails, with the
        provider's job id in the message so the same render can be asked after
        there instead of paid for twice. Nothing here fetches it back — a call
        that outran its own patience is told what became of it and nothing more.

        Args:
            prompt: What happens in the video.
            model: `provider/model`, or a bare name. Empty uses the configured
                default for video.
            image: A first frame to animate, as a local path or a URL. A
                relative path is relative to this conversation's work directory. For
                image-to-video models.
            resolution: `720P`, `1080P`. Empty uses the model's own default.
            ratio: `16:9`, `9:16`, `1:1`. Empty uses the model's own default.
            duration: Seconds. Zero uses the model's own default.
            output: A file path for the video. A relative path is relative to
                this conversation's work directory. Empty writes a generated name into your
                media directory.
            timeout: How long to wait, in seconds. Zero or less uses the
                default.

        Returns:
            The file's path, as text.
        """
        provider, entry = media.resolve("video", model)
        given: dict[str, Any] = {}
        if resolution:
            given["resolution"] = resolution
        if ratio:
            given["ratio"] = ratio
        if duration:
            given["duration"] = duration
        params = merge_params(entry.params, given)
        reference = _reference_path(ctx, image)
        target = _output_path(ctx, output)
        if target is None:
            outputs_dir = media.output(ctx)
        else:
            await _make_parent(target)
            outputs_dir = target.parent
        written = await _run(
            "video",
            lambda: media.adapter(provider).generate_video(
                model=entry.model,
                prompt=prompt,
                image=reference or None,
                outputs_dir=outputs_dir,
                extra_params=params,
                deadline_s=timeout if timeout > 0 else None,
            ),
        )
        if target is None:
            return written
        await _place(written, target)
        return str(target)

    @mcp.tool(name="text_to_speech", meta=FOR_THE_MODEL)
    async def text_to_speech(
        ctx: Context,
        text: str = "",
        input: str = "",
        output: str = "",
        model: str = "",
        voice: str = "",
    ) -> str:
        """Say something out loud, into an audio file, and answer where it is.

        **The file-to-file case.**  `input` names a text file to read when
        `text` is empty; `output` names the audio file to write.  With neither
        `text` nor `input`, there is nothing to say.

        Args:
            text: What to say.
            input: A text file to say when `text` is empty. A relative path is
                relative to this conversation's work directory.
            output: A file path for the audio. A relative path is relative to
                this conversation's work directory. Empty writes a generated name into your
                media directory.
            model: `provider/model`, or a bare name. Empty uses the configured
                default for speech.
            voice: Which voice, by the provider's own name. Empty uses the
                model's default.

        Returns:
            The file's path, as text.
        """
        if not text.strip():
            if not input.strip():
                raise ToolError(
                    "nothing to say — pass `text`, or a text file in `input`."
                )
            text = await _read_text(ctx, input)
        provider, entry = media.resolve("tts", model)
        target = _output_path(ctx, output)
        if target is None:
            outputs_dir = media.output(ctx)
        else:
            await _make_parent(target)
            outputs_dir = target.parent
        written = await _run(
            "speech",
            lambda: media.adapter(provider).text_to_speech(
                model=entry.model,
                text=text,
                voice=voice or entry.voice,
                outputs_dir=outputs_dir,
                extra_params=dict(entry.params),
            ),
        )
        if target is None:
            return written
        await _place(written, target)
        return str(target)

    @mcp.tool(name="transcribe_audio", meta=FOR_THE_MODEL)
    async def transcribe_audio(
        ctx: Context, input: str, model: str = "", output: str = ""
    ) -> str:
        """Write down what an audio file says: text, or a transcript file.

        **The file-to-file case.**  `input` is the audio file; `output` is
        where the transcript is written.  With `output` the answer is that
        path and the text does not enter the conversation; without it the
        transcript is the answer, and a long one is kept by the harness as a
        dump.  Read a dump with `dump_read`, or find text in it with
        `dump_grep`.

        Args:
            input: The audio file, as a local path. A relative path is relative
                to this conversation's work directory.
            model: `provider/model`, or a bare name. Empty uses the configured
                default for transcription.
            output: A file path to write the transcript to instead of answering
                it. A relative path is relative to this conversation's work directory. The
                answer is the file's path. Empty answers the text itself. A
                file already there is replaced.
        """
        if not input.strip():
            raise ToolError("no audio input was named — pass the recording's path.")
        provider, entry = media.resolve("asr", model)
        text = await _run(
            "transcript",
            lambda: media.adapter(provider).transcribe_audio(
                model=entry.model,
                # Resolved here rather than in the adapter: the caller's
                # working directory is this process's caller's fact, and the
                # adapter has no conversation to ask.
                audio_path=_input_path(ctx, input),
                extra_params=dict(entry.params),
            ),
        )
        if output.strip():
            return await _write_transcript(ctx, output, text)
        return text

    return mcp


async def _run(noun: str, call: Callable[[], Awaitable[str]]) -> str:
    """One adapter call, with a provider's refusal turned into a sentence.

    **`call` is a factory, not the coroutine it produces.**  `media.adapter` is
    where `create_adapter`'s `MediaAdapterError` for an unknown `api:` is raised,
    and evaluating `media.adapter(provider).generate_image(…)` as an argument to
    this function ran the resolution *outside* the guard below.  A config with
    `api: typo` loads cleanly — the loader only requires the key to be present —
    and then failed at the first call as a raw exception instead of the
    `[failed] …` sentence SDD §12.2 promises.  A zero-argument factory is what moves
    the resolution inside the `try`.

    **The three failures are told apart**, because a person does three different
    things about them: an adapter that cannot do this at all is a config choice
    to revisit, a provider that answered badly is worth retrying, and a missing
    file is the caller's own typo.  All three reach the model as a `ToolError`,
    which is this system's word for a tool that failed: a refusal the transcript
    reads as a success is the failure mode that convention exists to avoid.
    """
    try:
        return await call()
    except NotImplementedError as exc:
        raise ToolError(
            f"this provider cannot make a {noun}: {exc}. Another "
            f"`api:` (or another model of the right kind) would."
        ) from exc
    except MediaAdapterError as exc:
        raise ToolError(f"the {noun} call failed: {exc}") from exc
    except FileNotFoundError as exc:
        raise ToolError(str(exc)) from exc


async def _write_transcript(ctx: Context, output: str, text: str) -> str:
    """Write a transcript where the caller named, and answer that path.

    **A file already there is replaced whole or left as it was.**  The write
    goes to a temporary file beside the target and is renamed over it, so a
    full disk or a refusal mid-write cannot truncate the transcript the caller
    had; a failed write leaves the old file standing and says why.
    """
    target = _output_path(ctx, output)
    if target is None:
        return text
    await _make_parent(target)

    def write() -> None:
        _replace_text(target, text)

    try:
        await asyncio.to_thread(write)
    except (OSError, UnicodeError) as exc:
        raise ToolError(f"could not write {output!r}: {exc}") from exc
    return str(target)


def _replace_text(target: Path, text: str) -> None:
    """Put *text* at *target* by rename, keeping the old file until it lands."""
    handle, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as opened:
            opened.write(text)
            opened.flush()
            os.fsync(opened.fileno())
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def main(argv: list[str] | None = None) -> int:
    return serve_plugin(
        argv,
        server_name=SERVER_NAME,
        config_key=CONFIG_KEY,
        build=lambda config: build_server(config, source=load_cached),
        logger=logger,
        note=lambda config: (
            f"{len(config.media.providers)} media provider(s)"
            if config.media.providers
            else "no `media:` section — the tools will refuse"
        ),
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
