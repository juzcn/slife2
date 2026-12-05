"""A2A file parts: the wire shape, the disk, and the delivered block."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from slife2.plugins.a2a import parts as wire
from slife2.plugins.a2a.parts import (
    FileError,
    ReceivedFile,
    argument_files,
    message_content,
    outgoing_files,
    receive_files,
    reply_files,
    reply_text,
    safe_name,
    with_files,
)

pytestmark = pytest.mark.unit


def raw(data: bytes, name: str = "note.txt") -> dict:
    return {
        "raw": base64.b64encode(data).decode("ascii"),
        "filename": name,
        "mediaType": "text/plain",
    }


def test_a_local_file_becomes_one_raw_part(tmp_path: Path) -> None:
    source = tmp_path / "report.txt"
    source.write_bytes(b"hello")

    found = outgoing_files(["report.txt"], tmp_path)

    assert len(found) == 1
    part = found[0]
    assert part["filename"] == "report.txt"
    assert part["mediaType"] == "text/plain"
    assert base64.b64decode(part["raw"]) == b"hello"


def test_an_http_source_is_a_reference_and_is_not_fetched(tmp_path: Path) -> None:
    found = outgoing_files(["https://example.invalid/a/b/data.csv"], tmp_path)

    assert found == [
        {
            "url": "https://example.invalid/a/b/data.csv",
            "filename": "data.csv",
            "mediaType": "text/csv",
        }
    ]


def test_a_missing_file_is_refused_by_name(tmp_path: Path) -> None:
    with pytest.raises(FileError, match="no such file"):
        outgoing_files(["not-there.txt"], tmp_path)


def test_an_oversized_file_is_refused_without_being_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "big.bin"
    source.write_bytes(b"x" * 16)
    monkeypatch.setattr(wire, "MAX_FILE_BYTES", 8)

    with pytest.raises(FileError, match="over the 8 B"):
        outgoing_files(["big.bin"], tmp_path)


def test_the_batch_has_a_file_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for index in range(3):
        (tmp_path / f"{index}.txt").write_text("x")
    monkeypatch.setattr(wire, "MAX_FILES", 2)

    with pytest.raises(FileError, match="at most 2 files"):
        outgoing_files(["0.txt", "1.txt", "2.txt"], tmp_path)


def test_a_safe_name_never_climbs_out_of_its_directory() -> None:
    assert safe_name("../../etc/passwd") == "passwd"
    assert safe_name(r"..\..\windows\system32\evil.dll") == "evil.dll"
    assert safe_name("") == "file"
    assert safe_name("..") == "file"
    assert safe_name("a:b?c.txt") == "abc.txt"
    assert safe_name("CON.txt") == "_CON.txt"
    assert safe_name("nul") == "_nul"
    assert len(safe_name("x" * 400 + ".txt")) <= wire.MAX_NAME


def test_argument_files_finds_the_paths_and_skips_the_prose(tmp_path: Path) -> None:
    target = tmp_path / "draft.md"
    target.write_text("# draft")
    (tmp_path / "folder").mkdir()

    found = argument_files(
        {
            "path": "draft.md",
            "note": "please review this",
            "missing": "gone.md",
            "dir": "folder",
            "nested": [{"also": "https://example.invalid/x.pdf"}],
        },
        tmp_path,
    )

    assert found == ["draft.md", "https://example.invalid/x.pdf"]


def test_message_content_joins_text_and_keeps_files_in_order() -> None:
    message = {
        "parts": [
            raw(b"one", "one.txt"),
            {"text": "look "},
            {"data": {"k": 1}},
            {"text": "here"},
            raw(b"two", "two.txt"),
        ]
    }

    text, files = message_content(message)

    assert text == 'look {"k": 1}here'
    assert [part["filename"] for part in files] == ["one.txt", "two.txt"]


def test_receive_files_writes_under_the_members_own_directory(tmp_path: Path) -> None:
    received = receive_files(
        tmp_path,
        "jack",
        "",
        "task-1",
        [raw(b"hello", "../../evil.txt")],
    )

    assert len(received) == 1
    one = received[0]
    assert one.error == ""
    assert one.name == "evil.txt"
    assert one.path.startswith("agents/jack/a2a-files/")
    assert (tmp_path / one.path).read_bytes() == b"hello"


def test_an_empty_file_is_an_empty_file_not_a_malformed_part(
    tmp_path: Path,
) -> None:
    received = receive_files(tmp_path, "jack", "", "task-1", [raw(b"")])

    assert received[0].error == ""
    assert received[0].size == 0
    assert (tmp_path / received[0].path).read_bytes() == b""


def test_a_second_file_of_the_same_name_is_stored_beside_the_first(
    tmp_path: Path,
) -> None:
    received = receive_files(
        tmp_path,
        "jack",
        "researcher",
        "task-1",
        [raw(b"one", "same.txt"), raw(b"two", "same.txt")],
    )

    assert [one.name for one in received] == ["same.txt", "same.txt"]
    assert received[0].path != received[1].path
    assert (tmp_path / received[1].path).read_bytes() == b"two"


def test_a_url_part_is_a_reference_not_a_download(tmp_path: Path) -> None:
    received = receive_files(
        tmp_path,
        "jack",
        "",
        "task-1",
        [{"url": "https://example.invalid/x.pdf", "filename": "x.pdf"}],
    )

    assert received[0].url == "https://example.invalid/x.pdf"
    assert received[0].path == ""


def test_a_url_that_breaks_a_line_is_refused(tmp_path: Path) -> None:
    """A URL reaches the delivered block, so a newline in one is a forged line."""
    with pytest.raises(FileError, match="not a usable"):
        outgoing_files(["https://example.invalid/a\nb"], tmp_path)

    received = receive_files(
        tmp_path,
        "jack",
        "",
        "task-1",
        [{"url": "https://example.invalid/a\nb", "filename": "x"}],
    )
    assert received[0].error == "not a usable URL"


def test_a_bad_base64_part_is_named_and_the_others_are_stored(
    tmp_path: Path,
) -> None:
    received = receive_files(
        tmp_path,
        "jack",
        "",
        "task-1",
        [{"raw": "not base64!", "filename": "bad.bin"}, raw(b"good")],
    )

    assert received[0].error == "not valid base64"
    assert received[1].error == ""


def test_an_oversized_part_is_refused_without_decoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(wire, "MAX_FILE_BYTES", 4)

    received = receive_files(tmp_path, "jack", "", "task-1", [raw(b"12345")])

    assert "over the 4 B" in received[0].error
    assert received[0].path == ""


def test_the_delivered_block_names_the_path_and_the_missing_file(
    tmp_path: Path,
) -> None:
    stored = receive_files(tmp_path, "jack", "", "task-1", [raw(b"hello")])
    stored.append(ReceivedFile("big.bin", error="over the 8 MB limit"))

    text = with_files("here it is", stored)

    assert text.startswith("here it is")
    assert "Files received" in text
    assert "note.txt (text/plain, 5 B) — agents/jack/a2a-files/" in text
    assert "big.bin: not saved (over the 8 MB limit)" in text


def test_reply_text_skips_file_parts_and_prefers_artifacts() -> None:
    artifact = {
        "result": {
            "artifactUpdate": {
                "artifact": {"parts": [{"text": "result"}, raw(b"payload", "x.txt")]}
            }
        }
    }
    assert reply_text(artifact) == "result"
    assert [one["filename"] for one in reply_files(artifact)] == ["x.txt"]

    task = {
        "result": {
            "task": {
                "status": {"state": "TASK_STATE_COMPLETED"},
                "artifacts": [{"parts": [{"text": "done"}, raw(b"x")]}],
            }
        }
    }
    assert reply_text(task) == "done"
    assert len(reply_files(task)) == 1


def test_a_file_only_artifact_has_empty_text_and_the_file() -> None:
    data = {
        "result": {
            "artifactUpdate": {"artifact": {"parts": [raw(b"payload", "x.txt")]}}
        }
    }

    assert reply_text(data) == ""
    assert reply_files(data)[0]["filename"] == "x.txt"


def test_the_wire_part_keeps_the_media_type_spelling_the_profile_uses() -> None:
    """`media_type` is the proto field; JSON spells it `mediaType`."""
    part = outgoing_files([__file__], Path(__file__).parent)[0]
    assert json.dumps(part).count("mediaType") == 1
    assert "media_type" not in part
