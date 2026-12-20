"""Local host boundary tests. No test calls an external service."""

import io
import json
import os
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from benchmarks.tcfd import tools09


def test_lookup(tmp_path: Path) -> None:
    t = tools09.Tools(tmp_path)
    doc = tmp_path / "docs" / "訂購.md"
    doc.write_text("標題\n蜂蜜 5 元\n青梅餅 每盒 17 元\n蜂蜜餅 每盒 19 元\n")
    (tmp_path / "docs" / "notes.txt").write_text("ITEM-7 = 82")
    assert t.lookup("蜂蜜餅") == [
        {"source": "docs/訂購.md", "text": "蜂蜜餅 每盒 19 元", "line": 4}
    ]
    assert not t.lookup("蜂蜜餅 每盒多少")
    assert [row["line"] for row in t.lookup("蜂蜜餅 每盒多少", broad=True)] == [4, 2, 3]
    assert t.lookup("ｉｔｅｍ-7")[0]["text"] == "ITEM-7 = 82"
    doc.write_text("蜂蜜餅 每盒 22 元")
    assert t.lookup("蜂蜜餅")[0]["text"] == "蜂蜜餅 每盒 22 元"


def test_files_private_and_distinct(tmp_path: Path) -> None:
    t = tools09.Tools(tmp_path / "work")
    t.write("筆記-2.md", "abc\r\n測試")
    assert t.read("筆記-2.md") == "abc\r\n測試"
    with pytest.raises(FileExistsError):
        t.write("筆記-2.md", "tampered")
    assert t.read("筆記-2.md") == "abc\r\n測試"
    t.write("new note.txt", "b")
    assert t.listing() == ["new note.txt", "筆記-2.md"]
    assert not t.lookup("abc")
    assert not (tmp_path / "work" / "files" / "筆記-2.md").stat().st_mode & 0o077
    with pytest.raises(FileNotFoundError):
        t.read("old.txt")


@pytest.mark.parametrize(
    "name",
    [
        "../draft.md",
        "/tmp/draft.md",
        "a/../b.txt",
        "a\\b.txt",
        ".hidden.md",
        "a.md\0.txt",
        "document.pdf",
        "a..b.txt",
        "x.md\n",
        "字" * 80 + ".txt",
    ],
)
def test_reject_names(tmp_path: Path, name: str) -> None:
    t = tools09.Tools(tmp_path)
    with pytest.raises(ValueError):
        t.write(name, "no")
    with pytest.raises(ValueError):
        t.read(name)


def test_reject_links_and_fifos(tmp_path: Path) -> None:
    root = tmp_path / "work"
    t = tools09.Tools(root)
    outside = tmp_path / "outside.txt"
    outside.write_text("private")
    for area in ("docs", "files"):
        (root / area / "sym.md").symlink_to(outside)
        (root / area / "hard.md").hardlink_to(outside)
        os.mkfifo(root / area / "fifo.txt")
    assert not t.listing()
    assert not t.lookup("private")
    for name in ("sym.md", "hard.md", "fifo.txt"):
        with pytest.raises((ValueError, OSError)):
            t.read(name)
        with pytest.raises(FileExistsError):
            t.write(name, "bad")
    assert outside.read_text() == "private"


def test_directory_swap(tmp_path: Path) -> None:
    root = tmp_path / "sandbox"
    t = tools09.Tools(root)
    (root / "files").rename(root / "previous")
    (root / "files").symlink_to(tmp_path)
    with pytest.raises(OSError):
        t.write("leak.txt", "bad")
    assert not (tmp_path / "leak.txt").exists()
    with pytest.raises(OSError):
        tools09.Tools(root / "files" / "new")
    assert not (tmp_path / "new").exists()


def test_bounded_utf8(tmp_path: Path) -> None:
    t = tools09.Tools(tmp_path)
    for text in ("\0", "\x1b[32m", "中" * 50_000):
        with pytest.raises(ValueError):
            t.write("test.txt", text)
    assert not t.listing()
    for data in (b"\0", b"\x1b[2J", b"\xff", b"x" * (tools09.LIMIT + 1)):
        (tmp_path / "files" / "test.txt").write_bytes(data)
        with pytest.raises(ValueError):
            t.read("test.txt")


def test_network_opt_in_and_replay(tmp_path: Path) -> None:
    with patch.object(tools09, "github_search", side_effect=AssertionError("network used")):
        with pytest.raises(PermissionError):
            tools09.Tools(tmp_path).web("cadence")
        hit = {"source": "https://github.com/org/example", "text": "org/example", "line": 1}
        replay = tools09.replay({"example": [hit], "empty": []})
        for online in (True, False):
            t = tools09.Tools(tmp_path, online=online, search=replay)
            assert t.web("example") == [hit]
            t.web("example")[0]["text"] = "changed"
            assert t.web("example")[0]["text"] == "org/example"
            assert t.web("empty") == []
            with pytest.raises(LookupError):
                t.web("unrecorded")


def test_query_encoding_and_source(tmp_path: Path) -> None:
    response = {
        "items": [
            {
                "private": False,
                "full_name": "org/test",
                "html_url": "https://other.example",
                "description": "Test\nrepo",
            },
            {"private": True, "full_name": "org/hidden"},
        ]
    }
    opener = MagicMock()
    opener.open.return_value = io.BytesIO(json.dumps(response).encode())
    search = "xyz &per_page=99"
    with patch.object(urllib.request, "build_opener", return_value=opener) as build:
        assert tools09.Tools(tmp_path, online=True).web(search) == [
            {"source": "https://github.com/org/test", "text": "org/test — Test repo", "line": 1}
        ]
        assert build.call_args.args[0]().redirect_request() is None
    url = urlsplit(opener.open.call_args.args[0].full_url)
    assert (url.scheme, url.netloc, url.path) == ("https", "api.github.com", "/search/repositories")
    assert parse_qs(url.query) == {"q": [search], "per_page": ["3"]}


@pytest.mark.parametrize(
    "payload",
    [
        b"{}",
        b"{",
        b" " * 550_000,
        b'{"items":[{"private":false,"full_name":"../escape"}]}',
        b'{"items":[{"private":false,"full_name":"org/repo?redirect"}]}',
    ],
)
def test_bad_remote_reply(payload: bytes) -> None:
    opener = MagicMock()
    opener.open.return_value = io.BytesIO(payload)
    with (
        patch.object(urllib.request, "build_opener", return_value=opener),
        pytest.raises(ValueError),
    ):
        tools09.github_search("safe")


def test_broad_matches_must_include_late_conflicts(tmp_path: Path) -> None:
    t = tools09.Tools(tmp_path)
    doc = tmp_path / "docs" / "manual.txt"
    doc.write_text("甲方 10 天\n" * 12 + "甲方 20 天")
    assert t.lookup("甲方")[-1]["text"] == "甲方 20 天"
    doc.write_text("甲方 10 天\n" * 128 + "甲方 20 天")
    with pytest.raises(ValueError):
        t.lookup("甲方")
