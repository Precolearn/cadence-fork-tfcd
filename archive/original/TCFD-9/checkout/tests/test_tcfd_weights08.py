"""Data-only GGUF installation from miniature, network-free archive fixtures."""

import base64
import hashlib
import io
import json
import tarfile
from pathlib import Path
from unittest.mock import Mock

import pytest


def _archive(**files):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as package:
        for name, data in files.items():
            member = tarfile.TarInfo("package/" + name)
            member.size = len(data)
            package.addfile(member, io.BytesIO(data))
    return raw.getvalue()


@pytest.fixture
def installer(monkeypatch, request):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import weights08 as w

    failure = getattr(request, "param", "")
    parts = (b"GGUF", b"-mock")
    expected = hashlib.sha256(b"".join(parts)).hexdigest() if failure != "model" else "bad"
    manifest = dict(
        bytes=9,
        sha256=expected,
        parts=[dict(bytes=len(p), sha256=hashlib.sha256(p).hexdigest()) for p in parts],
    )
    if failure == "part":
        manifest["parts"][0]["sha256"] = "bad"
    payloads = [
        _archive(
            **{
                "LICENSE": b"test",
                "NOTICE": b"credit",
                "provenance.json": json.dumps({"model": manifest}).encode(),
            }
        ),
        *(_archive(**{"artifacts/weights.part": p, "../../extra": b"unused"}) for p in parts),
    ]
    pins = [base64.b64encode(hashlib.sha512(data).digest()) for data in payloads]
    if failure == "archive":
        payloads[-1] = b"corrupt"
    stream = Mock(side_effect=[io.BytesIO(data) for data in payloads])
    monkeypatch.setattr(w.urllib.request.OpenerDirector, "open", stream)
    monkeypatch.setattr(w, "PINS", pins)
    monkeypatch.setattr(w, "SHA256", expected)
    monkeypatch.setattr(w, "SIZE", 9)
    return w, stream


def test_verified_install_preserves_existing_license_and_refuses_replacement(installer, tmp_path):
    w, stream = installer
    (tmp_path / "LICENSE").write_text("original")
    assert w.download(tmp_path).read_bytes() == b"GGUF-mock"
    assert (tmp_path / "LICENSE").read_text() == "original"
    assert (tmp_path / f"{w.STEM}.NOTICE").read_bytes() == b"credit"
    assert len(list(tmp_path.iterdir())) == 5
    with pytest.raises(FileExistsError):
        w.download(tmp_path)
    assert stream.call_count == 3


@pytest.mark.parametrize("installer", ["archive", "part", "model"], indirect=True)
def test_invalid_download_publishes_nothing(installer, tmp_path):
    w, _ = installer
    with pytest.raises(ValueError, match="SHA-512|fragment|SHA-256"):
        w.download(tmp_path)
    assert not list(tmp_path.iterdir())
