"""Integrity tests against accounting mistakes, independent of the outer checksum index."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def receipt(key):
    return json.loads((ROOT / f"research/evidence/{key}.json").read_bytes())


def test_heldout_sounds_cannot_be_claimed_as_practice(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import acoustic_eval

    d = receipt("acoustic")
    d["rows"][2]["updates"]["active"]["indices"][0] = [3, 4]
    with pytest.raises(ValueError, match="invalid labels"):
        acoustic_eval.audit(d)


def test_audible_impostor_injection_and_edited_transcript(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import listen_eval
    import spoken_eval

    source, old = receipt("acoustic"), receipt("interview")
    d = receipt("spoken")
    d["rows"][0]["heard"] = "x" * 50
    with pytest.raises(ValueError, match="inconsistent sound"):
        spoken_eval.audit(d, source, old)
    q = receipt("listen")
    row = q["rows"][0]["active"]
    code = next(k for k in row["paths"] if "." in k)
    row["paths"][code] = "02"
    with pytest.raises(ValueError, match="incomplete speech"):
        listen_eval.audit(q, source, old)


def test_protected_cannot_bypass_rejection_or_remove_a_fault(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import protected_eval

    doc = receipt("protected")
    runs = doc["profiles"]["pocket"]["rows"][1]["cases"]
    natural = runs["natural"]["decision"]
    assert not natural["accepted"]
    natural["accepted"] = True
    with pytest.raises(ValueError, match="wrong selection"):
        protected_eval.recheck_decision(natural, 6)
    natural["accepted"] = False
    del runs["0-1"]
    with pytest.raises(ValueError, match="incomplete faults"):
        protected_eval.audit(doc, receipt("lineage"), receipt("wrist-clock"))


def test_removed_watch_subject_and_changed_recall_accounting(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools"))
    import inquiry_eval
    import wrist_quality

    w = receipt("wrist-quality")
    w["test"] = "AAAA" + w["test"][4:]
    with pytest.raises(ValueError, match="removed people"):
        wrist_quality.audit(w, receipt("dormant"))
    q = receipt("inquiry")
    q["totals"] = {}
    with pytest.raises(ValueError, match="changed active recall"):
        inquiry_eval.audit(q, receipt("second-look"))
