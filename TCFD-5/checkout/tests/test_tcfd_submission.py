"""External results keep unmeasured, refused, malformed and valid answers distinct."""

import hashlib
import json
from pathlib import Path

import pytest


def test_external_candidate_receipt(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import submission as host

    prompt = b"full"
    probe = dict(task="early", answer="ok", evidence=["d"])
    row = dict(request_tokens=4, sha256=hashlib.sha256(prompt).hexdigest(), probes={"k": probe})
    report = dict(tokenizer="example", rows=[row])
    submission = host.template(report)
    submission.update(model="candidate/revision", max_context_tokens=6, max_new_tokens=2)
    entry = submission["context"]["4"]

    def check():
        return host.evaluate(report, submission, tmp_path)["context"]["4"]

    assert check()["supported"] is None
    entry.update(status="refused")
    assert check()["status"] == "refused"
    path = tmp_path / "4.prompt.txt"
    path.write_bytes(prompt)
    entry.update(status="answered", input_tokens=4, raw_response="not JSON")
    assert check()["supported"] == 0 and not check()["valid_json_object"]
    entry["raw_response"] = '{"k":{},"k":{}}'
    assert not check()["valid_json_object"]
    entry["raw_response"] = json.dumps({"k": probe})
    assert check()["supported"] == 1
    for n in (3, 5, True, None):
        entry["input_tokens"] = n
        with pytest.raises(ValueError):
            check()
    entry["input_tokens"] = 4
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="mismatch"):
        check()


def test_external_claim_and_mission_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import submission as host

    report = dict(tokenizer="example", rows=[])
    submission = host.template(report)
    submission.update(
        model="candidate/revision",
        claims=dict.fromkeys(host.grounding.prompts(), "資料不足"),
        missions={k: [] for k in host.missions.questions()},
    )
    scores = host.evaluate(report, submission)
    assert scores["claims"]["unsupported_claim_rate"] is None
    assert all(not m["success"] for m in scores["missions"].values())
