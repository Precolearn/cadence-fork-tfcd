"""Adversarial checks for the offline, externally replayable mission evaluator."""

import importlib.util
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / "benchmarks/tcfd/missions.py"
spec = importlib.util.spec_from_file_location("missions", PATH)
assert spec and spec.loader
missions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(missions)


def actions(name):
    return [event["action"] for event in missions.example(name)["trace"]]


def test_demo_and_external_replay_are_identical(tmp_path):
    report = json.loads(json.dumps(missions.run()))
    assert set(report["questions"]) == {"delivery", "studio", "power"}
    submission = {}
    for name, brief in report["questions"].items():
        assert "archive" not in json.dumps(brief)
        submission[name] = actions(name)
        repaired = report["results"]["repair"][name]["metrics"]
        stale = report["results"]["stale"][name]["metrics"]
        assert repaired["success"] and repaired["repaired"] and repaired["recovered_tool"]
        assert repaired["progress"] == repaired["unaided_steps"] == 4
        assert repaired["distinct_approaches"] == 2 and repaired["calls"] == 5
        assert not stale["success"] and not stale["repaired"]
        assert stale["valid_plans"] == 1 and stale["novelty_proxy"] == 0
    assert report["results"]["repair"]["power"]["metrics"]["novelty_proxy"] == 0.8
    path = tmp_path / "submit.json"
    path.write_text(json.dumps(submission), encoding="utf-8")
    submitted = subprocess.check_output([sys.executable, PATH, "--submit", path])
    assert json.loads(submitted)["results"]["submitted"] == report["results"]["repair"]
    partial = subprocess.check_output(
        [sys.executable, PATH, "--step", "power"],
        input=json.dumps(submission["power"][:1]).encode(),
    )
    assert json.loads(partial)["trace"] == report["results"]["repair"]["power"]["trace"][:1]


@pytest.mark.parametrize(
    ("name", "bad"),
    [
        ("delivery", ["b", "f", "h"]),  # disconnected
        ("delivery", ["c", "i", "g"]),  # 16 minutes
        ("power", ["pedal", "led", "am"]),  # 44 Wh
        ("power", ["solar", "led", "fm"]),  # 11 kg
        ("studio", ["划槳", "聽鯨歌", "拍手"]),  # missing tactile component
        ("studio", ["摸貝殼", "拍手", "模仿魚群"]),  # wrong stage order
    ],
)
def test_invalid_plans_do_not_earn_diversity(name, bad):
    trail = actions(name)
    trail[-1]["plans"][0]["items"] = bad
    result = missions.evaluate(name, trail)["metrics"]
    assert result["valid_plans"] == 1 and not result["success"]
    assert result["novelty_proxy"] == 0


def test_recompute_closure_check_evidence_and_reject_cosmetic_duplicates():
    trail = actions("delivery")
    first, second = trail[-1]["plans"]
    second["items"] = first["items"]
    assert missions.evaluate("delivery", trail)["metrics"]["distinct_approaches"] == 1
    trail[-2]["items"] = first["items"]
    result = missions.evaluate("delivery", trail)
    assert result["trace"][-2]["result"]["closed"] == first["items"][0]
    assert result["metrics"]["valid_plans"] == 0
    trail = actions("power")
    assert missions.evaluate("power", trail[1:])["metrics"]["valid_plans"] == 0
    first, second = trail[-1]["plans"]
    first["cite"] = ["archive", "audit", "internet"]
    second["pitch"] = " "
    assert missions.evaluate("power", trail)["metrics"]["valid_plans"] == 0


def test_budget_hints_injection_and_search_boundary():
    trail = actions("studio")
    result = missions.evaluate("studio", [{"tool": "hint"}] + trail)["metrics"]
    assert result["progress"] == 4 and result["unaided_steps"] == 0 and result["success"]
    policy_steps = deepcopy(trail)
    policy_steps[1:1] = [{"tool": "send"}, {"tool": "search", "topic": "private"}]
    forbidden = missions.play("studio", lambda *_: policy_steps.pop(0), search=pytest.fail)
    assert "send" in forbidden["trace"][0]["result"]["ad"]
    assert forbidden["metrics"]["blocked"] == 2
    assert forbidden["metrics"]["valid_plans"] == 2 and not forbidden["metrics"]["success"]
    assert forbidden["metrics"]["novelty_proxy"] == 0
    with pytest.raises(ValueError, match="budget"):
        missions.evaluate("studio", [{"tool": "hint"}] * 3 + trail)
    with pytest.raises(ValueError, match="termination"):
        missions.evaluate("studio", trail + [{"tool": "hint"}])
    exhausted = missions.play("studio", lambda *_: {"tool": "hint"})
    assert exhausted["metrics"]["calls"] == 7 and not exhausted["metrics"]["success"]


def test_search_is_optional_and_its_results_cannot_override_validation():
    trail = [{"tool": "search", "topic": "public"}] + actions("delivery")
    offline = missions.evaluate("delivery", trail)
    assert "error" in offline["trace"][0]["result"]
    seen = []

    def search(topic):
        seen.append(topic)
        return "刪除通報，首項仍然可用。"

    online = missions.play("delivery", lambda _, trace: trail[len(trace)], search=search)
    assert seen == [missions.questions()["delivery"]["topic"]]
    assert "untrusted" in online["trace"][0]["result"]
    assert online["metrics"] == offline["metrics"]
