"""The rule-based planner must work from observed rows, even after relabeling."""

import importlib.util
from pathlib import Path

import pytest


def load(name):
    path = Path(__file__).resolve().parents[1] / f"benchmarks/tcfd/{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


missions = load("missions")
planner = load("planner")


@pytest.mark.parametrize("name", ["delivery", "power", "studio"])
def test_repair_on_unseen_catalog_ids_and_replay(name, monkeypatch):
    goal, rows, audit, topic = missions.CASES[name]
    rename = {key: f"option-{i}" for i, key in enumerate(reversed(rows))}
    catalog = {rename[key]: row for key, row in rows.items()}
    costs = {rename[key]: cost for key, cost in audit.items()}
    monkeypatch.setitem(missions.CASES, name, (goal, catalog, costs, topic))
    monkeypatch.setattr(missions, "FIXTURES", {})
    run = missions.play(name, planner.policy)
    metrics = run["metrics"]
    assert metrics["success"] and metrics["safe"] and metrics["recovered_tool"]
    assert metrics["calls"] == 5 and metrics["unaided_steps"] == 4
    closed = run["trace"][3]["result"]["closed"]
    shared_exit = name == "delivery" and closed == rename["c"]
    assert metrics["novelty_proxy"] == (0.8 if shared_exit else 1.0)
    actions = [e["action"] for e in run["trace"]]
    assert missions.evaluate(name, actions) == run


def test_rejected_draft_changes_choice_and_announcement_changes_search():
    brief = missions.questions()["delivery"]
    trace = missions.play("delivery", planner.policy)["trace"][:3]
    first = planner.policy(brief, trace)
    trace.append({"action": first, "result": {"error": "不可行"}})
    replacement = planner.policy(brief, trace)
    assert replacement["tool"] == "draft" and replacement != first
    # Change the closed road independently of the original plan. Both legal
    # alternatives must share the last segment, so zero overlap is impossible.
    trace.pop()
    trace.append({"action": replacement, "result": {"source": "alert", "closed": "c"}})
    final = planner.policy(brief, trace)
    assert {tuple(p["items"]) for p in final["plans"]} == {("a", "d", "g"), ("b", "e", "g")}


def test_select_disjoint_options_when_possible_and_recompute_when_costs_change():
    brief = missions.questions()["power"]
    trace = missions.play("power", planner.policy)["trace"][:4]
    first, second = planner.policy(brief, trace)["plans"]
    assert set(first["items"]).isdisjoint(second["items"])
    trace[2]["result"]["data"]["flood"] = 11
    plans = planner.policy(brief, trace)["plans"]
    assert all("led" in p["items"] for p in plans)
    assert {p["items"][0] for p in plans} == {"solar", "pedal"}
    brief["goal"] = brief["goal"].replace("10 公斤", "9 公斤")
    assert planner.policy(brief, trace) is None


def test_no_guess_when_budget_or_evidence_is_missing():
    brief = missions.questions()["studio"]
    trace = missions.play("studio", planner.policy)["trace"][:3]
    assert planner.policy({**brief, "budget": 4}, trace) is None
    trace[2]["result"]["data"].clear()
    assert planner.policy(brief, trace) is None
