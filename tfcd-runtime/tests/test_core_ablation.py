"""Controls on synthetic actions. No data selection or new research configurations."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import core_ablation_eval as acquire
import core_ablation_scores as analyze
from core_ablation_build import ARMS, compile_lab, load_engine, play
from core_ablation_ceiling import founders, labels_for_all_actions, mandatory, request, visibility
from core_ablation_plan import choose, previous

from tfcd.artifacts import fixture


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    import shutil

    if not shutil.which("rustc") or not sys.platform.startswith("linux"):
        pytest.skip("the study ABI requires Linux rustc")
    path, source = compile_lab(tmp_path_factory.mktemp("ca") / "lab")
    assert "study.rs" in source
    return load_engine(path)


def constant(delay):
    models, _, _ = fixture()
    x = np.tile(np.array([1.0, 0.2, 0.3, -0.4]), (728, 1))
    y = np.zeros(680, dtype=np.uint8)
    requested = np.arange(680) < 680 - delay
    return models[0], x, y, requested


def test_only_verified_raw_coverage():
    contract = previous()
    assert contract["ceilings"]["both"] == 3205440
    assert contract["one_choice"]["new2"] == [10511, 10529]
    assert set(contract["seen"][0]).isdisjoint(contract["seen"][1])


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("delay", [0, 4])
def test_no_unearned_future_answer(engine, arm, delay):
    model, x, y, ask = constant(delay)
    ask[160:170] = False
    logged = play(engine, arm, model, x, y, ask, delay)[0]
    altered = y.copy()
    altered[160:170] = 1
    assert np.array_equal(logged, play(engine, arm, model, x, altered, ask, delay)[0])
    altered[170:] = 1
    opposite = play(engine, arm, model, x, altered, ask, delay)[0]
    assert np.array_equal(logged[: 171 + delay], opposite[: 171 + delay])
    case = SimpleNamespace(delay=delay, requested=ask, y=altered)
    assert analyze.verify_path(case, arm, opposite) == int(ask.sum())
    assert opposite[170 + delay, 6] == 0 and opposite[171 + delay, 6] == 171


@pytest.mark.parametrize("arm", ["C", "R", "V", "G", "P", "N"])
def test_publication_cannot_refresh_its_timestamp(engine, arm):
    model, x, y, ask = constant(4)
    ask[:] = False
    ask[0] = True
    v = play(engine, arm, model, x, y, ask, 4)[0]
    assert v[5, 6] == 1 and v[5, 9] == 0
    assert np.array_equal(np.flatnonzero(v[:680, 3] == 0), [6, 7])
    assert v[8, 9] == 1 and v[8, 3] == 1


def test_generation_mismatch_and_clock_mutation(engine):
    model, x, y, paid = constant(4)
    y[100:] = 1
    v = play(engine, "C", model, x, y, paid, 4)[0]
    case = SimpleNamespace(delay=4, requested=paid, y=y)
    analyze.verify_path(case, "C", v)
    old = np.flatnonzero((v[:681, 6] > 0) & (v[:681, 4] == 0))
    assert len(old) > 0
    clone = v.copy()
    clone[old[0], 4] = 1
    with pytest.raises(RuntimeError, match="ownership"):
        analyze.verify_path(case, "C", clone)
    for tick, col, reason in ((4, 6, "maturity"), (5, 9, "snapshot"), (681, 4, "frozen")):
        clone = v.copy()
        clone[tick, col] = 1
        with pytest.raises(RuntimeError, match=reason):
            analyze.verify_path(case, "C", clone)


@pytest.mark.parametrize("column", [0, 5, 8, 10])
def test_same_state_branch_is_checked(column):
    path = np.zeros((981, 13), dtype="<u2")
    path[320, 2] = 1
    path[320, 7] = 2
    for row in (729, 771, 813):
        path[row : row + 42] = path[320:362]
    case = SimpleNamespace(y=np.zeros(680))
    assert analyze.fork_row(case, [320, 0], path)[0]["correct"] == [42] * 3
    path[730, column] = 1
    with pytest.raises(RuntimeError, match="agreement"):
        analyze.fork_row(case, [320, 0], path)


def test_conditional_effects_are_grouped_by_position():
    hist = [
        [dict(correct=[3, 2, 4]), dict(correct=[4, 3, 5])],
        [None, None],
        [None, dict(correct=[5, 4, 4])],
    ]
    r = analyze.forks(hist)
    assert (r["eligible"], r["returns"]) == (2, 3)
    assert r["clear"]["position"]["total"] == 3
    assert r["invert"]["twice_mean"]["total"] == 0
    assert not analyze.paired([])["clear"] and not analyze.paired([200])["clear"]


def test_first_pass_must_persist():
    hit = np.zeros((1, 680), dtype=bool)
    hit[0, 160:180] = True
    hit[0, 322:362] = True
    hit[0, 444:482] = True
    assert analyze.recovery(hit) == dict(by42=2, maintained=1, times=[[20, 41, 43, 0]])


def test_route_has_a_floor_and_needs_both_clocks():
    d = {(track, delay): [4] * 20 for track in ("fixed", "flip") for delay in (0, 4)}
    assert choose(d)
    for bad in ([3] * 20, [0] * 19 + [100]):
        assert not choose({**d, ("flip", 4): bad})
    assert not choose({**d, ("fixed", 0): [-4] * 20})
    with pytest.raises(RuntimeError):
        choose({**d, ("fixed", 0): [4] * 19 + [True]})


def test_exhaust_all_three_signed_accumulator_assignments():
    from itertools import product

    for labels in product((0, 1), repeat=3):
        prediction = labels_for_all_actions(
            np.array(labels), np.array([[0, 1, 2]]), np.array([[1.0, 0.5, 0.5]])
        )
        assert prediction.shape == (1, 8)
        assert np.all(prediction == (sum(v * w for v, w in zip(labels, (2, 1, 1), strict=True)) > 2))


def test_fixture_ceiling_has_no_tie_exception():
    x = founders()
    assert (x["ambiguous"], x["too_many_errors"], x["mandatory_early"]) == (0, 80, 1451)
    assert x["histogram"][2] == 2
    assert x["at_least_repaired"] == 562
    s = visibility()
    assert s["possible_fast"] == 1052 and s["possible_flush"] == 2
    for i in range(20):
        p = request(i)
        assert p.sum() == 248 and not p[676:].any()
        queried = set(np.flatnonzero(p))
        assert np.array_equal(mandatory(p), [not ({t - 6, t - 7} & queried) for t in range(680)])


def test_slots_are_not_reissued_on_failure(tmp_path):
    root = tmp_path / "owner"
    first, _, _ = acquire.bind(root, {"seal": "a"})
    with pytest.raises(RuntimeError, match="incomplete"):
        acquire.bind(root, {"seal": "a"})
    acquire.put(first / "completed.json", {"cpu_seconds": 5})
    with pytest.raises(RuntimeError, match="contract"):
        acquire.bind(root, {"seal": "b"})
    second, cpu, _ = acquire.bind(root, {"seal": "a"})
    assert second.name == "second" and cpu == 5
    with pytest.raises(RuntimeError, match="exhausted"):
        acquire.bind(root, {"seal": "a"})


def test_expiry_prevents_reopen(tmp_path, monkeypatch):
    monkeypatch.setattr(acquire.time, "time", lambda: 12345.0)
    acquire.bind(tmp_path, {})
    monkeypatch.setattr(acquire.time, "time", lambda: 12345.0 + 86400)
    with pytest.raises(RuntimeError, match="expired"):
        acquire.bind(tmp_path, {})


def test_replay_book_cannot_allocate_a_third_copy(tmp_path, monkeypatch):
    import core_ablation_book as book

    calls = []
    monkeypatch.setattr(book.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(book.subprocess, "run", lambda args, **kwargs: calls.append(args))
    folder = book.cache("first-input")
    assert len(calls) == 2
    assert book.cache("renamed-input") == folder and len(calls) == 2
    with pytest.raises(RuntimeError, match="expected two builds"):
        book.account(folder, {})


def test_exact_reconstruction_pair(tmp_path):
    import json
    from hashlib import sha256

    from core_ablation_book import account

    h = sha256(b"fixed").hexdigest()
    counts = {
        "streams": 2160,
        "forks": 113,
        "arms": 12,
        "decisions": 1586718,
        "settle_only": 2160,
        "with_settlement_calls": 1588878,
    }
    manifest = {"counts": counts, "archive": h, "routing": h, "source": {"probe.rs": h}}
    ref = {"contract": "contract", "manifest": manifest}
    acquire.put(tmp_path / "reservation.json", dict(opened=1234, evidence="contract"))
    for n, build in enumerate(["first", "second"]):
        home = tmp_path / build
        (home / "lab").mkdir(parents=True)
        for name in ("lab/probe.rs", "history.gz", "routing.json"):
            (home / name).write_bytes(b"fixed")
        acquire.put(home / "manifest.json", manifest)
        acquire.put(home / "completed.json", dict(cpu_seconds=4.5, previous_cpu=n * 4.5))
    assert account(tmp_path, ref) == (3173436, 9)
    done = tmp_path / "second" / "completed.json"
    first = done.read_bytes()
    done.write_text(json.dumps(dict(cpu_seconds=4.5, previous_cpu=0.0)))
    with pytest.raises(RuntimeError, match="usage"):
        account(tmp_path, ref)
    done.write_bytes(first)
    (tmp_path / "second" / "history.gz").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="unverified"):
        account(tmp_path, ref)
    (tmp_path / "third").mkdir()
    with pytest.raises(RuntimeError, match="two builds"):
        account(tmp_path, ref)
