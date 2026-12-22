from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def experiment(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import natural_eval

    return natural_eval


def data(n=11213):
    clock = (np.arange(n) + 738) / 100
    k = np.repeat([1, 0, 2, 3, 1, 3, 0, 2], (n + 7) // 8)[:n]
    signals = np.zeros((n, 9))
    signals[:, [0, 4, 8]] = np.choose(k, [0.2, 1.0, 6.0, 10.0])[:, None]
    return np.column_stack((clock, k, signals))


def test_provenance_missing_sites_gaps_and_short_unlabelled_intervals(experiment):
    ns = experiment.ns
    x = data()
    x[8, 4] = np.nan
    x[15, 8] = 170.0
    x = x[np.arange(len(x)) != 36]
    r = ns.recording(1, x)
    info = r.info
    assert info["first"] == 738 and info["ticks"] == 11213 and info["rows"] == 11212
    assert info["missing"] == [1, 0, 0] and info["beyond"] == [0, 0, 1]
    assert r.mask[2] == 6 and r.mask[3] == 3 and r.mask[9] == 0
    assert r.y[36] == -1 and np.array_equal(r.x[1], x[4:8, 2:].mean(0).reshape(3, 3))
    assert ns.valid_seconds(r.mask)[0][0] == 34
    assert ns.valid_seconds(r.mask)[0][-1] == 2784
    with pytest.raises(ValueError):
        ns.recover(dict(info, seconds=11))
    with pytest.raises(ValueError):
        ns.recover(dict(info, masks=ns.pack(np.full(len(r.mask), 7, dtype=np.uint8).tobytes())))
    with pytest.raises(ValueError):
        ns.recording(1, x[::-1])
    for output in (b"abc", b"abc1234"):
        with pytest.raises(ValueError):
            ns.unpack(ns.pack(output), 4)
    with pytest.raises(ValueError):
        ns.recording(1, np.vstack((x[0], x)))


def test_exported_copy_is_checked_without_opening_a_writable_journal(experiment, tmp_path, monkeypatch):
    folder = tmp_path / "export"
    experiment.initialize(folder)
    original = (folder / "state").read_bytes()
    folder.chmod(0o755)
    with pytest.raises(ValueError), experiment.journal(folder):
        pytest.fail("an unsafe live directory should not open")

    def denied(*args, **kwargs):
        pytest.fail("reading evidence cannot open a writer")

    monkeypatch.setattr(experiment, "journal", denied)
    record, memory = experiment.archived(folder)
    assert record.encode() == original and memory.book.lessons == 0
    (folder / "state").write_bytes(original[:-1])
    with pytest.raises(ValueError):
        experiment.archived(folder)


def test_timing_and_masks_have_no_future_influence(experiment, tmp_path):
    ns = experiment.ns
    a = data()
    b = a.copy()
    b[:5000, 1] = 4
    b[5000:, 2:] += 2
    modes = []
    for p, raw in enumerate([a, b]):
        path = tmp_path / f"memory-{p}"
        experiment.initialize(path)
        r = ns.recording(1, raw)
        result = experiment.run(r, path, "cold_active")
        assert len(result["questions"]) == 2
        first = result["questions"][0]
        assert first[0] == 1249 and first[1] <= first[0]
        assert ns.lesson(r.y, first[1]) == first[2]
        decisions = list(experiment.rows(result["windows"], r.info["seconds"]))
        assert all(tuple(v) == (-1, 0, -1, 0, 0) for v in decisions[:50])
        modes.append((first, decisions))
        counts, _, _ = experiment.score(result, r.info, "cold_active", [])
        assert counts["questions"] == 2 and counts["ticks"] == len(raw)
        assert counts["hits"] + counts["missed"] == counts["events"]
        assert counts["known"] + counts["other"] == r.info["seconds"]
        result["questions"][0][1] = result["questions"][1][1]
        with pytest.raises(ValueError):
            experiment.score(result, r.info, "cold_active", [])
    assert modes[0][0][1] == modes[1][0][1] and modes[0][0][2] != 4 == modes[1][0][2]
    assert modes[0][1][:50] == modes[1][1][:50]


def test_independent_clock_and_population_split(experiment, tmp_path):
    ns = experiment.ns
    data_a = []
    for person in ns.PEOPLE:
        a = data(5241)
        a[:, 1] = 1 if person != 2 else 2
        a[:, 2:] = person / 4
        data_a.append(ns.recording(person, a))
    ref = ns.describe(data_a)
    for p in ns.PEOPLE:
        donors = experiment.donors(ref["people"], p)
        assert [k for k, _, _ in donors] == [i for i in ns.PEOPLE if i != p]
        assert all(end == 124 for _, end, _ in donors)
    src = tmp_path / "teacher"
    clips = experiment.donors(ref["people"], 2)
    experiment.teach_start(src, clips, data_a)
    g = experiment.run(data_a[1], src, "transfer_frozen")
    assert g["groups"] == [[1, 40]] and g["initial"] == g["final"] and not g["questions"]
    totals, _, _ = experiment.score(g, ref["people"][1], "transfer_frozen", clips)
    assert totals["right"] == 0 and totals["missed"] == 1
    with pytest.raises(ValueError):
        experiment.score(g, ref["people"][1], "transfer_frozen", [[2, 124, 2]])
    raw = bytearray(ns.unpack(g["windows"], 52 * experiment.FMT.size))
    raw[2] = 3
    g["windows"] = ns.pack(raw)
    with pytest.raises(ValueError):
        experiment.score(g, ref["people"][1], "transfer_frozen", clips)


def test_hundred_hz_and_vector_converter_match_even_at_gaps(experiment, tmp_path):
    from tfcd.live import HundredHz, Live

    ns = experiment.ns
    table = data(12883)
    table[:, 2:] += np.random.default_rng(55).normal(0, 0.8, (len(table), 9))
    table[5205, 2] = np.nan
    table[8434, 10] = np.nan
    table = np.delete(table, [2223, 10242], axis=0)
    rec = ns.recording(1, table)
    p, q = tmp_path / "vector", tmp_path / "jsonl"
    for folder in (p, q):
        experiment.initialize(folder)
    report = experiment.run(rec, p, "cold_active")
    results = []
    with experiment.journal(q) as store:
        live = HundredHz(Live(store, learn=True))
        for row in table:
            item = dict(at_ns=round(row[0] * 100) * ns.TICK)
            for site, values in zip(ns.CHANNELS, row[2:].reshape(3, 3), strict=True):
                item[site] = [float(x) if np.isfinite(x) else None for x in values]
            msg = live.accept(item)
            if not msg or msg["event"] == "gap":
                continue
            results.append(
                (
                    ns.CODES[msg["observed"]],
                    msg["strength"],
                    ns.CODES[msg["stable"]],
                    msg["examined"],
                    msg["early"],
                )
            )
            if "question" in msg:
                index = msg["question"]["end_ns"] // ns.TICK - rec.info["first"]
                selected = ns.lesson(rec.y, index // 4)
                live.accept(dict(answer=msg["question"]["token"], word=ns.NAMES[selected]))
        assert store.current.digest == report["final"]
    assert results == list(experiment.rows(report["windows"], rec.info["seconds"]))
