"""Isolate write predicates from impulses, feedback timing and grades."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import json
import subprocess

import write_reasons_eval as lab
import write_reasons_scores as score
from check_reasons_immediate import POLICIES, STARTS, codewords, source
from check_reasons_trace import criterion
from check_write_reasons import aggregate


@pytest.mark.parametrize("name", lab.CHANGES)
def test_one_insertion_change_only(name):
    changed, ctl, _ = lab.variant(name)
    base, c, _ = lab.variant("m7")

    def strip_rule(src):
        header, tail = src.split("let insert = ")
        return header.replace("let _write_conflict", "let write_conflict"), tail.split(";", 1)[1]

    assert strip_rule(changed) == strip_rule(base)
    assert ctl == c
    alt, _ = source(name)
    assert "let flag =" in alt and "let insert =" not in alt
    assert (
        changed.index("self.context = pick")
        < changed.index("let insert =")
        < changed.index("self.hot[self.context].add")
    )


def test_native_truth_tables_distinguish_every_policy(tmp_path):
    cases = []
    for name in lab.CHANGES:
        expr = lab.variant(name)[0].split("let insert = ")[1].split(";")[0]
        for i, term in enumerate(lab.CLAUSES):
            expr = expr.replace(term, f"p[{i}]")
        cases.append(expr)
    program = """fn main(){
    for reward in [false,true] {
        for mask in 0u8..8 {
            let p=[mask&1!=0,mask&2!=0,mask&4!=0];
            for v in [EXPRESSIONS]{print!("{}",u8::from(v));}
            println!();
        }
    }
}
""".replace("EXPRESSIONS", ",".join(cases))
    path = tmp_path / "table"
    subprocess.run(
        ["rustc", "--edition=2021", "-Dwarnings", "-o", str(path), "-"],
        input=program,
        text=True,
        check=True,
    )
    lines = subprocess.check_output([path], text=True).splitlines()
    assert list(lab.CHANGES) == POLICIES and len(lines) == 16
    for i, row in enumerate(lines):
        assert row == "".join(str(int(bool((i % 8) & codewords(n)[i // 8]))) for n in POLICIES)
    columns = list(zip(*lines, strict=True))
    assert len(set(columns)) == 15
    # A policy is identifiable from singleton queries for each sign.
    assert len(set(tuple(c[k] for k in (1, 2, 4, 9, 10, 12)) for c in columns)) == 15


@pytest.mark.parametrize("v,a", [(0.2, 0), (np.nextafter(0.2, 1.0), 1), (np.nextafter(0.2, 0.0), 0)])
@pytest.mark.parametrize("mode,b", [(0, 0), (1, 2), (2, 0)])
def test_strict_tests_use_different_times(v, a, mode, b):
    assert criterion(v, mode, 0.2) == a + b
    assert criterion(v, mode, np.nextafter(0.2, 0.0)) == a + b + 4
    assert criterion(v, mode, np.nextafter(0.2, 1.0)) == a + b


@pytest.mark.parametrize(
    "trip", ["clear", "fixed", "reversing", "late", "retention", "relapse", "control"]
)
def test_no_compensation_between_gates(trip):
    x = {w: np.full((200, 18), 220) for w in score.WORLDS}
    k = list(lab.CHANGES).index("n4") + 3
    for w in x:
        x[w][:, k] = 500
    if trip in x:
        x[trip][-1, k] = 219

    def row():
        return dict(normal=[-1, 600, 219, 214, 680], paths=220, failed=[], stages=[0, 0, 0, 0])

    rows = {k: [row() for _ in range(81)] for k in lab.CHANGES}
    q = rows["n4"][80]
    if trip == "control":
        q["normal"][4] = 679
    if trip in ["late", "retention", "relapse"]:
        q["stages"][["late", "retention", "relapse"].index(trip)] = 1
        q["stages"][-1] = 1
        q["failed"] = [8]
    out = score.grade(x, rows)
    observed = out["arms"]["n4"]
    assert observed == aggregate(rows["n4"], rows["m7"], observed["margins"])
    assert observed["joint"] == (trip == "clear") == ("n4" in out["passing"])


def test_support_and_policy_codes():
    assert tuple(STARTS) == lab.ORDERS
    assert len(set(lab.ORDERS)) == 200 and len(set(lab.TRIALS)) == 81
    assert lab.TRIALS[-1] == (1, 17, True)
    with pytest.raises(RuntimeError):
        lab.variant("n7")
    with pytest.raises(ValueError):
        codewords("m8")


def test_sparse_tape_cannot_reduce_denominator(tmp_path):
    import gzip

    from tfcd.artifacts import digest

    with gzip.open(tmp_path / "paths.gz", "wb") as f:
        f.write(bytes(218 * lab.ROW))
    meta = dict(
        schema="tfcd.reasons-late.v1",
        protocol=lab.PLAN,
        parent=lab.PARENT,
        trace="",
        counts={n: [218] * 81 for n in lab.CHANGES},
        archive=digest(tmp_path / "paths.gz"),
    )
    with pytest.raises(RuntimeError, match="shortened"):
        next(score.records(tmp_path, meta))


def test_known_move_cannot_be_rescued_by_weakening_normal():
    result = json.loads((lab.BASE.parent / "write-reasons.json").read_bytes())
    grades = result["graded"]["arms"]
    assert not result["graded"]["passing"]
    assert sum(r["paths"] for r in grades.values()) == 334318
    assert {k for k in grades if grades[k]["immediate"]} == {"n5"}
    assert result["held621"]["n5"] == [1, 0] and result["held621"]["n4"] == [1, 1]
    assert grades["n5"]["families"] == 1 and not grades["n4"]["families"]
    assert grades["n4"]["margins"]["reversing"]["K48"][2] == 200
    for run in result["probe"]["runs"]:
        saved = {v[0]: v for v in run["entries"]}
        assert 8 not in saved or run["fault"] == -1
        row = saved[161]
        assert row[3] == 0 and row[4] > 0.2
        assert (row[8], row[10], row[11]) == ((1, 5, 0) if run["fault"] < 0 else (0, 1, 11))
