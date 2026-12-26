"""Challenge every negative address and the rule-specific coverage certificate."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gzip
import json
import subprocess

import check_negative_table as audit
import check_negative_table_replay as replay
import negative_table_eval as ev
import negative_table_scores as s
from write_reasons_eval import CLAUSES


def test_both_native_implementations_and_visited_set(tmp_path):
    rule = ev.PREDICATE
    for j, term in enumerate(CLAUSES):
        rule = rule.replace(term, f"k & {1 << j} != 0")
    program = (
        ev.TRACK
        + replay.HOOK
        + """
    fn main() {
        for t in 0..=255u8 {
            for k in 0..8u8 {
                select_table(t);
                for j in 0..8 { entry(j,(t>>j)&1 != 0); }
                for reward in [true,false] {
                    RULE
                    let expected=if reward { k!=0 } else { ((t as u16)/(1<<k))%2 == 1 };
                    assert_eq!(expected,insert);
                    assert_eq!(expected,accept(reward,k));
                    let used=if reward {0} else {1<<k};
                    assert_eq!(visited_entries(),used);
                    for j in 0..8 {assert_eq!(used_entry(j),used&(1<<j) != 0);}
                }
            }
        }
    }
    """.replace("RULE", rule)
    )
    out = tmp_path / "check"
    subprocess.run(
        ["rustc", "--edition=2021", "-Dwarnings", "-o", str(out), "-"],
        input=program,
        text=True,
        check=True,
    )
    subprocess.run([str(out)], check=True)


@pytest.mark.parametrize("k", range(8))
def test_path_must_not_depend_on_unused_bits(k):
    a = np.array([[t & (255 ^ (1 << k)), 255 ^ (1 << k)] for t in range(256)], dtype="u1")
    s.check_neighbors(a)
    audit.consistent(list(map(bytes, a)))
    a[255, 0] ^= 1
    with pytest.raises(RuntimeError, match="unseen bit"):
        s.check_neighbors(a)
    with pytest.raises(ValueError, match="path dependence"):
        audit.consistent(list(map(bytes, a)))


@pytest.mark.parametrize("k", range(8))
def test_observation_can_change_without_changing_outcome(k):
    a = np.array([[0, 1 << k | ((t >> k) & 1) * (1 << ((k + 1) % 8))] for t in range(256)], dtype="u1")
    s.check_neighbors(a)
    audit.consistent(list(map(bytes, a)))


@pytest.mark.parametrize(
    "j,col,value,why",
    [
        (0, 4, 679, "baseline"),
        (1, 4, 679, "retention"),
        (0, 5, 0, "normal_late"),
        (0, 8, 43, "normal_late"),
        (1, 5, 43, "fault_late"),
        (1, 8, 0, "fault_late"),
        (0, 9, 62, "normal_relapse"),
        (1, 12, 21, "fault_relapse"),
        (0, 5, 42, None),
        (1, 7, 1, None),
    ],
)
def test_no_trade_between_windows(j, col, value, why):
    pair = [dict(row=[fault, 0, 0, 0, 680, *([42] * 4), *([0] * 4)]) for fault in (-1, 8)]
    pair[j]["row"][col] = value
    for p, q in [(0, 0), (-1, 100), (100, -1), (-1, -1)]:
        got = s.reasons(pair, 680, [p + 100, q + 100], [[100], [100]])
        assert got == audit.fail(pair, 680, [p, q])
        assert got == ([why] if why else []) + ["fixed"] * (p < 0) + ["reversing"] * (q < 0)


@pytest.mark.parametrize("diff", [-1, 1])
def test_exact_size_before_branch_interpretation(tmp_path, diff):
    (tmp_path / "inputs.json").write_text("{}")
    with gzip.open(tmp_path / "decisions.gz", "wb") as f:
        f.write(bytes(305152 + 880640 + diff))
    with pytest.raises(RuntimeError, match="archive bounds"):
        s.read_archive(tmp_path, tmp_path / "absent")


def test_measured_witnesses():
    book = json.loads((s.PRIOR.parent / "negative-table.json").read_bytes())
    rows = book["records"]
    assert [r["rule"] for r in rows] == list(range(256))
    assert s.summarize(rows) == book["summary"]
    assert all(r["failed"] for r in rows)
    assert {tuple(u["seen"] for u in r["late"]) for r in rows} == {(226, 194)}
    for t, r in enumerate(rows):
        assert r["late"][0]["row"][4] == 680
        assert r["late"][1]["miss"] == ([621] if t & 2 else [])
        if t & 2 == 0:
            assert r["vs48"][1] <= -760
    assert {t for t, r in enumerate(rows) if r["vs48"][1] == -760} == {121, 248, 249}
    assert sum(min(r["vs48"]) >= 0 for r in rows) == 70
    assert rows[250]["vs48"] == [206, 10] and rows[254]["vs48"] == [209, -10]
