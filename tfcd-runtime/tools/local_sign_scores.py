"""Change only the local comparison in a temporary native build. Compare full histories."""

import argparse
import ctypes as ct
import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory

import hard_eval as hard
from capacity_build import sources
from check_expiry import Host
from check_issued_history import POST
from context_lock_build import build, replace_one
from fault_eval import demand, save
from live_context_eval import ROOT

from tfcd.artifacts import digest, fixture
from tfcd.session import native

PLAN = "1bec6cf8f7cc133b43dd43f1e3211f40f11d45e2496397f30ca629d53d173229"
HARD = "ce9d03b9f7170cfbce66ebdb5fa97c029b6ad827c30d9f64c550e4032060d725"
PACK = "9af54152c4e1f71671599d8d80a4943e542b48bdd16f8056ebc28739c411c89b"
PROBE = """
#[no_mangle]
pub extern "C" fn tfcd_sign_grid(a: f64, b: f64, c: f64, truths: u32) -> u32 {
    let mut answer = 0;
    for mask in 0..8u32 {
        let mut h = Hot::ZERO;
        for (i, &score) in [a,b,c].iter().enumerate() {
            let action = (mask >> i) & 1;
            h.add([score,0.,0.,0.], action as usize, action == ((truths >> i) & 1));
        }
        let (votes, local) = h.both(&[1.,0.,0.,0.]);
        answer |= u32::from(votes[1] > votes[0]) << mask;
        answer |= u32::from(local) << (mask + 8);
    }
    answer
}
"""
FIELDS = ("home", "proposal", "context", "issue", "decision", "teacher", "end")


def compare_source(actor, control):
    actor = replace_one(
        actor,
        "let local = self.fallback.votes(&key[..4]);",
        "let (_, local) = self.fallback.both(&key[..4]);",
    )
    actor = replace_one(
        actor, "out.local = u64::from(local[1] > local[0]);", "out.local = u64::from(local);"
    )
    signature = "pub fn votes(&self, x: &[f64]) -> [f64; 2] {"
    control = replace_one(
        control,
        signature,
        signature
        + """
        self.both(x).0
    }
    #[inline]
    pub fn both(&self, x: &[f64]) -> ([f64; 2], bool) {
        let mut delta = 0.;""",
    )
    site = "            answer[e.unsigned_abs() as usize - 1] += e.signum() as f64 * (best - 0.7) / 0.3;"
    control = replace_one(
        control,
        site,
        site
        + """
            assert!(best <= 1.001);
            delta += if e == 2 || e == -1 { best - 0.7 } else { -(best - 0.7) };""",
    )
    return actor, replace_one(control, "\n        answer\n", "\n        (answer, delta > 0.)\n")


def trial(folder):
    a, b = compare_source(*sources("native"))
    lib = native(build(folder / "sign", a + POST + PROBE, b))
    lib.tfcd_history_after.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint64, ct.c_uint64]
    lib.tfcd_sign_grid.argtypes = [ct.c_double] * 3 + [ct.c_uint32]
    lib.tfcd_sign_grid.restype = ct.c_uint32
    return lib


def grid(lib, lower=702, upper=1000):
    totals = {}
    for mask in [1, 6]:
        count = Counter(
            dict(
                cases=0,
                flips=0,
                new_flips=0,
                exact_ties=0,
                round_ties=0,
                targets_differ=0,
                old_exact=0,
                new_exact=0,
                old_round=0,
                new_round=0,
            )
        )
        sha = hashlib.sha256()
        for a in range(lower, upper + 1):
            for b in range((a + 701) // 2, a):
                scores = [v / 1000 for v in [a, b, a + 700 - b]]
                signs = [1 if mask >> i & 1 else -1 for i in range(3)]
                exact = sum(s * (Fraction(x) - Fraction(0.7)) for x, s in zip(scores, signs, strict=True))
                rounded = sum(s * Fraction((x - 0.7) / 0.3) for x, s in zip(scores, signs, strict=True))
                word = int(lib.tfcd_sign_grid(*scores, mask))
                sha.update(word.to_bytes(2, "little"))
                old, new = word & 255, word >> 8
                count["cases"] += 1
                count["flips"] += old not in (0, 255)
                count["new_flips"] += new not in (0, 255)
                count["exact_ties"] += exact == 0
                count["round_ties"] += rounded == 0
                count["targets_differ"] += (exact > 0) != (rounded > 0)
                for target, value in (("exact", exact), ("round", rounded)):
                    for arm, byte in (("old", old), ("new", new)):
                        count[arm + "_" + target] += (byte ^ (255 * int(value > 0))).bit_count()
        demand(count["new_flips"] == count["new_exact"] == 0, "unstable or incorrect sign")
        totals[str(mask)] = dict(count, sha=sha.hexdigest())
    return totals


def walk(lib, model, x, y, mode, stamp):
    host = Host(lib, model, x, y)
    rows = []
    last = None
    for t in range(681):
        payload = host.next(t, last, mode)
        stamp.update(payload)
        f = host.frame
        last = f[11]
        rows.append((f[10], f[9], f[5], last, payload[:128], payload[128:]))
    end = host.state()
    stamp.update(end)
    return rows, end


def counts(arms, label, mode, expected):
    (left, s0), (right, s1) = arms
    diff = [sum(r[k] != s[k] for r, s in zip(left[:680], right[:680], strict=True)) for k in range(6)]
    diff.append(int(s0 != s1))
    correct = [sum(row[t][3] == int(label[t]) for t in range(60, 680)) for row in (left, right)]
    if mode == "timely":
        demand(correct[0] == expected, "original stream")
    return [*correct, *diff, int(left[680] != right[680])]


def score(har):
    baseline = ROOT / "research/evidence/hard.json"
    demand(
        digest(baseline) == HARD
        and digest(Path(hard.__file__)) == PACK
        and digest(ROOT / "research/LOCAL_SIGN_PROTOCOL.md") == PLAN,
        "sources",
    )
    book = json.loads(baseline.read_bytes())
    demand(digest(har) == book["har_sha256"], "data")
    models, raw, _ = fixture()
    tr, u, _, te, v, _ = hard.load_har(har)
    banks = dict(real=hard.real_bank(tr, u, te, v), noise=hard.noise_bank(tr, te))
    cells = {}
    with TemporaryDirectory() as d:
        path = Path(d)
        libs = [native(build(path / "old", *sources("native"))), trial(path)]
        boundary = grid(libs[1])
        print(boundary, flush=True)
        for typ, sigma in (
            ("real", None),
            ("margin", None),
            ("noise", 0.25),
            ("noise", 0.5),
            ("noise", 1.0),
        ):
            for world, rev in hard.WORLDS:
                ref = book["tracks"][typ][world]
                if sigma is not None:
                    ref = ref[str(sigma)]
                pack = [
                    hard.founder_pack(typ, i, raw, 20200 + i, banks, rev, sigma)[:2] for i in range(20)
                ]
                for mode in ["timely", "late"]:
                    stamps = [hashlib.sha256() for _ in libs]
                    rows = []
                    for i, (x, y) in enumerate(pack):
                        arms = [
                            walk(lib, models[i], x, y, mode, h)
                            for lib, h in zip(libs, stamps, strict=True)
                        ]
                        rows.append(counts(arms, y, mode, ref["rows"]["native_on"][i]["correct_60"]))
                    tag = f"{typ}/{sigma}/{world}/{mode}"
                    cells[tag] = dict(rows=rows, sha=[h.hexdigest() for h in stamps])
                    print(tag, [sum(v) for v in zip(*rows, strict=True)], flush=True)
    return dict(
        schema="tfcd.local-sign.v1",
        protocol=PLAN,
        hard=HARD,
        pack=PACK,
        har=digest(har),
        fields=["old", "new", *FIELDS, "close"],
        grid=boundary,
        cells=cells,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    save(args.output, score(args.har))
