"""Capacity, subject reuse and stop rules shared by both reconstructions of the ablation."""

import hashlib
import io
import json
import math
import statistics
from dataclasses import dataclass
from zipfile import ZipFile

import hard_eval as hard
import numpy as np
from core_ablation_build import ARMS, ROOT
from fault_eval import demand
from learned_correction_eval import HAR, plan

from tfcd.artifacts import digest, fixture
from tfcd.session import check_model

PLAN = "173fdb5a741f50ec9e790b58e3ce11d450675fbb66981c5458c7864b9c895479"
REGISTER = "09af83aec44dc9e1fdad975d51d0a938fb8eb63a1c11ec3fad10e9c95458d888"
LAB = "tfcd.memory-ablation.1"
BOOK = ROOT / "research"
EVIDENCE = BOOK / "evidence"
TRACKS = ("fixed", "flip", "partial", "margin", "founders")
EXTENDED = ("fixed", "flip", "founders")
FORKS = ("flip", "partial", "founders")
PHASES = (("S", "C", "R", "V"), ("L", "G", "P"), ("N", "H24", "H48", "K48", "K192"))
CELLS = tuple((kind, delay) for kind in TRACKS for delay in (0, 4))
UNITS = 20
HORIZON = 680
DIAGNOSTIC = 48
TICKS = 620
TARGET = 62
MAX_FORKS = 240
MAX_ROWS = 2160
MAX_DECISIONS = 1_602_720
MAX_CPU = 7200
DISK = 512 * 1024**2


def previous():
    """Audit already-seen data and rule out claims before spending any new decisions."""
    demand(
        digest(BOOK / "CORE_ABLATION_PROTOCOL.md") == PLAN
        and digest(BOOK / "MECHANISM_DECISIONS.md") == REGISTER,
        "unregistered protocol",
    )

    def prior(name):
        return json.loads((EVIDENCE / (name + ".json")).read_bytes())

    old = prior("local-geometry")
    idx = [old["layouts"].index(a) for a in ([24, 3, 0], [48, 3, 0], [48, 5, 3])]
    limits = {}
    for name, group in old["panels"].items():
        pairs = group["fixed"]["stream"]["rows"]
        demand(len(pairs) == 20, "prior sample count")
        limits[name] = [sum(max(v[idx[0]], v[idx[1]]) for v in pairs), sum(v[idx[2]] for v in pairs)]
    demand(limits["new2"] == [10511, 10529], "unverified upper bound")
    people = prior("disjoint")["groups"]
    people_seen = [sorted(int(p) for p in people[f"{k}/fixed"]["hold"]["dual64"]) for k in range(2)]
    demand(sorted(people_seen[0] + people_seen[1]) == list(range(1, 31)), "subject reuse")
    d = prior("bank-count")
    bank = {}
    for world in ("fixed", "reversing"):
        for pair in (("F2x96", "A1x96"), ("A2x96", "F2x96"), ("A2x96", "K192"), ("A2x96", "K64")):
            a, b = [d["order"].index(x) for x in pair]
            x = [
                [r[a] - r[b] for r in d["cells"][str(2027030101 + 100 * i)][world]["paired"]]
                for i in range(64)
            ]
            se = math.sqrt(statistics.mean(statistics.variance(row) for row in x) / 20)
            bank[world + "/" + "/".join(pair)] = dict(
                total=sum(map(sum, x)),
                nonnegative=sum(sum(row) >= 0 for row in x),
                se=round(se, 6),
                sensitivity_pp=round(100 * 3.342 * se / 620, 5),
            )
    demand(
        bank["fixed/A2x96/K192"]["nonnegative"] == 0
        and bank["fixed/A2x96/K192"]["total"] == -6369
        and bank["reversing/A2x96/K192"]["total"] == 276106,
        "capacity ledger",
    )
    count = sum(
        (len(EXTENDED) if k == 1 else len(TRACKS)) * len(p) * 2 * UNITS for k, p in enumerate(PHASES)
    )
    demand(
        sorted(a for part in PHASES for a in part) == sorted(ARMS)
        and len(set(ARMS)) == 12
        and count == MAX_ROWS
        and len(FORKS) * 2 * 2 * UNITS == MAX_FORKS
        and count * (HORIZON + DIAGNOSTIC) + MAX_FORKS * 3 * 42 == MAX_DECISIONS
        and 2 * MAX_DECISIONS <= 3_264_000,
        "unregistered research cost",
    )
    return dict(
        one_choice=limits,
        seen=people_seen,
        paired=bank,
        protocol=PLAN,
        register=REGISTER,
        ceilings=dict(
            arms=len(ARMS),
            rows=count,
            forks=MAX_FORKS,
            per_build=MAX_DECISIONS,
            both=2 * MAX_DECISIONS,
            cpu=MAX_CPU,
            disk=DISK,
        ),
    )


@dataclass(frozen=True)
class Case:
    track: str
    delay: int
    i: int
    model: np.ndarray
    x: np.ndarray
    y: np.ndarray
    requested: np.ndarray
    owner: np.ndarray

    @property
    def name(self):
        return f"{self.track}/{self.delay}/{self.i:02}"

    def fingerprint(self):
        h = hashlib.sha256(self.name.encode())
        for a in (self.model, self.x, self.y, self.requested, self.owner):
            h.update(a.tobytes())
        return h.digest()


def data(har):
    demand(digest(har) == HAR, "HAR input mismatch")
    models, raw, truth = fixture()
    a, b, c, d, e, f = hard.load_har(har)
    real = hard.real_bank(a, b, d, e)
    demand(len(c) == 21 and len(f) == 9 and not c & f, "subjects")
    # Feature selection uses only the training pool, before looking at any treatment.
    center = float(np.median(real[0][:, 0]))
    ids = []
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as raw_zip:
        for side, codes in (("train", b), ("test", e)):
            all_people = np.array(
                raw_zip.read(f"UCI HAR Dataset/{side}/subject_{side}.txt").split(), dtype=int
            )
            ids.append(all_people[np.isin(codes, [hard.SIT, hard.STAND])])
    out = {}
    for i, model in enumerate(models):
        check_model(model)
        seed = 20200 + i
        u, v, k = hard.draw_balanced(real[0], real[1], np.random.default_rng([seed, 55]))
        q, bits, held = hard.draw_balanced(real[2], real[3], np.random.default_rng([seed, 56]))
        owner = np.r_[ids[0][k], ids[1][held][:48]]
        t = np.arange(HORIZON)
        regime = ((t >= 160) & (t < 300)) | ((t >= 420) & (t < 560))
        demand(0.38 < float((u[:, 0] > center).mean()) < 0.62, "partial coverage")
        for track in TRACKS:
            if track == "founders":
                h = raw[(i + 10) % 20]
                inputs = np.vstack([raw[i], h[:48]])
                labels = np.r_[truth[i], np.argmax(h[:48, :2], axis=1)]
            elif track == "margin":
                x, y, xq, yq = hard.founder_pack("margin", i, raw, seed, {}, True, None)[:4]
                inputs = np.vstack([x, xq[:48]])
                labels = np.r_[y, yq[:48]]
            else:
                inputs = np.vstack([u, q[:48]])
                change = regime & ((track == "flip") | ((track == "partial") & (u[:, 0] > center)))
                labels = np.r_[v.astype(int) ^ change, bits[:48]]
            for lag in (0, 4):
                mask = plan(seed, i % 4) if lag else np.ones(HORIZON, dtype=bool)
                sample = Case(
                    track,
                    lag,
                    i,
                    np.ascontiguousarray(model, dtype="<f8"),
                    inputs.astype("<f8"),
                    labels.astype("u1"),
                    mask.astype("u1"),
                    owner.astype("u1") if track in TRACKS[:3] else np.zeros(728, "u1"),
                )
                demand(
                    sample.name not in out and sample.y.shape == (728,) and sample.y.max() == 1, "case"
                )
                out[sample.name] = sample
    return out


def choose(delta):
    """This is the only routing decision. A negative result cannot cause a new search."""
    demand(set(delta) == {(w, d) for w in ("fixed", "flip") for d in (0, 4)}, "routing cells")
    demand(
        all(len(x) == 20 and all(type(n) is int and abs(n) <= 620 for n in x) for x in delta.values()),
        "paired positions",
    )

    def strong(v):
        return sum(v) >= TARGET and statistics.mean(v) > 2.5 * statistics.stdev(v) / math.sqrt(20)

    return all(strong(delta["flip", d]) and sum(delta["fixed", d]) >= -TARGET for d in (0, 4))


def schedule(cases):
    demand(len(cases) == len(CELLS) * UNITS, "complete sample")
    for p, arms in enumerate(PHASES):
        for track, d in CELLS:
            if p == 1 and track not in EXTENDED:
                continue
            for i in range(UNITS):
                case = cases[f"{track}/{d}/{i:02}"]
                for a in arms:
                    yield p, case, a


def stamp(cases):
    return hashlib.sha256(b"".join(cases[n].fingerprint() for n in sorted(cases))).hexdigest()
