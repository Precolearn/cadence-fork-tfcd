"""Preregistered binary validity comparison. No policy edits, devices or network."""

import argparse
import io
import json
import struct
from pathlib import Path
from zipfile import ZipFile

import hard_eval as hard
import numpy as np
import pocket_eval as pocket
from applicability_models import Neighbors
from fault_eval import demand, save
from learning_eval import SWITCHES, advance
from validity_scores import summarize

from tfcd.artifacts import digest, fixture
from tfcd.qualification import QualifiedChoice, QualifiedGate
from tfcd.session import AuditSession
from tfcd.validity import ReportMonitor, ValidityGate

ROOT = Path(__file__).resolve().parents[1]
PLAN = "57baf43f4a6a5da5049dd97b6502348de01f2bf2f628f524c1b4784121a48504"
PROTOCOL = ROOT / "research/VALIDITY_PROTOCOL.md"
QUALIFIED_PLAN = "b7cf1e899ce162f85b98d42a2738663ca162bfece1eda7383e015989f498b248"
QUALIFIED_PROTOCOL = ROOT / "research/QUALIFICATION_PROTOCOL.md"
SEED = 25122501
REPEATS = 8


def motion_bank(path, *, swapped=False):
    demand(digest(path) == pocket.SHA, "wrong MotionSense ZIP")
    points, bits, people = [], [], []
    with ZipFile(path) as z:
        for (person, k, _), name in pocket.files(z).items():
            if k in (3, 4):
                windows = list(pocket.windows(pocket.accel(z, name), hop=128))
                points.extend(windows)
                bits.extend([k - 3] * len(windows))
                people.extend([person] * len(windows))
    features = hard.har_features(points)
    people, bits = np.asarray(people), np.asarray(bits)
    demand(set(people) == set(range(1, 25)), "wrong MotionSense subjects")
    train = people > 12 if swapped else people <= 12
    a, b, _, _ = hard.zscore(features[train], features[~train])
    return hard.finite_inputs(b), bits[~train], people[~train], hard.ridge_fit(a, bits[train])


def har_bank(path, *, swapped=False):
    train, ytr, known, test, yte, others = hard.load_har(path)
    demand(len(known) == 21 and len(others) == 9, "wrong HAR split")
    if swapped:
        train, ytr, test, yte, others = test, yte, train, ytr, known
    part = "train" if swapped else "test"
    bank = hard.real_bank(train, ytr, test, yte)
    with (
        ZipFile(path) as outer,
        ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as z,
        z.open(f"UCI HAR Dataset/{part}/subject_{part}.txt") as f,
    ):
        people = np.loadtxt(f, dtype=int)[np.isin(yte, [hard.SIT, hard.STAND])]
    demand(set(people) == others, "wrong HAR subjects")
    return (bank[2], bank[3], people, bank[4]), {"real": bank}


def schedule(x, labels, warm, rng, *, extra=False, ranges=None):
    n = len(labels)
    cuts = rng(1)
    left, right = ranges or (((40, 52), (94, 106)) if n == 144 else ((24, 31), (58, 65)))
    start, end = int(cuts.integers(*left)), int(cuts.integers(*right))
    changes = [start, end]
    flip = (np.arange(n) >= start) & (np.arange(n) < end)
    reverse = labels ^ flip
    partial = labels ^ (flip & (x[:, 3] >= np.median(x[:warm, 3])))
    random = rng(3).integers(2, size=n)
    yield "fixed", labels, labels, []
    yield "reverse", reverse, reverse, changes
    yield "noisy", reverse, reverse ^ (rng(2).random(n) < 0.1), changes
    yield "partial", partial, partial, changes
    yield "masked", reverse, labels, changes
    yield "random", random, random, []
    if extra:
        late = np.where(np.arange(n) < start, random, labels)
        brief = labels.copy()
        brief[start : start + 4] ^= 1
        yield "late", late, late, [start]
        yield "brief", brief, brief, [start, start + 4]


def play(packed, x, reported, weights, *, qualified=False):
    """Only observations and post-decision reports cross this boundary."""
    actor = AuditSession(packed, guarded=True)
    neighbor = Neighbors(48)
    gate_type = QualifiedGate if qualified else ValidityGate
    gates = {"native": gate_type()}
    if weights is not None:
        gates["shared"] = gate_type()
    histories = {
        key: {
            k: []
            for k in (
                "vote",
                "risk",
                "local_risk",
                "alarm",
                "local_alarm",
                "margin",
                "use",
                "review",
                "gate",
            )
        }
        for key in gates
    }
    if qualified:
        for history in histories.values():
            history.update(established=[], local_established=[], first=[], admitted=[])
    local, forced, knn = [], [], []
    reward = None
    for tick, point in enumerate(x):
        c = advance(actor, point, reward, tick, 0)
        vote = struct.unpack_from("<Q", c.raw, 10 * 8)[0]
        demand(not c.local or c.action == vote, "native bypassed local fallback")
        local.append(vote)
        forced.append(int(c.local))
        knn.append(neighbor.predict(point))
        candidates = {"native": c.action}
        if weights is not None:
            candidates["shared"] = int(hard.ridge_pred(weights, point)[0])
        decisions = {}
        for name, gate in gates.items():
            candidate = candidates[name]
            decision = gate.choose(tick, candidate=None if c.local else candidate, local=vote)
            decisions[name] = decision
            history = histories[name]
            if isinstance(decision, QualifiedChoice):
                d = decision.comparison
                history["first"].append(d.action)
                history["established"].append(int(decision.candidate_status != "unproven"))
                history["local_established"].append(int(decision.local_status != "unproven"))
                alarm = decision.candidate_status == "expired"
                local_alarm = decision.local_status == "expired"
            else:
                d = decision
                alarm, local_alarm = d.candidate_suspect, d.local_suspect
            history["vote"].append(candidate)
            history["risk"].append(d.candidate_risk)
            history["local_risk"].append(d.local_risk)
            history["alarm"].append(int(alarm))
            history["local_alarm"].append(int(local_alarm))
            history["margin"].append(d.margin)
            history["use"].append(int(decision.use_candidate))
            history["review"].append(int(decision.needs_review))
            history["gate"].append(decision.action)
        # All outputs have been sealed. Only now can this round's outcome be read.
        bit = int(reported[tick])
        reward = c.action == bit
        neighbor.learn(point, knn[-1], knn[-1] == bit)
        for name, decision in decisions.items():
            gates[name].settle(decision, success=decision.action == bit)
            if qualified:
                a, b = gates[name].established
                histories[name]["admitted"].append(int(a) + 2 * int(b))
    return dict(local=local, forced=forced, knn48=knn, histories=histories)


def audits(actions, reported, truth, rng):
    phase = int(rng(4).integers(8))
    errors = rng(5).random(len(actions)) < 0.01
    result = {}
    for name, labels in (("perfect", truth), ("fallible", truth ^ errors)):
        monitor = ReportMonitor()
        flags, checks = [], []
        for i, action in enumerate(actions):
            flags.append(int(monitor.suspect))
            label = int(labels[i]) if i % 8 == phase else None
            checks.append(label)
            monitor.observe(
                i, success=action == int(reported[i]), check=None if label is None else action == label
            )
        result[name] = dict(labels=checks, alarm=flags)
    return result


def samples(data, bank, models, *, qualified=False):
    features, bits, people, weights = bank
    group, size, warm = (1, 144, 24) if data == "motion" else (2, 88, 16)
    for index, person in enumerate(sorted(set(people.tolist()))):
        mask = people == person
        for repeat in range(REPEATS):

            def rng(purpose, person=person, repeat=repeat):
                return np.random.default_rng([SEED + int(qualified), group, person, repeat, purpose])

            x, labels, pick = hard.draw_balanced(features[mask], bits[mask], rng(0), size)
            fixed = None
            for world, truth, reported, changes in schedule(x, labels, warm, rng, extra=qualified):
                trace = play(models[index % len(models)], x, reported, weights, qualified=qualified)
                if world == "fixed":
                    fixed = trace
                if world == "masked":
                    demand(trace == fixed, "hidden truth changed the policy")
                checks = {}
                if not qualified and world in ("fixed", "masked"):
                    checks = audits(trace["histories"]["shared"]["gate"], reported, truth, rng)
                yield dict(
                    data=data,
                    person=person,
                    repeat=repeat,
                    world=world,
                    warm=warm,
                    pick=pick.tolist(),
                    changes=changes,
                    truth=truth.tolist(),
                    reported=reported.tolist(),
                    checks=checks,
                    **trace,
                )


def original(models, raw, banks):
    prior = json.loads((ROOT / "research/evidence/applicability.json").read_bytes())["groups"]["real"]
    for i, model in enumerate(models):
        for world, reverse in hard.WORLDS:
            x, y = hard.founder_pack("real", i, raw, 200 + i + hard.FORMAL_SEED, banks, reverse, None)[:2]
            trace = play(model, x, y, None)
            for key, actions in (
                ("local", trace["local"]),
                ("knn48", trace["knn48"]),
                ("native_on", trace["histories"]["native"]["vote"]),
            ):
                target = prior[world]["methods"][key]["by_stream"][i]
                demand(
                    int((np.asarray(actions)[hard.WARM :] == y[hard.WARM :]).sum()) == target,
                    f"original HAR mismatch {world} {key} {i}",
                )
            yield dict(
                data="original",
                person=200 + i,
                repeat=0,
                world=world,
                warm=hard.WARM,
                changes=list(SWITCHES) if reverse else [],
                truth=y.tolist(),
                reported=y.tolist(),
                checks={},
                **trace,
            )


def evaluate(har_path, motion_path, output, *, qualified=False):
    demand(digest(PROTOCOL) == PLAN, "protocol changed")
    if qualified:
        demand(digest(QUALIFIED_PROTOCOL) == QUALIFIED_PLAN, "qualification protocol changed")
    models, raw, _ = fixture()
    har, banks = har_bank(har_path, swapped=qualified)
    motion = motion_bank(motion_path, swapped=qualified)
    output.mkdir(parents=True, exist_ok=False)
    events = output / "events.jsonl"
    with events.open("x", encoding="ascii", newline="\n") as f:
        streams = [
            samples("motion", motion, models, qualified=qualified),
            samples("har", har, models, qualified=qualified),
        ]
        if not qualified:
            streams.append(original(models, raw, banks))
        for stream in streams:
            for row in stream:
                print(json.dumps(row, allow_nan=False, sort_keys=True, separators=(",", ":")), file=f)
    result = summarize(events, qualified=qualified)
    if qualified:
        demand(
            digest(QUALIFIED_PROTOCOL) == QUALIFIED_PLAN, "qualification protocol changed while running"
        )
        result["qualification"] = QUALIFIED_PLAN
    demand(digest(PROTOCOL) == PLAN, "protocol changed while running")
    save(
        output / ("qualification.json" if qualified else "validity.json"),
        dict(protocol=PLAN, trace=digest(events), har=hard.har_eval.SHA, motion=pocket.SHA, **result),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("motion", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--qualified", action="store_true", help="swap participants and test prior support"
    )
    args = parser.parse_args()
    evaluate(args.har, args.motion, args.output, qualified=args.qualified)
