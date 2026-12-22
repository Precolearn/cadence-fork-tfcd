"""Recompute evidence, including every long-run update. Never generates a hardware pass."""

import argparse
import contextlib
import json
import random
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import acoustic_eval
import age_eval
import agent_energy
import agent_replay
import agree_eval
import analogy_eval
import attend_eval
import attention_eval
import blend_eval
import brief_clock
import brief_energy
import challenge_eval
import check_protected
import chronicle_eval
import circuit_eval
import compare_eval
import continuous_eval
import contrast_eval
import course_energy
import course_eval
import crossing_eval
import cutoff_energy
import decimal_energy
import delta_energy
import delta_eval
import delta_repeat
import detail_eval
import detail_tables
import diary_eval
import discover_eval
import dispatch_energy
import door_change
import door_change_tables
import door_eval
import door_tables
import dormant_eval
import duet_eval
import dynamics_eval
import edge_clock_audit
import edge_clock_tables
import edge_eval
import edge_m4
import familiar_eval
import field_eval
import flow_audit
import forage_eval
import gesture_eval
import glimpse_energy
import glimpse_eval
import grounded_attributes
import grounded_eval
import grounded_source
import grounded_tables
import habitat_energy
import habitat_eval
import history_eval
import host_replay
import inquiry_eval
import intake_pair_audit
import intake_pressure
import intake_recovery
import interview_eval
import invent_eval
import joint_eval
import learning_eval
import life_eval
import lineage_eval
import listen_audit
import listen_delays
import listen_eval
import listen_example
import live_eval
import long_eval
import make_scene_cards
import memory_scene_eval
import mesh_eval
import motifs_eval
import motion_audit
import natural_eval
import notice_eval
import observer_recovery
import onboard_clock
import onboard_m4
import onboard_quiet
import onboard_tables
import order_energy
import pace_clock
import paced_eval
import pacing_energy
import pages_eval
import paired_meter
import pattern_eval
import pattern_review_eval
import phrases_eval
import play_eval
import probe_eval
import protected_eval
import pulse_energy
import pulse_eval
import recall_eval
import receiver_tables
import recipe_eval
import recollection_eval
import reconfirm_eval
import reconfirm_tables
import reconfirm_transfer
import rejected_clock
import relay_eval
import response_eval
import rest_eval
import retrace_eval
import revisit_eval
import rhythm_eval
import roam_eval
import scan_eval
import scene_inquiry
import scout_eval
import season_eval
import season_rate
import second_eval
import selective_eval
import serial_clock
import serial_m4
import serial_tables
import spoken_eval
import spot_history
import spotcheck_eval
import staged_clock
import staged_eval
import stream_eval
import successor_eval
import successor_tables
import support_eval
import syntax_revision
import timing_eval
import timing_stream
import trust_eval
import utter_replay
import vision_energy
import vision_eval
import wake_energy
import wake_eval
import watch_eval
import wire_energy
import witness_eval
import wrist_clock_eval
import wrist_quality
from power import PHASES
from rta_eval import ABBA

from tfcd import hardware, soak, software
from tfcd.artifacts import BIN, DATA, SOURCES, digest, fixture, programs
from tfcd.energy import Limits, Reading, integrate
from tfcd.journal import Record
from tfcd.linux import Host
from tfcd.session import AuditSession
from tfcd.trace import Trace, ensure

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_bytes())


def same(a, b, tag):
    ensure(
        json.dumps(a, allow_nan=False, sort_keys=True) == json.dumps(b, allow_nan=False, sort_keys=True),
        tag,
    )


def checked_tree(root, hashes, omit):
    actual = {}
    for p in root.rglob("*"):
        ensure(not p.is_symlink(), "unexpected symbolic link")
        if p.is_file() and p != root / omit:
            actual[str(p.relative_to(root))] = digest(p)
    ensure(actual and actual == hashes, "changed or missing artifact " + str(root))


def replay(t):
    m = t.metrics
    cmd = [
        BIN / "tfcd-replay",
        DATA / "models.bin",
        DATA / "inputs.bin",
        *map(str, (m["groups"], m["each"], m["tau"], m["worker"])),
    ]
    proc = subprocess.run(cmd, cwd=t.directory, capture_output=True, text=True, check=True, timeout=300)
    summary = json.loads(proc.stdout)
    ensure(
        summary["frames"] == m["n"]
        and summary["feedback"] == m["updates"]
        and summary["versions"] == m["published"]
        and summary["mismatches"] == 0,
        "bad independent replay",
    )
    return summary


def check_software(directory):
    r = read(directory / "certificate.json")
    ensure(r["schema"] in ("tfcd.sw.v1", "tfcd.sw.v2"), "unknown software protocol")
    checked_tree(directory, r["sha256"], "certificate.json")
    ensure(r["settings"]["sources"] == SOURCES, "changed fixture")
    t = Trace.read(directory)
    stats = replay(t)
    if "replay" in r:
        same(stats, r["replay"], "replay disagrees")
    if r["schema"] == "tfcd.sw.v2":
        checks = software.qualify(t, stats)
        same(checks, r["checks"], "changed G3a verdict")
        same(t.summary(), r["summary"], "changed timing")
        ensure(
            all(checks.values()) == r["G3a"] and r["G3a"] == (r["status"] == "PASS"),
            "incorrect classification",
        )
        fresh = r["summary"]["snapshots"]["age_ns"]["p999"] < 10000000
        ensure(
            r["G3a_with_age"] == (r["G3a"] and fresh) and r["freshness_under_10ms"] == fresh,
            "age classification",
        )
        ensure(r["microsteps_under_2ms"] == (t.metrics["over_wall"] == 0), "microstep classification")
    return {"recorded_status": r["status"], "protocol": r["schema"], "reexecution": stats}


def check_hardware(directory):
    r = read(directory / "certificate.json")
    ensure(
        r["schema"] == "tfcd.hw.v2"
        and r["mode"] == "run"
        and r["windows"] == ABBA
        and r["G3b"]
        and r["deadline_passed"]
        and not r["blockers"]
        and r["fixtures"] == SOURCES,
        "require canonical measured ABBA run",
    )
    checked_tree(directory, r["sha256"], "certificate.json")
    h = r["host"]
    ensure(
        h["preempt_rt"] and not h["virtualization"] and not h["idle_poll"] and h["counter"],
        "unqualified host",
    )
    host = Host(h, [], None, h["foreground"], h["background"], h["housekeeping"])
    settings = dict(r["settings"])
    limits = Limits(**settings.pop("limits"))
    run = hardware.Run(**settings, limits=limits)
    windows = {False: [], True: []}
    for name in ABBA:
        loc = directory / name
        t = Trace.read(loc)
        busy = name.endswith("-full")
        metrics = hardware.validate(t, run, host, busy)
        row = read(loc / "receipt.json")
        same(t.summary(), read(loc / "timing.json"), "changed trace")
        same(metrics, {k: row[k] for k in metrics}, "invalid hardware timing")
        same(replay(t), row["replay"], "replay mismatch")
        readings = (Reading(*v) for v in read(loc / "energy.json"))
        start, end = int(t.frames[0, 0]), int(t.frames[-1, 2])
        cost = integrate(readings, h["counter"]["modulus_uj"], start, end, limits)
        same(asdict(cost), row["energy"], "changed energy")
        same(cost.joules(len(t.frames)), row["joules_per_trigger"], "joules")
        same(cost.watts(end - start), row["mean_watts"], "watts")
        windows[busy].append(cost)
    verdict = hardware._verdict(run, windows)
    same(verdict, {k: r[k] for k in verdict}, "invalid ABBA verdict")
    return verdict


def check_soak(directory):
    r = read(directory / "receipt.json")
    checked_tree(directory, r["hashes"], "receipt.json")
    stats = read(directory / "stats.json")
    same(
        {k: v for k, v in stats.items() if k not in ("core_us", "latency_us")},
        r["metrics"],
        "changed diagnostic counters",
    )
    t = soak.audit_tail((directory / "tail.bin").read_bytes())
    same(t, r["tail"], "altered tail")
    profile = ("diagnostic", "soak", "thermal").index(r["profile"])
    ensure(
        r["qualified"] == bool(profile) and r["status"] == ("PASS" if profile else "DIAGNOSTIC_ONLY"),
        "no successful run",
    )
    if not profile and "worst_tick" not in stats:
        # The archived, first diagnostic predates the dispatch/core split.
        # It can only be cross-checked as diagnostic, never accepted for qualification.
        ensure(
            t["reason"] == "OK"
            and stats["completed"] == t["completed"] == r["requested"] == 60000
            and stats["deadline_misses"] >= t["misses"]
            and not r["qualified"]
            and stats["feedback"] == 59999
            and all(sum(stats[k]) == 60000 for k in ("core_us", "latency_us")),
            "invalid legacy diagnostic",
        )
    else:
        soak.qualify(stats, t, r["requested"], profile)
    if "worker" in r:
        same(soak._worker(stats), r["worker"], "worker load")
    if profile:
        ensure(
            not r["blockers"]
            and r["initial_memory_bytes"] == r["peak_bytes"]
            and r["initial_memory_bytes"][1] > 0,
            "memory change",
        )
        count = 0
        prev = -1
        with (directory / "resource.jsonl").open() as f:
            for line in f:
                fields = json.loads(line)
                ensure(
                    len(fields) == (7 if profile == 2 else 4) and prev < fields[0], "invalid resource row"
                )
                prev = fields[0]
                ensure(
                    fields[2] <= r["initial_memory_bytes"][0]
                    and fields[3] == r["initial_memory_bytes"][1],
                    "memory change",
                )
                count += 1
        ensure(count == r["samples"] and count >= r["requested"] // 1000 * 9 // 10, "sampling")
    if profile == 2:
        cost = integrate(
            soak.samples(directory / "meter.bin"),
            r["host"]["counter"]["modulus_uj"],
            t["start_ns"],
            t["finish_ns"],
            Limits(**r["meter_limits"]),
        )
        same(asdict(cost), r["energy"], "meter log mismatch")
    return dict(profile=r["profile"], events=t["completed"], misses=stats["deadline_misses"])


def publish(prev, tick, data, amount):
    ensure(tick > prev.tick, "clock regression")
    r = Record(prev.generation + 1, prev.reserved + amount, tick, bytes.fromhex(prev.digest), data)
    return Record.decode(r.encode())


def recovery(doc):
    """Independently reconstruct all candidate, old and acknowledged states."""
    models, x, y = fixture()
    session = AuditSession(models[0])
    reward = None
    frames = []
    images = {}
    for t in range(301):
        c = learning_eval.advance(session, x[0, t], reward, t, 2)
        frames.append(c.raw)
        reward = bool(c.action == y[0, t])
        if 100 <= t + 1 <= 200:
            images[t + 1] = session.checkpoint()
    prev = publish(Record(0, 0, 0, bytes(32), b""), 100, images[100], 128)
    order = [
        (method, phase) for method, n in (("kill", 8), ("reset", 2)) for phase in PHASES for _ in range(n)
    ]
    random.Random(200219).shuffle(order)
    total = 0
    boot = None
    for i, ((method, phase), e) in enumerate(zip(order, doc["events"], strict=True)):
        ensure((method, phase) == (e["method"], e["phase"]), "changed fault point")
        if boot:
            ensure((boot != e["boot"]) == (method == "reset"), "guest boot marker")
        boot = e["boot"]
        tick = 101 + 2 * i
        candidate = publish(prev, tick, images[tick], 128)
        options = (
            [candidate]
            if phase == "directory_sync"
            else ([prev, candidate] if phase == "rename" else [prev])
        )
        valid = [s for s in options if s.digest == e["sha256"]]
        ensure(len(valid) == 1, "no committed state matches recorded digest")
        r = valid[0]
        ensure(
            (r.tick, r.generation, r.reserved) == (e["tick"], e["generation"], e["reserved"]),
            "changed commit metadata",
        )
        warm = AuditSession.restore(models[0], r.data)
        correct = 0
        for t in range(r.tick, r.tick + 100):
            c = learning_eval.advance(warm, x[0, t], bool(warm.last_action == y[0, t - 1]), t, 2)
            ensure(c.raw == frames[t], "warm decision changed")
            correct += int(c.action == y[0, t])
        ensure(correct == e["correct100"], "warm outcome")
        total += correct
        prev = publish(r, tick + 1, images[tick + 1], 128)
        ensure(
            prev.reserved == e["new_ceiling"] and r.reserved <= e["spent"] <= prev.reserved, "reservation"
        )
    ensure(
        total == doc["warm_hits"]
        and doc["verified"] == 50
        and doc["warm_n"] == 5000
        and not doc["wrong_frames"],
        "recovery",
    )
    same(learning_eval.founders(models, x, y, restart=True), doc["founders_restart"], "founder results")
    return dict(matched=50, warm=total)


class Reconstruction:
    def __init__(self, receipt):
        self.current = Record(0, 0, 0, bytes(32), b"")
        self.rows = receipt["transactions"]
        self.version = receipt["qemu"]
        self.boot = None

    def commit(self, tick, data, reserve, *, method, phase):
        e = self.rows[self.current.generation]
        self.current = publish(self.current, tick, data, reserve)
        r = self.current
        if self.boot:
            ensure((self.boot != e["boot"]) == (method == "reset"), "unexpected guest identity")
        self.boot = e["boot"]
        return dict(
            method=method,
            phase=phase,
            tick=r.tick,
            generation=r.generation,
            reserved=r.reserved,
            sha256=r.digest,
            boot=self.boot,
        )


def long_replay(doc):
    rebuilt = long_eval.long_run(None, storage=lambda _: contextlib.nullcontext(Reconstruction(doc)))
    same(doc, rebuilt, "long run did not reproduce all 100 state and update hashes")
    return dict(
        verified=len(rebuilt["transactions"]), updates=rebuilt["events"], correct=rebuilt["correct"]
    )


def verify_index(path):
    index = (path.parent / "EVIDENCE.sha256").read_text(encoding="ascii")
    files = sorted(path.glob("*.json"))
    ensure(files and all(p.is_file() and not p.is_symlink() for p in files), "evidence files")
    ensure(
        index == "".join(f"{digest(p)}  evidence/{p.name}\n" for p in files),
        "changed evidence, missing or unexpected report",
    )


def archive(path, args):
    root = args.archive.resolve(strict=True)
    for method in ("batch", "pace"):
        measured = read(path / f"pulse-{method}.json")
        src = root.parent / "energy" / f"pulse-{method}-1.json"
        same(read(src), measured, "changed pulse meter data")
        header, *measurements = [
            json.loads(r) for r in src.with_suffix(".partial").read_bytes().splitlines()
        ]
        same(
            header,
            {k: v for k, v in measured.items() if k not in ("windows", "analysis")},
            "pulse meter header",
        )
        same(measurements, measured["windows"], "pulse measurements")
    pulse_eval.audit(read(path / "pulse.json"), read(path / "watch.json"), root.parent / "pulse")
    dormant_eval.audit(read(path / "dormant.json"), root.parent / "dormant")
    wrist_clock_eval.audit(
        read(path / "wrist-clock.json"), read(path / "dormant.json"), root.parent / "wrist-clock"
    )
    lineage_eval.audit(read(path / "lineage.json"), read(path / "dormant.json"), root.parent / "lineage")
    guarded = read(path / "protected.json")
    protected_eval.audit(
        guarded, read(path / "lineage.json"), read(path / "wrist-clock.json"), root.parent / "protected"
    )
    check_protected.archive(root.parent / "protected", guarded, read(path / "protected-formal.json"))
    restored = inquiry_eval.policies(root.parent / "inquiry", read(path / "second-look.json"))
    same(restored, read(path / "inquiry.json")["rows"], "different native alternatives")
    software_sets = (
        "sw-base",
        "sw-new1",
        "sw",
        "strict-1",
        "strict-2",
        "strict-3",
        "raw-1",
        "raw-2",
        "raw-3",
    )
    soak_sets = ("soak-60", "soak-60b", "soak-60c", "soak-confirm", "soak-final")

    def compare(name, filename, expected):
        item = root / name / filename
        ensure(
            item.resolve(strict=True).is_relative_to(root)
            and digest(item) == digest(path / (expected + ".json")),
            "outer receipt changed: " + name,
        )

    for name in software_sets:
        label = name if name.startswith("sw-") else ("sw-legacy" if name == "sw" else "sw-" + name)
        compare(name, "certificate.json", label)
        args.software.append(root / name)
    for name in soak_sets:
        compare(name, "receipt.json", name)
        args.soak.append(root / name)
    compare("physical", "certificate.json", "hardware-preflight")
    compare("soak-host", "receipt.json", "soak-preflight")
    same(read(root / "replay-base.json"), read(path / "replay-base.json"), "archived replay result")


def mission(doc):
    totals = Counter()
    by_world = Counter()
    previous = None
    segments = doc["segments"]
    ensure(
        not doc["failures"] and doc["lessons"] == 20 and len(segments) == 240, "mission incompleteness"
    )
    for i, row in enumerate(segments):
        ensure((row["seed"], row["chunk"]) == (200 + i // 12, i % 12), "mission ordering")
        c = row["counts"]
        if i % 12:
            ensure(previous["last"] == row["first"], "broken persisted mission chain")
            ensure(
                row["tick"] - previous["tick"] == c["observations"] + c["survey_steps"] + c["walk_steps"],
                "mission clock",
            )
        ensure(
            row["ceiling"] == 1800 * (1 + 6 * (i % 12 + 1)) and len(row["worlds"]) == c["cycles"] == 6,
            "mission reservation",
        )
        ensure(
            c["valid_words"] + c.get("blocked", 0) == 6
            and c["routes"] == c["reached"] + c.get("depleted", 0),
            "outcome counts",
        )
        ensure(
            sum(c.get(k, 0) for k in ("sensor_correct", "sensor_wrong", "sensor_abstentions")) == 18,
            "sensor denominators",
        )
        totals.update(c)
        by_world.update(row["worlds"])
        previous = row
    same(dict(totals), doc["totals"], "mission totals")
    same(dict(by_world), doc["worlds"], "mission worlds")
    ensure(max(r["high"] for r in segments) == doc["max_record"] <= 262144, "mission record limit")
    return dict(segments=len(segments), cycles=totals["cycles"], reached=totals["reached"])


def check_mesh(path):
    original = read(path / "mesh.json")
    repeat = read(path / "mesh-repeat.json")
    proof = read(path / "mesh-formal.json")
    bound = mesh_eval.envelope()
    signatures = []
    for record in (original, repeat):
        ensure(
            record["source"] == mesh_eval.corpus.SHA
            and record["models"] == digest(DATA / "models.bin")
            and record["protocol"] == digest(ROOT / "research/MESH_PROTOCOL.md")
            and record["q"] == proof["q"] == str(bound.weighted)
            and record["c"] == proof["c"] == str(bound.reduced)
            and record["eps"] == mesh_eval.EPSILON
            and not record["physical_authority"]
            and not record["joules_measured"],
            "spatial evidence or assumptions",
        )
        ensure(len(record["people"]) == 10, "individual strokes")
        same(mesh_eval.total(record["people"]), record["totals"], "mesh recognition")
        ensure([row["side"] for row in record["grid"]] == list(mesh_eval.SIDES), "grid sizes")
        marks = []
        for row in record["grid"]:
            people = row["people"]
            ensure(len(people) == 10 and sum(s["events"] for s in people) == 776, "point inputs")
            ensure(row["flash"]["events"] == 8, "whole-grid refresh")
            same(mesh_eval.cost(people), row["points"], "sparse point costs")
            same(mesh_eval.cost([row["flash"]]), row["refresh"], "grid refresh costs")
            for sample in [*people, row["flash"]]:
                ensure(
                    sample["cells"] == row["side"] ** 2
                    and 0 <= sample["max_residual"] <= mesh_eval.EPSILON + 1e-12,
                    "spatial residual",
                )
                for r in sample["runs"]:
                    ensure(
                        0 < r["evaluations"] <= r["rounds"] * sample["cells"] and r["cpu_ns"] > 0,
                        "spatial update count",
                    )
                    marks.append([r[k] for k in ("values_sha256", "rounds", "writes", "evaluations")])
        signatures.append(marks)
    same(signatures[0], signatures[1], "repeated event state or work changed")
    same(original["people"], repeat["people"], "repeated stroke classification")


def verify_vision(path, raw=None):
    def report(name):
        return read(path / (name + ".json"))

    for split in ("train", "val"):
        scored = report("vision-" + split)
        vision_eval.audit(scored, split)
        if raw:
            for n in (1, 2):
                source = raw / "vision" / f"{split}-{n}"
                vision_eval.audit(scored, split, source)
                same(scored, read(source / "report.json"), "different replay")
    for rate in ("batch", "pace"):
        measured = report("vision-" + rate)
        ensure(measured["mode"] == rate, "different tracking schedule")
        source = raw / "vision" / "val-1" if raw else None
        same(measured["analysis"], vision_energy.audit(measured, source), "vision energy calculation")
        if raw:
            paired_meter.check_archive(raw / "energy" / f"vision-{rate}-1.json", measured)
    for n in (1, 2):
        gestures = report(f"gestures-{n}")
        reverse = report(f"retrace-{n}")
        base = raw / "vision" / f"gestures-{n}" if raw else None
        extra = raw / "vision" / f"return-{n}" if raw else None
        gesture_eval.audit_card(gestures, base)
        retrace_eval.check(reverse, gestures, base, extra)
        if raw:
            same(gestures, read(base / "report.json"), "changed gesture observations")
            same(reverse, read(extra / "report.json"), "changed second demonstrations")
    for item in ("observations", "motion", "frames", "input"):
        same(report("gestures-1")[item], report("gestures-2")[item], "different marker replay")
    same(report("retrace-1"), report("retrace-2"), "different retrace attempts")


def audit_seasons(path, raw, pilot):
    label = "-pilot" if pilot else ""
    for revised in (False, True):
        suffix = ("-raw" if revised else "") + label
        file = path / f"season{suffix}.json"
        document = read(file)
        stamp = read(path / f"season-rate{suffix}.json")
        phase = (
            ("pilot-02" if not revised else "raw-pilot-01")
            if pilot
            else ("raw-full-01" if revised else "full-01")
        )
        folder = raw / "workshop" / f"run-{phase}" if raw else None
        ensure(bool(document["clock"]), "no independent season clock")
        if revised:
            command = [
                sys.executable,
                str(Path(__file__).with_name("season_raw.py")),
                str(folder or "."),
                "--audit",
                str(file),
            ]
            if pilot:
                command.append("--pilot")
            if folder:
                command.append("--archived")
            subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        else:
            season_eval.audit(document, pilot, folder)
        season_rate.audit(stamp, document, folder)


def classroom(path, raw=None):
    def report(name):
        return read(path / (name + ".json"))

    store = raw / "grounded" if raw else None
    ensure(
        grounded_tables.compose(path)
        == (ROOT / "research/GROUNDED_TABLES.md").read_text(encoding="utf8"),
        "different classroom tables",
    )
    grounded_attributes.audit(
        report("grounded-attributes"), report("grounded-1"), store / "attributes" if store else None
    )
    if store:
        same(
            read(store / "attributes/report.json"),
            report("grounded-attributes"),
            "changed attribute replay",
        )
        grounded_source.archives(store / "source")
        ensure(
            make_scene_cards.make(store / "dev")
            == (ROOT / "src/tfcd/data/scene_cards.json").read_bytes(),
            "different offline classroom",
        )
    for suffix, mode in (("-dev", "dev"), ("", "full")):
        tag = "grounded" + suffix
        for trial in (1, 2):
            name = f"{tag}-{trial}"
            recorded = report(name)
            ensure(recorded["development"] is (mode == "dev"), "wrong evaluation population")
            grounded_eval.audit(
                recorded, trial == 2, store / mode if store else None, store / name if store else None
            )
            if store:
                same(read(store / name / "report.json"), recorded, "wrong grounded report")
            if mode == "full":
                for key, series in recorded["series"].items():
                    dev = report(f"grounded-dev-{trial}")["series"][key]
                    same(series["training"], dev["training"], "training changed after development")
                    same(series["groups"]["dev"], dev["groups"]["dev"], "development answers changed")
        grounded_eval.agree(report(tag + "-1"), report(tag + "-2"))
    for trial in (1, 2):
        active = report(f"scene-{trial}")
        memory = report(f"memory-scene-{trial}")
        cache = store / "dev" if store else None
        scene_inquiry.audit(active, cache, replay=trial == 1)
        memory_scene_eval.audit(
            memory, active, cache, raw / "scout/listen/pages-compact-1" if raw and trial == 1 else None
        )
        if store:
            same(active, read(store / f"scene-{trial}.json"), "different lesson report")
            same(memory, read(store / f"memory-scene-{trial}.json"), "different memory report")
        for key, series in active["series"].items():
            dev = report("grounded-dev-1")["series"][key]
            ensure(
                series["index"] == dev["index"]
                and series["count"] == dev["groups"]["dev"]["n"]
                and series["train"]
                == dev["training"]["learned"] + sum(dev["training"]["rejected"].values()),
                "different active input",
            )
    scene_inquiry.agree(report("scene-1"), report("scene-2"))
    same(report("memory-scene-1"), report("memory-scene-2"), "memory answers changed")
    for i in range(2):
        tag = f"detail-{i + 1}"
        trace = report(tag)
        source = (
            (store / "dev", raw / "scout/listen" / f"pages-compact-{i + 1}", raw / "doors/doors-full-1")
            if store and raw
            else None
        )
        detail_eval.audit(trace, i, report(f"memory-scene-{i + 1}"), report("doors-full-1"), source)
        if store:
            same(trace, read(store / (tag + ".json")), "wrong event recheck")
    detail_eval.compare(report("detail-1"), report("detail-2"))
    ensure(
        detail_tables.compose(path) == (ROOT / "research/DETAIL_TABLES.md").read_text(encoding="utf8"),
        "different detail tables",
    )


def crosscheck(path, raw=None):
    def report(name):
        return read(path / (name + ".json"))

    check_mesh(path)
    ensure(
        receiver_tables.compose(path, "brief")
        == (ROOT / "research/BRIEF_ENERGY_TABLES.md").read_text(encoding="utf8"),
        "different brief energy tables",
    )
    ensure(
        receiver_tables.compose(path, "wire")
        == (ROOT / "research/EDGE_ENERGY_TABLES.md").read_text(encoding="utf8"),
        "different wire energy tables",
    )
    classroom(path, raw)
    for group in ("dev", "full"):
        checks = []
        for n in (1, 2):
            tag = f"reconfirm-{group}-{n}"
            doc = report(tag)
            ensure(doc["development"] == (group == "dev"), "wrong recheck sample")
            reconfirm_eval.audit(doc, raw / "reconfirm" / tag if raw else None, replay=n == 1)
            checks.append(doc)
        reconfirm_eval.agree(*checks)
    transferred = []
    for n in (1, 2):
        tag = f"reconfirm-transfer-{n}"
        doc = report(tag)
        source = None
        if raw:
            same(read(raw / "reconfirm" / (tag + ".json")), doc, "changed order transfer")
            source = (raw / "grounded/dev", raw / "scout/listen" / f"pages-compact-{n}")
        reconfirm_transfer.audit(doc, report(f"reconfirm-full-{n}"), report(f"detail-{n}"), roots=source)
        transferred.append(doc)
    reconfirm_transfer.agree(*transferred)
    ensure(
        reconfirm_tables.compose(path)
        == (ROOT / "research/RECONFIRM_TABLES.md").read_text(encoding="utf8"),
        "recheck tables changed",
    )
    for group in ("dev", "full"):
        predictions = []
        for n in (1, 2):
            tag = f"successor-{group}-{n}"
            doc = report(tag)
            ensure(doc["development"] == (group == "dev"), "wrong successor sample")
            successor_eval.audit(doc, raw / "successor" / tag if raw else None, replay=n == 1)
            predictions.append(doc)
        successor_eval.agree(*predictions)
    ensure(
        successor_tables.compose(path)
        == (ROOT / "research/SUCCESSOR_TABLES.md").read_text(encoding="utf8"),
        "successor tables changed",
    )
    for group in ("dev", "full"):
        scripts = []
        for n in (1, 2):
            tag = f"shift-{group}-{n}"
            doc = report(tag)
            ensure(doc["dev"] == (group == "dev"), "wrong change series")
            door_change.audit(doc, raw / "shift" / tag if raw else None, replay_all=n == 1)
            scripts.append(doc)
        door_change.agree(*scripts)
    ensure(
        door_change_tables.compose(path)
        == (ROOT / "research/DOOR_CHANGE_TABLES.md").read_text(encoding="utf8"),
        "temporal transfer tables changed",
    )
    for group in ("dev", "full"):
        checks = []
        for n in (1, 2):
            tag = f"doors-{group}-{n}"
            doc = report(tag)
            ensure(doc["dev"] == (group == "dev"), "wrong room group")
            door_eval.audit(doc, raw / "doors" / tag if raw else None, replay_all=n == 1)
            checks.append(doc)
        door_eval.agree(*checks)
    ensure(
        door_tables.compose(path) == (ROOT / "research/DOORS_TABLES.md").read_text(encoding="utf8"),
        "room tables changed",
    )
    for mode in brief_energy.PLANS:
        tag = f"brief-{mode}-1"
        observed = report(tag)
        ensure(observed["mode"] == mode, "wrong compact receiver")
        same(
            observed["analysis"],
            brief_energy.audit(
                observed,
                raw / "scout" / "listen" / "input" if raw else None,
                raw / "energy" / tag if raw else None,
            ),
            "different compact receiver energy",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"{tag}.json", observed)
    for mode, run in [(m, 1) for m in wire_energy.PLANS] + [("seconds", 2), ("frames", 2)]:
        tag = f"wire-{mode}-{run}"
        observed = report(tag)
        ensure(observed["mode"] == mode, "wrong receiver comparison")
        same(
            observed["analysis"],
            wire_energy.audit(
                observed,
                raw / "scout" / "listen" / "input" if raw else None,
                raw / "energy" / tag if raw else None,
            ),
            "different receiver energy",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"{tag}.json", observed)
    for mode in dispatch_energy.PLANS:
        tag = f"dispatch-{mode}-1"
        observed = report(tag)
        ensure(observed["mode"] == mode, "wrong JSONL comparison")
        same(
            observed["analysis"],
            dispatch_energy.audit(observed, raw / "scout" / "listen" / "input" if raw else None),
            "different JSONL energy",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"{tag}.json", observed)
    for mode in order_energy.PLANS:
        tag = f"order-{mode}-1"
        observed = report(tag)
        ensure(observed["mode"] == mode, "wrong JSONL comparison")
        same(
            observed["analysis"],
            order_energy.audit(observed, raw / "scout" / "listen" / "input" if raw else None),
            "different JSONL energy",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"{tag}.json", observed)
    for mode in pacing_energy.PLANS:
        tag = f"pacing-{mode}-1"
        observed = report(tag)
        ensure(observed["mode"] == mode, "wrong receiver comparison")
        same(
            observed["analysis"],
            pacing_energy.audit(
                observed,
                raw / "scout" / "listen" / "input" if raw else None,
                raw / "energy" / tag if raw else None,
            ),
            "different receiver energy",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"{tag}.json", observed)
    for mode in decimal_energy.PLANS:
        tag = f"decimal-{mode}-1"
        observed = report(tag)
        ensure(observed["mode"] == mode, "wrong JSONL comparison")
        same(
            observed["analysis"],
            decimal_energy.audit(observed, raw / "scout" / "listen" / "input" if raw else None),
            "different JSONL energy",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"{tag}.json", observed)
    for mode in agent_energy.PLANS:
        tag = f"agent-{mode}-1"
        observed = report(tag)
        ensure(observed["mode"] == mode, "wrong receiver comparison")
        same(
            observed["analysis"],
            agent_energy.audit(
                observed,
                raw / "scout" / "listen" / "input" if raw else None,
                raw / "energy" / tag if raw else None,
            ),
            "different receiver energy",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"{tag}.json", observed)
    location = raw / "scout" / "listen" if raw else None
    ensure(
        onboard_tables.compose(path) == (ROOT / "research/ONBOARD_TABLES.md").read_text(encoding="utf8"),
        "different onboard timing or prediction results",
    )
    targets = {}
    for mode in onboard_m4.MODES:
        for n in (1, 2):
            tag = f"onboard-{mode}-{n}"
            result = report(tag)
            ensure(result["mode"] == mode, "wrong board variant")
            onboard_m4.audit(result, location / tag if location else None)
            if n == 1:
                targets[mode] = result
            else:
                onboard_m4.agree(targets[mode], result)
    onboard_m4.agree(targets["normal"], targets["probe"])
    quiet = report("onboard-quiet")
    onboard_quiet.audit(
        quiet,
        targets["normal"],
        report("brief-clock-quick"),
        location / "input" if location else None,
        location / "onboard-quiet" if location else None,
    )
    for stage in ("pilot", "quick"):
        tag = "onboard-clock-" + stage
        doc = report(tag)
        onboard_clock.audit(
            doc,
            stage,
            targets["probe"],
            report("brief-clock-" + ("pilot" if stage == "pilot" else "quick")),
            location / "input" if location else None,
            location / tag if location else None,
            location / "pages-compact-1" if location else None,
        )
        if stage != "pilot":
            onboard_quiet.agree(quiet, doc)
    ensure(
        serial_tables.compose(path) == (ROOT / "research/SERIAL_TABLES.md").read_text(encoding="utf8"),
        "different serial timing tables",
    )
    for n in ("1", "2"):
        serial_m4.audit(report("serial-m4-" + n), location / ("serial-m4-" + n) if location else None)
    serial_m4.agree(report("serial-m4-1"), report("serial-m4-2"))
    for stage in ("pilot", "quick"):
        tag = "serial-clock-" + stage
        serial_clock.audit(
            report(tag),
            stage,
            report("serial-m4-1"),
            report("brief-clock-" + ("pilot" if stage == "pilot" else "quick")),
            location / "input" if location else None,
            location / tag if location else None,
            location / "pages-compact-1" if location else None,
        )
    ensure(
        edge_clock_tables.compose(path, "brief")
        == (ROOT / "research/BRIEF_CLOCK_TABLES.md").read_text(encoding="utf8"),
        "different printed brief timing tables",
    )
    for stage in ("pilot", "quick", "adapter"):
        tag = "brief-clock-" + stage
        brief_clock.audit(
            report(tag),
            stage,
            report("pages-compact-1"),
            location / "input" if location else None,
            location / tag if location else None,
            location / "pages-compact-1" if location else None,
        )
        if stage in ("adapter", "full"):
            brief_clock.agree(report("brief-clock-quick"), report(tag))
    ensure(
        edge_clock_tables.compose(path)
        == (ROOT / "research/EDGE_CLOCK_TABLES.md").read_text(encoding="utf8"),
        "different printed timing tables",
    )
    for stage in ("pilot", "quick"):
        tag = "edge-clock-" + stage
        edge_clock_audit.audit(
            report(tag),
            stage,
            report("pages-compact-1"),
            location / "input" if location else None,
            location / tag if location else None,
            location / "pages-compact-1" if location else None,
        )
    for n in ("1", "2"):
        edge_m4.audit(report("edge-m4-" + n), location / ("edge-m4-" + n) if location else None)
    same(report("edge-m4-1"), report("edge-m4-2"), "M4 builds differ")
    for n in ("1", "2"):
        edge_eval.audit(
            report("edge-" + n),
            report("timing-live"),
            location / "input" if location else None,
            location / ("edge-" + n) if location else None,
            location / "timing-live" if location else None,
        )
    same(report("edge-1"), report("edge-2"), "different sensor-side packet streams")
    for method in ("compact", "deflate"):
        prefix = "pages-" + method + "-"
        for n in ("1", "2"):
            image = report(prefix + n)
            ensure(image["method"] == method, "wrong page method")
            pages_eval.audit(
                image,
                report("timing-live"),
                report("chronicle"),
                location / "input" if location else None,
                location / (prefix + n) if location else None,
                location / "timing-live" if location else None,
                replay_full=bool(location and n == "1"),
            )
        same(report(prefix + "1"), report(prefix + "2"), "different page replays")
    if location:
        ensure(
            listen_example.extract(location / "input" / "m1.xz")
            == (Path(__file__).resolve().parents[1] / "src/tfcd/data/listen.bin").read_bytes(),
            "different packaged input",
        )
    for n in ("1", "2"):
        timing_eval.audit(
            report("timing-" + n),
            location / "input" if location else None,
            location / ("timing-" + n) if location else None,
            replay=bool(location and n == "1"),
        )
    same(report("timing-1"), report("timing-2"), "non-reproducible duration estimates")
    timing_stream.audit(
        report("timing-live"),
        report("timing-1"),
        report("agent"),
        location / "input" if location else None,
        location / "timing-live" if location else None,
        location / "agent" if location else None,
    )
    for trial in ("1", "2"):
        selective_eval.audit(
            report("selective-" + trial),
            location / ("selective-" + trial) if location else None,
            location / "input" if location and trial == "1" else None,
        )
    same(report("selective-1"), report("selective-2"), "different budgeted schedules")
    for trial in ("1", "2"):
        joint_eval.audit(
            report("joint-" + trial),
            report("selective-1"),
            location / ("joint-" + trial) if location else None,
            location / "input" if location else None,
            independent=bool(location and trial == "1"),
        )
    same(report("joint-1"), report("joint-2"), "different joint observations")
    for trial in ("1", "2"):
        circuit_eval.audit(
            report("circuit-" + trial),
            location / ("circuit-" + trial) if location else None,
            location / "joint-1" if location else None,
            independent=bool(location and trial == "1"),
        )
    same(report("circuit-1"), report("circuit-2"), "different causal controls")
    for trial in ("1", "2"):
        crossing_eval.audit(
            report("crossing-" + trial),
            location / ("crossing-" + trial) if location else None,
            independent=bool(location and trial == "1"),
        )
    same(report("crossing-1"), report("crossing-2"), "different multi-step proposals")
    agent_replay.audit(
        report("agent"),
        location / "input" if location else None,
        location / "agent" if location else None,
        location / "chronicle" / "sync" if location else None,
    )
    same(
        [p["sync"] for p in report("agent")["parts"]],
        [p["after"] for p in report("chronicle")["modes"]["sync"]["parts"]],
        "changed synchronous prefix",
    )
    attend_eval.audit(
        report("attend-1"),
        report("selective-1"),
        location / "input" if location else None,
        location / "attend-1" if location else None,
    )
    chronicle_eval.audit(
        report("chronicle"),
        raw / "scout" / "listen" / "input" if raw else None,
        raw / "scout" / "listen" / "chronicle" if raw else None,
    )
    verify_vision(path, raw)
    for mode in ("batch", "pace"):
        orders = report("orders-" + mode)
        electricity = report("orders-energy-" + mode)
        ensure(electricity["mode"] == mode, "wrong production speed")
        course_energy.audit(orders, raw / "workshop" / ("orders-" + mode) if raw else None)
        same(
            electricity["analysis"],
            course_energy.analyse(electricity, orders),
            "different production measurement",
        )
        if raw:
            paired_meter.check_archive(raw / "energy" / f"orders-{mode}-1.json", electricity)
    for family, implementation, origin in (
        ("glimpse", glimpse_energy, "glimpse-1"),
        ("cutoff", cutoff_energy, "listen/input"),
    ):
        for mode in implementation.PLANS:
            electricity = report(f"{family}-energy-{mode}")
            ensure(electricity["mode"] == mode, "unexpected timing")
            values = implementation.audit(electricity, raw / "scout" / origin if raw else None)
            same(values, electricity["analysis"], "changed motion measurements")
            if raw:
                paired_meter.check_archive(raw / "energy" / f"{family}-{mode}-1.json", electricity)
    for trial in ("dev", "1", "2"):
        scout_eval.audit(
            report("scout-" + trial),
            raw / "scout" / trial if raw else None,
            development=trial == "dev",
            replay=trial == "1",
        )
    same(report("scout-1"), report("scout-2"), "different cross-device motion trials")
    for trial in ("1", "2"):
        name = "support-" + trial
        support_eval.audit(
            report(name),
            report("scout-dev"),
            report("scout-" + trial),
            raw / "scout" / name if raw else None,
            replay=trial == "1",
        )
    same(report("support-1"), report("support-2"), "different motion withholding decisions")
    for trial in ("1", "2"):
        name = "attention-" + trial
        attention_eval.audit(
            report(name),
            report("scout-dev"),
            report("scout-" + trial),
            raw / "scout" / name if raw else None,
            replay=trial == "1",
        )
    same(report("attention-1"), report("attention-2"), "different active memory histories")
    for trial in ("1", "2"):
        name = "diary-" + trial
        diary_eval.audit(report(name), raw / "scout" / name if raw else None)
    same(report("diary-1"), report("diary-2"), "different diary histories after reopening")
    for trial in ("1", "2"):
        name = "rhythm-" + trial
        rhythm_eval.audit(
            report(name),
            report("scout-dev"),
            report("scout-" + trial),
            raw / "scout" / name if raw else None,
            full=trial == "1",
        )
    same(report("rhythm-1"), report("rhythm-2"), "different predictions of activity changes")
    for trial in ("1", "2"):
        name = "blend-" + trial
        origin = "rhythm-" + trial
        blend_eval.audit(
            report(name),
            report(origin),
            raw / "scout" / name if raw else None,
            raw / "scout" / origin if raw else None,
            replay=trial == "1",
        )
    same(report("blend-1"), report("blend-2"), "different probabilities or compressed events")
    for trial in ("1", "2"):
        source = "analogy-" + trial
        name = "rest-" + trial
        analogy_eval.audit(report(source), raw / "scout" / source if raw else None, replay=trial == "1")
        rest_eval.audit(
            report(name), report(source), raw / "scout" / name if raw else None, replay=trial == "1"
        )
    same(report("analogy-1"), report("analogy-2"), "different cross-domain probabilities")
    same(report("rest-1"), report("rest-2"), "different wake decisions")
    for trial in ("1", "2"):
        name = "motifs-" + trial
        motifs_eval.audit(
            report(name),
            report("analogy-" + trial),
            raw / "scout" / name if raw else None,
            replay=trial == "1",
        )
    same(report("motifs-1"), report("motifs-2"), "different discovered relations")
    for trial in ("1", "2"):
        name = "play-" + trial
        play_eval.audit(
            report(name),
            report("motifs-" + trial),
            raw / "scout" / name if raw else None,
            replay=trial == "1",
        )
    same(report("play-1"), report("play-2"), "exploration outcomes differ")
    for trial in ("1", "2"):
        name = "life-" + trial
        life_eval.audit(
            report(name),
            report("motifs-" + trial),
            report("rest-" + trial),
            raw / "scout" / name if raw else None,
            replay=trial == "1",
        )
    same(report("life-1"), report("life-2"), "lifetime outcomes differ")
    for trial in ("1", "2"):
        name = "syntax-" + trial
        scan_eval.audit(
            report(name),
            raw / "language" / name if raw else None,
            raw / "language" / "scan.zip" if raw else None,
            replay=trial == "1",
        )
    same(report("syntax-1"), report("syntax-2"), "different induced language")
    for trial in ("1", "2"):
        name = "revision-" + trial
        syntax_revision.audit(
            report(name),
            report("syntax-" + trial),
            raw / "language" / name if raw else None,
            raw / "language" / ("syntax-" + trial) if raw else None,
            raw / "language" / "scan.zip" if raw else None,
            replay=trial == "1",
        )
    same(report("revision-1"), report("revision-2"), "different syntax revisions")
    for trial in ("1", "2", "3", "4"):
        name = "utter-" + trial
        folder = raw / "language" / name if raw else None
        if trial in ("1", "2"):
            utter_replay.historic(report(name), folder)
        else:
            utter_replay.audit(report(name), folder, replay=trial == "3")
    same(report("utter-3"), report("utter-4"), "different replay of recorded exploration")
    for trial in ("1", "2"):
        name = "recollection-" + trial
        recollection_eval.audit(
            report(name),
            report("utter-3"),
            raw / "language" / name if raw else None,
            raw / "language" / "utter-3" if raw else None,
            replay=trial == "1",
        )
    same(report("recollection-1"), report("recollection-2"), "different questions or routes")
    for trial in ("1", "2"):
        name = "relay-" + trial
        relay_eval.audit(
            report(name),
            report("recollection-1"),
            raw / "language" / name if raw else None,
            raw / "language" / "recollection-1" if raw else None,
            replay=trial == "1",
        )
    same(report("relay-1"), report("relay-2"), "inconsistent transfer")
    for trial in ("1", "2"):
        name = "spotcheck-" + trial
        spotcheck_eval.audit(
            report(name),
            report("relay-1"),
            raw / "language" / name if raw else None,
            raw / "language" / "relay-1" if raw else None,
            replay=trial == "1",
        )
    same(report("spotcheck-1"), report("spotcheck-2"), "different samples or checks")
    spot_history.audit(
        report("spot-history"), report("spotcheck-1"), raw / "language" / "spotcheck-1" if raw else None
    )
    for stage in ("pilot", "first"):
        listen_audit.audit(
            report("listen-" + stage),
            stage,
            raw / "scout" / "listen" if raw else None,
            report("listen-first") if stage == "rest" else None,
        )
        if stage != "pilot":
            listen_delays.audit(
                report("listen-delays-" + stage),
                report("listen-" + stage),
                raw / "scout" / "listen" / stage if raw else None,
            )
    for trial in ("1", "2"):
        intake_recovery.audit(
            report("intake-recovery-" + trial),
            raw / "scout" / "listen" / ("intake-" + trial) if raw else None,
            replay=bool(raw and trial == "1"),
        )
    same(
        report("intake-recovery-1")["results"],
        report("intake-recovery-2")["results"],
        "different restart prefixes",
    )
    intake_pressure.audit(
        report("intake-pressure"),
        report("intake-recovery-1"),
        raw / "scout" / "listen" / "pressure" if raw else None,
    )
    intake_pair_audit.audit(
        report("intake-pair-pilot"),
        True,
        None,
        raw / "scout" / "listen" if raw else None,
    )
    intake_pair_audit.audit(
        report("intake-pair"),
        False,
        report("listen-first"),
        raw / "scout" / "listen" if raw else None,
    )
    for tag, module in (("patterns", pattern_eval), ("pat-review", pattern_review_eval)):
        for trial in ("1", "2"):
            name = f"{tag}-{trial}"
            rhythm = f"rhythm-{trial}"
            module.audit(
                report(name),
                report(rhythm),
                raw / "scout" / name if raw else None,
                raw / "scout" / rhythm if raw else None,
                verify=trial == "1",
            )
            same(report(name)["questions"], report("patterns-1")["questions"], "changed order samples")
        same(report(tag + "-1"), report(tag + "-2"), "different answers about order")
    for trial in ("1", "2"):
        name = "roam-" + trial
        roam_eval.audit(report(name), raw / "scout" / name if raw else None, verify=trial == "1")
    same(report("roam-1"), report("roam-2"), "different path or simulator evidence")
    for stamp in ("pilot", "1", "2"):
        name = "observer-" + stamp
        observer_recovery.audit(report(name), stamp == "pilot", raw / "scout" / name if raw else None)
    for field in ("sources", "states", "opened", "requests", "lessons"):
        same(report("observer-1")[field], report("observer-2")[field], "recovery outcome changed")
    for label in ("short", "long"):
        flow_audit.audit(
            report("flow-" + label),
            report("scout-1"),
            label == "short",
            raw / "scout" / ("flow-" + label) if raw else None,
            raw / "scout" / "1" if raw else None,
        )
    for trial in ("1", "2"):
        name = "glimpse-" + trial
        glimpse_eval.audit(
            report(name),
            report("scout-" + trial),
            raw / "scout" / name if raw else None,
            replay=trial == "1",
        )
    same(report("glimpse-1"), report("glimpse-2"), "different early-motion decisions")
    for duration in ("short", "long"):
        motion_audit.audit(
            report("motion-" + duration),
            report("scout-1"),
            duration == "short",
            raw / "scout" / ("realtime-" + duration) if raw else None,
            raw / "scout" / "1" if raw else None,
        )
    for key in ("logical", "paced"):
        age_eval.audit(report("age-" + key), key == "paced", raw / "age" / key if raw else None)
    for group in ("pilot", "founders", "har", "fast", "slow"):
        capture = report("wake-" + group)
        wake_eval.audit(capture, group, raw / "wake" / group if raw else None)
        if group in wake_energy.MODES:
            meter = report("wake-energy-" + group)
            same(meter["analysis"], wake_energy.audit(meter, capture), "different wake measurement")
            if raw:
                paired_meter.check_archive(raw / "energy" / f"wake-{group}-1.json", meter)
    history_eval.check(report("history"), report("wake-har"), raw / "wake" / "history" if raw else None)
    for n in (1, 2):
        recipe_eval.audit(report(f"recipes-{n}"), raw / "workshop" / f"learn-{n}" if raw else None)
        run = report(f"course-{n}")
        ensure(run["run"] == n, "course run ID")
        course_eval.audit(run, raw / "workshop" / f"course-{n}" if raw else None)
        witness_eval.audit(report(f"witness-{n}"), raw / "workshop" / f"witness-{n}" if raw else None)
    same(report("witness-1"), report("witness-2"), "different verification answers")
    audit_seasons(path, raw, True)
    audit_seasons(path, raw, False)
    same(report("recipes-1"), report("recipes-2"), "different analogy trials")
    trial = report("habitat")
    habitat_eval.audit(trial)
    same(habitat_energy.make_manifest(trial), report("habitat-input"), "different metering inputs")
    rejected_clock.check(report("habitat-rejected"))
    if raw:
        same(rejected_clock.examine(raw / "energy"), report("habitat-rejected"), "changed failed trial")
    for rate in ("batch", "pace"):
        metered = report("habitat-" + rate)
        ensure(metered["mode"] == rate, "habitat schedule")
        same(metered["analysis"], habitat_energy.audit(metered), "invalid habitat energy calculation")
        if raw:
            paired_meter.check_archive(raw / "energy" / f"habitat-{rate}-2.json", metered)
    same(trial, report("habitat-repeat"), "changed fixed foraging trials")
    for n in (1, 2):
        journey = report(f"habitat-routes-{n}")
        folder = raw / "habitat" / f"routes-{n}" if raw else None
        if folder:
            same(journey, read(folder / "routes.json"), "changed route record")
        forage_eval.check(journey, folder)
    host_replay.check_all(path)
    for key in ("interview-first", "interview"):
        answers = report(key)
        ensure(
            answers["protocol"] == digest(ROOT / "research/INTERVIEW_PROTOCOL.md")
            and not answers["physical_authority"],
            "changed interview protocol",
        )
        if key == "interview":
            ensure(
                answers["sharing"] == digest(ROOT / "research/FACTORED_PROTOCOL.md"),
                "changed operator sharing protocol",
            )
        interview_eval.replay_questions(answers["rows"], explicit=key == "interview-first")
        same(interview_eval.summarize(answers["rows"]), answers["totals"], "interview totals")
    a = report("active")
    ensure(len(a["trials"]) == a["totals"]["trials"] == 180, "paired trials")
    for method in ("fixed", "adaptive", "survey"):
        same(
            {k: sum(r[method][k] for r in a["trials"]) for k in a["totals"][method]},
            a["totals"][method],
            "active totals",
        )
    routes = report("routes")
    ensure(len(routes["rows"]) == 60 and routes["cases"] == 60 * 25**3, "route count")
    for k in ("rejected_impossible", "legal_shortest", "wrong"):
        ensure(sum(r[k] for r in routes["rows"]) == routes[k], "route totals")
    ensure(
        max(i for r in routes["rows"] for i, n in enumerate(r["lengths"]) if n) <= 8,
        "insufficient goal reserve",
    )
    for name, expected in (("har", 2947), ("pocket", 7369)):
        data = report(name)
        counts = data["test"]["pocket"] if name == "pocket" else data
        matrix = counts["actual_by_predicted"]
        ensure(
            sum(map(sum, matrix)) == expected
            and sum(r[i] for i, r in enumerate(matrix)) == counts["correct"],
            "activity count",
        )
        ensure(
            digest(DATA / ("pocket.bin" if name == "pocket" else "activity.bin"))
            == data["weights_sha256"],
            "activity weights",
        )
    for name in ("words", "clips"):
        ensure(
            digest(DATA / (name + ".bin"))
            == report("grounding")["weights_sha256" if name == "words" else "clips_sha256"],
            "grounding file",
        )
    compute = report("compute")
    ensure(compute["matched"] and compute["joules"] is None, "invalid software timing result")
    for task in ("pocket", "dsads"):
        modes = compute["tasks"][task]["modes"]
        for suffix in ("", "_reduced"):
            same(
                modes["native" + suffix]["answers"],
                modes["numpy" + suffix]["answers"],
                "engine changed predictions",
            )
        for arm in modes.values():
            times = sorted(t["cpu_ns"] for t in arm["trials"])
            ensure(
                len(times) == 4 and times[0] > 0 and times[1] + times[2] == arm["median_cpu_ns"] * 2,
                "balanced timing series",
            )
    ensure(
        sum(v["n"] for v in compute["features"].values()) == 24508
        and all(row["maximum"] <= 1e-8 for row in compute["features"].values()),
        "feature comparison",
    )
    field = report("field")
    ensure(
        field["dataset"] == field_eval.SHA and field["demonstration"] == digest(DATA / "field.bin"),
        "field data",
    )
    expected = {(i, j) for i in range(1, 9) for j in field_eval.SEEDS}
    ensure(len(field["rows"]) == len(expected) * 4, "field count")
    for mode in field_eval.MODES:
        entries = [r for r in field["rows"] if r["mode"] == mode]
        ensure({(r["person"], r["seed"]) for r in entries} == expected, "field participant coverage")
        for r in entries:
            ensure(
                [s["lessons"] for s in r["stages"]]
                == [k * (30 if mode == "all" else 3) for k in field_eval.PHASES],
                "field budget",
            )
            for group in (r["same"], r["other"]):
                for k in field_eval.CHANNELS:
                    v = group[k]
                    ensure(
                        0 <= v["accepted"] <= v["answered"] <= v["n"] == 570
                        and v["accepted"] <= v["correct"] <= 570,
                        "field scores",
                    )
        same(field_eval.aggregate(entries), field["totals"][mode], "field summary")
    agreement = report("agreement")
    active = [r for r in field["rows"] if r["mode"] == "active"]
    ensure(
        agreement["dataset"] == field_eval.SHA and len(agreement["rows"]) == len(expected),
        "agreement data",
    )
    for a, b in zip(active, agreement["rows"], strict=True):
        for k in ("person", "seed", "questions"):
            same(a[k], b[k], "same active teacher")
        for key in ("same", "other"):
            ensure(b[key]["n"] == 570 and 0 <= b[key]["late"] <= 570, "agreement denominator")
            torso = a[key]["torso"]
            ensure(
                b[key]["torso"]["accepted"] == torso["accepted"]
                and b[key]["torso"]["wrong"] == torso["answered"] - torso["accepted"],
                "single site changed",
            )
    same(agree_eval.summary(agreement["rows"]), agreement["totals"], "agreement summary")
    stream = report("stream")
    ensure(
        stream["dataset"] == field_eval.SHA
        and stream["real_time"] is False
        and stream["seed"] == field_eval.SEEDS[0]
        and len(stream["rows"]) == 8,
        "stream scope",
    )
    for i, r in enumerate(stream["rows"], 1):
        earlier = next(t for t in agreement["rows"] if t["person"] == i and t["seed"] == stream["seed"])
        ensure(
            r["person"] == i
            and r["lessons"] == 57
            and r["resumed"] == 3
            and r["questions"] == earlier["questions"],
            "stream teacher",
        )
        same(r["answers"], earlier["same"]["two"], "stream votes")
        ensure(r["training"]["delayed"] == earlier["training"]["calls"], "stream feature calls")
    same(stream_eval.summary(stream["rows"]), stream["totals"], "stream summary")
    for setup in (False, True):
        report_name = "response-setup" if setup else "response"
        reaction = report(report_name)
        ensure(
            reaction["dataset"] == field_eval.SHA
            and reaction.get("allow_setup", False) is setup
            and reaction["real_time"] is False
            and reaction["physical_authority"] is False,
            "simulation only",
        )
        for a, b in zip(reaction["rows"], stream["rows"], strict=True):
            ensure(
                a["person"] == b["person"]
                and a["sensor"] == b["journal"]
                and a["questions"] == b["questions"],
                "response provenance",
            )
            ensure(
                0 < a["final_size"] <= 262144
                and (setup or all(not v.get("setup", 0) for v in a["events"])),
                "response budget",
            )
        same(response_eval.summary(reaction["rows"]), reaction["totals"], "response summary")
    continuous = report("continuous")
    ensure(
        continuous["protocol"] == digest(continuous_eval.PROTOCOL)
        and continuous["dataset"] == field_eval.SHA
        and continuous["real_time"] is False
        and continuous["physical_authority"] is False
        and [r["person"] for r in continuous["rows"]] == list(range(1, 9)),
        "continuous stream conditions",
    )
    for a, b in zip(continuous["rows"], reaction["rows"], strict=True):
        ensure(
            all(a[k] == b[k] for k in ("person", "sensor", "questions", "paths")),
            "changed continuous lessons",
        )
    same(continuous_eval.summarize(continuous["rows"]), continuous["totals"], "continuous summary")
    watch = report("watch")
    comparisons = report("compare")
    compare_eval.audit(comparisons)
    challenged = report("challenge")
    challenge_eval.audit(challenged, comparisons)
    same(challenged, report("challenge-repeat"), "challenge rerun mismatch")
    contrast = report("contrast")
    contrast_eval.audit(contrast, comparisons, challenged)
    same(contrast, report("contrast-repeat"), "contrast rerun mismatch")
    composed = report("invent")
    invent_eval.audit(composed, comparisons, contrast)
    same(composed, report("invent-repeat"), "different comparison programs")
    revisited = report("revisit")
    revisit_eval.audit(revisited, comparisons, contrast, composed)
    same(revisited, report("revisit-repeat"), "different dispute resolution")
    same(comparisons, report("compare-repeat"), "comparison rerun mismatch")
    first, again = report("pulse"), report("pulse-repeat")
    instruments = []
    for method in ("batch", "pace"):
        measure = report("pulse-" + method)
        ensure(measure["mode"] == method, "pulse energy schedule")
        same(pulse_energy.audit(measure, first), measure["analysis"], "invalid pulse energy calculations")
        instruments.append([measure["worker"][k] for k in ("library", "readings", "runner", "expected")])
    same(instruments[0], instruments[1], "different pulse measurement inputs")
    for attempt in (first, again):
        pulse_eval.audit(attempt, watch)
    for x, y in zip(first["rows"], again["rows"], strict=True):
        same(x["sensor"], y["sensor"], "different pulse memory")
        for seed, run in x["tests"].items():
            other = y["tests"][seed]
            for field in ("raw", "cost"):
                same(run[field], other[field], "different pulse votes or search cost")
            for mode, data in run["runs"].items():
                same(
                    [e[:2] for e in data["events"]],
                    [e[:2] for e in other["runs"][mode]["events"]],
                    "different pulse wake",
                )
    live_a, live_b = report("live"), report("live-repeat")
    for attempt in (live_a, live_b):
        live_eval.audit(attempt, first, watch)
    for name in live_eval.POLICIES:
        for a, b in zip(live_a["tests"][name]["rows"], live_b["tests"][name]["rows"], strict=True):
            for key in (
                "person",
                "sensor",
                "restarts",
                "selected",
                "online",
                "sizes",
                "words",
                "setup",
                "questions",
            ):
                same(a[key], b[key], "live learning differs across trials")
            for seed, trial in a["tests"].items():
                other = b["tests"][seed]
                for key in ("raw", "cost"):
                    same(trial[key], other[key], "live recognition differs across trials")
                same(
                    [e[:2] for e in trial["runs"][name]["events"]],
                    [e[:2] for e in other["runs"][name]["events"]],
                    "live onset differs across trials",
                )
    paced_eval.recheck(report("paced-pilot"), watch, pilot=True)
    paced_eval.recheck(report("paced"), watch, raw / "paced" if raw else None)
    pace_clock.audit(report("pace-clock"), report("paced"))
    if raw:
        same(report("paced"), read(raw / "paced" / "report.json"), "different paced report")
        same(
            pace_clock.examine(raw / "paced", report("paced")),
            report("pace-clock"),
            "different independent clocks",
        )
        pilot = raw / "provisional" / "pace-validation" / "retest"
        paced_eval.recheck(report("paced-pilot"), watch, pilot, pilot=True)
        same(read(pilot / "report.json"), report("paced-pilot"), "different pilot receipt")
    for pilot in (True, False):
        suffix = "-pilot" if pilot else ""
        data = report("staged" + suffix)
        stamp = report("staged-clock" + suffix)
        sub = "run-pilot01" if pilot else "run-full01"
        folder = raw / "staged" / sub if raw else None
        staged_eval.audit(data, watch, folder, pilot=pilot)
        staged_clock.check(data, stamp)
        if folder:
            same(data, read(folder / "report.json"), "changed staged data")
            same(staged_clock.examine(folder, data), stamp, "different staged clocks")
    chronological = report("natural")
    same(chronological, report("natural-repeat"), "chronological replay changed")
    if raw:
        same(chronological, read(raw / "natural" / "natural.json"), "changed chronological archive")
    natural_eval.audit(chronological, report("pam-quality"), raw / "natural" if raw else None)
    same(report("delta"), report("delta-repeat"), "changed incremental study")
    delta_eval.audit(report("delta"), report("pam-quality"), chronological)
    same(report("delta-input"), delta_energy.make_manifest(), "different measured tables")
    for kind in ("table", "stream"):
        item = report("delta-" + kind)
        ensure(item["mode"] == kind, "incorrect load")
        same(item["analysis"], delta_energy.analysis(item), "changed package energy")
        if raw:
            paired_meter.check_archive(raw / "energy" / f"delta-{kind}-1.json", item)
    sessions = [report("delta-stream")]
    for n in range(2, 5):
        session = report(f"delta-stream-{n}")
        if raw:
            paired_meter.check_archive(raw / "energy" / f"delta-stream-{n}.json", session)
        sessions.append(session)
    same(report("delta-series"), delta_repeat.summary(sessions), "unreported or changed stream trials")
    if raw:
        for n in (1, 2):
            base = raw / "delta" / f"run-{n}"
            same(report("delta"), read(base / "delta.json"), "changed delta receipts")
            for p in range(1, 10):
                for name in (*natural_eval.MODES, "cold", "transfer"):
                    rel = Path(str(p)) / name / "state"
                    same(digest(base / rel), digest(raw / "natural" / rel), "incremental memory changed")
    extra = report("optional")
    same(extra, report("optional-repeat"), "changed optional encounters")
    filtered = report("notices")
    same(filtered, report("notices-repeat"), "changed notification traces")
    notice_eval.audit(filtered, chronological, report("pam-quality"), extra, first, watch)
    new = report("discover")
    same(new, report("discover-repeat"), "different discovery sequence")
    discover_eval.audit(new, raw / "discover" / "run-1" if raw else None)
    inputs = [report("pam-quality"), chronological, extra, report("delta"), filtered]
    for name in ("familiar", "short"):
        check = report(name)
        same(check, report(name + "-repeat"), "different five-second result")
        familiar_eval.audit(check, *inputs)
        inputs.append(check)
    if raw:
        for n in (1, 2):
            root = raw / "discover" / f"run-{n}"
            same(new, read(root / "discover.json"), "changed held-out experiment")
            for person in range(1, 9):
                for fold in range(4):
                    base = root / str(person) / str(fold)
                    for kind in ("source", *discover_eval.METHODS):
                        table = new["people"][person - 1]["folds"][fold]
                        expected = table["start"]["initial"] if kind == "source" else table[kind]["final"]
                        same(
                            Record.decode((base / kind / "state").read_bytes()).digest,
                            expected,
                            "changed discovery memory",
                        )
            for name in ("familiar", "short"):
                root = raw / name / f"run-{n}"
                same(report(name), read(root / "familiar.json"), "changed familiar trial")
                for person in range(1, 10):
                    original = raw / "natural" / str(person) / "transfer_active" / "state"
                    same(
                        digest(root / str(person) / "state"),
                        digest(original),
                        "changed recognition memory",
                    )
    acoustic = report("acoustic")
    acoustic_eval.audit(acoustic)
    for prefix, verify in (("spoken", spoken_eval.audit), ("listen", listen_eval.audit)):
        original, repeated = report(prefix), report(prefix + "-repeat")
        for case in (original, repeated):
            verify(case, acoustic, report("interview"))
        same(original["totals"], repeated["totals"], "speech outcomes differ across trials")
    recall_eval.audit(report("recall"))
    second_eval.audit(report("second-look"), report("recall"))
    inquiry_eval.audit(report("inquiry"), report("second-look"))
    dormant_eval.audit(report("dormant"))
    wrist_quality.audit(report("wrist-quality"), report("dormant"))
    wrist_clock_eval.audit(report("wrist-clock"), report("dormant"))
    lineage_eval.audit(report("lineage"), report("dormant"))
    protected_eval.audit(report("protected"), report("lineage"), report("wrist-clock"))
    dynamics_eval.audit(report("dynamics"))
    trust_eval.audit(report("trust"))
    probe_eval.audit(report("probe-pilot"), pilot=True)
    probe_eval.audit(report("probe"))
    for name in ("duet-pilot", "duet"):
        run = report(name)
        ensure(run["pilot"] == (name == "duet-pilot"), "changed duet mode")
        duet_eval.audit(run, report("cues"))
    ensure(
        watch["protocol"] == digest(watch_eval.PROTOCOL)
        and watch["dataset"] == field_eval.SHA
        and watch["real_time"] is False
        and watch["physical_authority"] is False,
        "watch conditions",
    )
    for group, seed in zip(watch["groups"], watch_eval.SEEDS, strict=True):
        ensure(group["seed"] == seed, "changed schedule")
        for a, b in zip(group["rows"], continuous["rows"], strict=True):
            ensure(all(a[k] == b[k] for k in ("person", "paths", "sensor", "questions")), "watch lessons")
            if seed == watch_eval.SEEDS[0]:
                same(
                    a["runs"]["majority"]["codes"],
                    b["runs"]["majority"]["codes"],
                    "changed baseline votes",
                )
        same(
            continuous_eval.summarize(group["rows"], seed, watch_eval.MODES),
            group["totals"],
            "watch totals",
        )
    phrases = report("phrases")
    ensure([v["seed"] for v in phrases["rows"]] == list(range(200, 220)), "phrase seed coverage")
    for row in phrases["rows"]:
        ensure(
            len(row["lessons"]) == 5 and row["steps"] == sum(d["steps"] for d in row["lessons"]) == 11,
            "phrase teaching",
        )
        for k in phrases_eval.TARGETS:
            v = row[k]
            ensure(
                v["queries"] == v["valid"] + v["blocked"] == 1152
                and v["reached"] + v["abstained"] + v["wrong"] == 1152,
                "phrase totals",
            )
    same(phrases_eval.total(phrases["rows"]), phrases["totals"], "phrase aggregate")
    strokes = report("strokes")
    for tag, totals in strokes["totals"].items():
        same(
            {k: sum(r["scores"][tag][k] for r in strokes["people"].values()) for k in totals},
            totals,
            "stroke totals",
        )
    maps = report("atlas")
    for kind in ("paired", "altered", "symmetric"):
        group = maps[kind]
        ensure(len(group["rows"]) == 20 and group["totals"]["cases"] == 960, "blind denominator")
        for arm in ("active", "uniform"):
            values = group["coverage"][arm]
            same(
                {
                    k: sum(r[d].get(arm, {}).get(k, 0) for r in group["rows"] for d in ("left", "right"))
                    for k in values
                },
                values,
                "coverage",
            )
        for k in ("answered", "wrong", "ambiguous", "incompatible", "reached", "old_keys", "same_index"):
            ensure(
                group["totals"].get(k, 0) == sum(r.get("result", {}).get(k, 0) for r in group["rows"]),
                "transfer totals",
            )
    q = report("question")
    ensure(
        len(q["rows"]) * 48 + q["totals"]["incomplete"] == q["totals"]["cases"] == 960, "hint denominator"
    )
    ensure(
        all(
            g != asked and g != random
            for row in q["rows"]
            for g, asked, random, _, _ in row["demonstrations"]
        ),
        "direct target leaked",
    )
    for k, n in q["totals"].items():
        if k not in ("incomplete", "cases"):
            ensure(sum(row["counts"].get(k, 0) for row in q["rows"]) == n, "question totals")
    return dict(
        software_reports=len(list(path.glob("sw-*.json"))),
        indexed=len(list(path.glob("*.json"))),
        consistency=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--evidence", type=Path, default=ROOT / "research/evidence")
    p.add_argument(
        "--archive",
        type=Path,
        help="verify all retained diagnostic traces against their frozen outer receipts",
    )
    for flag in ("software", "hardware", "soak"):
        p.add_argument("--" + flag, type=Path, action="append", default=[])
    args = p.parse_args()
    fixture()
    programs()
    path = args.evidence
    verify_index(path)
    if args.archive:
        archive(path, args)
    summary = dict(
        missions=[mission(read(path / (name + ".json"))) for name in ("mission-initial", "mission")],
        experiments=crosscheck(path, args.archive.resolve(strict=True).parent if args.archive else None),
        recovery=recovery(read(path / "recovery.json")),
        long=long_replay(read(path / "long.json")),
        hardware_replayed=False,
        physical_measurements_performed=False,
    )
    for flag, checker in (
        ("software", check_software),
        ("hardware", check_hardware),
        ("soak", check_soak),
    ):
        result = [checker(loc.resolve(strict=True)) for loc in getattr(args, flag)]
        summary[flag] = result
    summary["hardware_replayed"] = bool(args.hardware)
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
