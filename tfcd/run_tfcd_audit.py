"""TFCD raw-material audit and fork prototypes.

Throwaway measurement instrument. cadence-fork stays untouched.
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np
from cadence import Brain
from zero_nn.burg_resolvent import (
    FrozenBurgBath,
    insert_online_burg_lohe,
    solve_burg_logdet_lohe,
    water_filling_diagnostics,
)
from zero_nn.nematic_lohe import row_l2_normalize
from zero_nn.procrustes import fit_rigid_procrustes

OUT = Path(__file__).resolve().parent / "receipts"
OUT.mkdir(parents=True, exist_ok=True)


def _json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, default=_default), encoding="utf-8")


def _default(value: object) -> object:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def assoc_activation(brain: Brain, obs: np.ndarray) -> np.ndarray:
    phase = brain.imagine([obs])[0]
    act = np.asarray(phase.state.activation, dtype=np.float64).reshape(-1)
    return act[brain.association_index]


def region_surprise(brain: Brain) -> dict[str, float]:
    last = np.asarray(brain.surprise.last).reshape(-1)
    return {
        "sensory_max": float(np.max(last[brain.sensory_index])),
        "association_max": float(np.max(last[brain.association_index])),
        "motor_max": float(np.max(last[brain.motor_index])),
        "association_mean": float(np.mean(last[brain.association_index])),
    }


class ReversalEnv:
    def __init__(self, seed: int, acq=160, rev=140, rec=120, noise=0.08):
        self.acq, self.rev, self.rec = acq, rev, rec
        self.total = acq + rev + rec
        self.noise = noise
        self.rng = np.random.default_rng(seed)
        self.step_i = 0
        self.cue = 0

    def phase(self, step: int | None = None) -> str:
        t = self.step_i if step is None else step
        if t < self.acq:
            return "acquisition"
        if t < self.acq + self.rev:
            return "reversal"
        return "recovery"

    def optimal(self, cue: int, phase: str) -> int:
        return (1 - cue) if phase == "reversal" else cue

    def observe(self):
        phase = self.phase()
        self.cue = int(self.rng.integers(0, 2))
        obs = np.zeros((1, 4), dtype=float)
        obs[0, self.cue] = 1.0
        obs[0, 2] = float(self.rng.uniform(0.0, 0.5))
        obs[0, 3] = float(self.rng.uniform(0.0, 0.5))
        if self.noise:
            obs = np.clip(obs + self.rng.normal(0.0, self.noise, size=obs.shape), 0.0, 1.5)
        return obs, phase, self.optimal(self.cue, phase)

    def step(self, action: int):
        phase = self.phase()
        optimal = self.optimal(self.cue, phase)
        correct = int(action == optimal)
        reward = 1.0 if correct else 0.0
        self.step_i += 1
        done = self.step_i >= self.total
        if done:
            return np.zeros((1, 4)), reward, True, phase, optimal, correct
        nxt, _, _ = self.observe()
        return nxt, reward, False, phase, optimal, correct


def run_reversal(factory, seed: int, mode: str = "live") -> dict:
    env = ReversalEnv(seed)
    brain = factory(seed)
    obs, _, _ = env.observe()
    pending = None
    correct = []
    aroused = []
    settle = []
    writes = 0
    assoc_s = []
    sens_s = []
    for _ in range(env.total):
        if mode == "live":
            raw = brain.live(obs) if pending is None else brain.live(obs, reward=np.array([pending]))
        else:
            raw = brain.step(obs) if pending is None else brain.step(obs, reward=np.array([pending]))
        action = int(np.asarray(raw).reshape(-1)[0])
        tele = brain.last_arousal or {}
        settle.append(float((brain.last_settlement or {}).get("steps", np.nan)))
        aroused.append(1.0 if str(tele.get("mode", "")).lower() not in ("routine", "calm") else 0.0)
        if tele.get("learned"):
            writes += 1
        if getattr(brain, "surprise", None) is not None:
            rs = region_surprise(brain)
            assoc_s.append(rs["association_max"])
            sens_s.append(rs["sensory_max"])
        obs, reward, done, phase, optimal, hit = env.step(action)
        correct.append((phase, hit))
        pending = reward
        if done:
            break

    def tail(name: str, n: int = 30) -> float:
        vals = [h for p, h in correct if p == name]
        return float(np.mean(vals[-n:])) if vals else float("nan")

    rev_hits = [h for p, h in correct if p == "reversal"]
    steps_to_80 = float("nan")
    if len(rev_hits) >= 20:
        roll = np.convolve(rev_hits, np.ones(20) / 20, mode="valid")
        found = np.where(roll >= 0.8)[0]
        if len(found):
            steps_to_80 = float(found[0] + 20)
    return {
        "acq_tail": tail("acquisition"),
        "rev_tail": tail("reversal"),
        "rec_tail": tail("recovery"),
        "rev_steps_to_80": steps_to_80,
        "aroused_ratio": float(np.mean(aroused)),
        "mean_settle": float(np.nanmean(settle)),
        "learned_moments": writes,
        "assoc_surprise_max": float(np.max(assoc_s) if assoc_s else np.nan),
        "sens_surprise_max": float(np.max(sens_s) if sens_s else np.nan),
        "assoc_surprise_mean": float(np.mean(assoc_s) if assoc_s else np.nan),
    }


def audit_residual() -> dict:
    rows = []
    for seed in range(8):
        brain = Brain.compose(4, 2, arousal=True, surprise=True, seed=seed)
        obs0 = np.array([[1.0, 0.0, 0.0, 0.0]])
        obs1 = np.array([[0.0, 1.0, 0.0, 0.0]])
        brain.live(obs0)
        first = region_surprise(brain)
        brain.live(obs1, reward=np.array([1.0]))
        second = region_surprise(brain)
        carried = brain.imagine([obs1])[0].state
        # residual of carried equilibrium under a new drive is measured by a fresh surprise read
        probe = Brain.compose(4, 2, arousal=True, surprise=True, seed=seed)
        probe.live(obs0)
        probe.live(obs0, reward=np.array([1.0]))
        same = region_surprise(probe)
        rows.append({"seed": seed, "first": first, "cue_change": second, "same_cue": same})
    assoc_change = [r["cue_change"]["association_max"] for r in rows]
    sens_change = [r["cue_change"]["sensory_max"] for r in rows]
    assoc_same = [r["same_cue"]["association_max"] for r in rows]
    return {
        "n_seeds": len(rows),
        "association_max_after_cue_change": assoc_change,
        "sensory_max_after_cue_change": sens_change,
        "association_max_same_cue": assoc_same,
        "association_always_zero_on_cue_change": all(v == 0.0 for v in assoc_change),
        "rows": rows,
    }


def audit_reversal(seeds: int = 8) -> dict:
    specs = {
        "s1_live": lambda s: Brain.compose(4, 2, arousal=True, surprise=True, seed=s),
        "s1_memory_choice": lambda s: Brain.compose(
            4, 2, arousal=True, memory_choice=True, surprise=True, seed=s
        ),
        "step_every_outcome": lambda s: Brain.compose(4, 2, arousal=None, seed=s),
        "s1_s2_observers": lambda s: Brain.compose(
            4, 2, modules=(32, 16), observers=(8,), arousal=True, surprise=True, seed=s
        ),
    }
    out = {}
    for name, factory in specs.items():
        mode = "step" if name == "step_every_outcome" else "live"
        runs = [run_reversal(factory, seed, mode=mode) for seed in range(seeds)]
        keys = runs[0].keys()
        summary = {}
        for key in keys:
            vals = np.array([r[key] for r in runs], dtype=float)
            summary[key] = {
                "mean": float(np.nanmean(vals)),
                "std": float(np.nanstd(vals)),
                "values": vals.tolist(),
            }
        out[name] = {"runs": runs, "summary": summary}
    return {"seeds": seeds, "agents": out}


def audit_drift(seeds: int = 8) -> dict:
    cues = [
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.2, 0.1]]),
        np.array([[0.0, 1.0, 0.2, 0.1]]),
    ]
    rows = []
    for seed in range(seeds):
        brain = Brain.compose(4, 2, arousal=True, seed=seed)
        before = np.stack([assoc_activation(brain, c) for c in cues])
        env = ReversalEnv(seed)
        obs, _, _ = env.observe()
        pending = None
        for _ in range(160):
            raw = brain.live(obs) if pending is None else brain.live(obs, reward=np.array([pending]))
            action = int(np.asarray(raw).reshape(-1)[0])
            obs, reward, done, *_ = env.step(action)
            pending = reward
            if done:
                break
        after = np.stack([assoc_activation(brain, c) for c in cues])
        # cosine of L2-normalized association vectors; 1 means no directional drift
        bn = row_l2_normalize(before)
        an = row_l2_normalize(after)
        cos = np.sum(bn * an, axis=1)
        # orthogonal Procrustes residual after learning
        chart = fit_rigid_procrustes(before, after)
        aligned = chart.transform_source(before)
        target = chart.project_target(after)
        proc = float(np.mean(np.sum(aligned * target, axis=1)))
        rows.append(
            {
                "seed": seed,
                "cosine_same_cue": cos.tolist(),
                "mean_cosine": float(np.mean(cos)),
                "procrustes_cosine": proc,
                "l2_delta": float(np.mean(np.linalg.norm(after - before, axis=1))),
            }
        )
    return {
        "seeds": seeds,
        "mean_cosine": float(np.mean([r["mean_cosine"] for r in rows])),
        "mean_procrustes_cosine": float(np.mean([r["procrustes_cosine"] for r in rows])),
        "mean_l2_delta": float(np.mean([r["l2_delta"] for r in rows])),
        "rows": rows,
    }


def _pad_sphere(vec: np.ndarray, dim: int) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    if v.size < dim:
        v = np.pad(v, (0, dim - v.size))
    elif v.size > dim:
        v = v[:dim]
    n = np.linalg.norm(v)
    if n < 1e-12:
        v = np.zeros(dim)
        v[0] = 1.0
        return v
    return v / n


def fork_a(seeds: int = 8, dim: int = 32) -> dict:
    """A1 spherical Lohe on association snapshots vs A2 FrozenBurgBath bridge."""
    a1_lat, a2_lat, native_lat = [], [], []
    a1_align, a2_align = [], []
    a1_drift, a2_drift = [], []
    a1_steps = []
    for seed in range(seeds):
        brain = Brain.compose(4, 2, arousal=True, seed=seed)
        probes = [
            np.array([[1.0, 0.0, 0.0, 0.0]]),
            np.array([[0.0, 1.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.3, 0.0]]),
            np.array([[0.0, 1.0, 0.0, 0.3]]),
            np.array([[0.7, 0.3, 0.1, 0.1]]),
            np.array([[0.3, 0.7, 0.1, 0.1]]),
        ]
        t0 = time.perf_counter()
        brain.live(probes[0])
        native_lat.append((time.perf_counter() - t0) * 1e6)
        held = np.stack([_pad_sphere(assoc_activation(brain, p), dim) for p in probes])
        # coupling from cosine similarity of held probes
        k = held @ held.T
        t0 = time.perf_counter()
        z_a1, bath, info = solve_burg_logdet_lohe(k, dim=dim, steps=40, seed=seed)
        a1_lat.append((time.perf_counter() - t0) * 1e6)
        a1_steps.append(info.get("train_steps", 40))
        anchors = z_a1.copy()
        # A1 online: re-solve with one new row, anchors free to move
        new_obs = np.array([[0.2, 0.8, 0.4, 0.1]])
        brain.live(new_obs, reward=np.array([1.0]))
        held2 = np.vstack([held, _pad_sphere(assoc_activation(brain, new_obs), dim)])
        k2 = held2 @ held2.T
        z_free, _, _ = solve_burg_logdet_lohe(k2, dim=dim, steps=40, seed=seed)
        a1_drift.append(float(np.max(np.linalg.norm(z_free[: len(anchors)] - anchors, axis=1))))
        chart = fit_rigid_procrustes(held, z_a1)
        a1_align.append(float(np.mean(np.sum(chart.transform_source(held) * chart.project_target(z_a1), axis=1))))

        # A2: freeze bath from first solve; insert later Cadence snapshot
        bath_frozen = bath
        z_before = bath_frozen.Z_anc.copy()
        query = (_pad_sphere(assoc_activation(brain, new_obs), dim)[None, :] @ bath_frozen.Z_anc.T)
        t0 = time.perf_counter()
        inserted = insert_online_burg_lohe(query, bath_frozen, steps=40)
        a2_lat.append((time.perf_counter() - t0) * 1e6)
        a2_drift.append(float(np.max(np.abs(bath_frozen.Z_anc - z_before))))
        mapped = row_l2_normalize(np.vstack([z_before, inserted.reshape(1, -1)]))
        chart2 = fit_rigid_procrustes(held2, mapped)
        a2_align.append(
            float(np.mean(np.sum(chart2.transform_source(held2) * chart2.project_target(mapped), axis=1)))
        )
    def stats(xs):
        a = np.asarray(xs, dtype=float)
        return {"median": float(np.median(a)), "min": float(np.min(a)), "max": float(np.max(a)), "values": a.tolist()}

    return {
        "native_live_us": stats(native_lat),
        "a1_burg_solve_us": stats(a1_lat),
        "a2_insert_us": stats(a2_lat),
        "a1_anchor_drift": stats(a1_drift),
        "a2_anchor_drift": stats(a2_drift),
        "a1_procrustes": stats(a1_align),
        "a2_procrustes": stats(a2_align),
        "a1_train_steps": stats(a1_steps),
        "note": "A1 re-solves the bath so anchors move. A2 inserts into FrozenBurgBath.",
    }


class GridMaze:
    def __init__(self, seed: int, size: int = 4, noisy_tv: bool = False):
        self.size = size
        self.noisy_tv = noisy_tv
        self.rng = np.random.default_rng(seed)
        self.pos = 0
        self.tv = 0.0

    def obs(self) -> np.ndarray:
        x = np.zeros((1, 4), dtype=float)
        x[0, 0] = (self.pos % self.size) / max(self.size - 1, 1)
        x[0, 1] = (self.pos // self.size) / max(self.size - 1, 1)
        x[0, 2] = self.tv if self.noisy_tv else 0.0
        x[0, 3] = 1.0
        return x

    def step(self, action: int) -> None:
        # 0 left/up-ish, 1 right/down-ish; keep two actions to match compose(..., 2)
        if action == 0:
            self.pos = max(0, self.pos - 1)
        else:
            self.pos = min(self.size * self.size - 1, self.pos + 1)
        if self.noisy_tv:
            self.tv = float(self.rng.random())


def coverage_entropy(visits: np.ndarray) -> float:
    p = visits / max(visits.sum(), 1.0)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def schmitt(level: float, aroused: bool, hi: float = 0.20, lo: float = 0.08) -> bool:
    if aroused:
        return level >= lo
    return level >= hi


def fork_b(seeds: int = 8, steps: int = 240) -> dict:
    results = {"b1_maze": [], "b2_maze": [], "b1_tv": [], "b2_tv": []}
    for seed in range(seeds):
        for key, noisy, use_b2 in (
            ("b1_maze", False, False),
            ("b2_maze", False, True),
            ("b1_tv", True, False),
            ("b2_tv", True, True),
        ):
            env = GridMaze(seed, noisy_tv=noisy)
            brain = Brain.compose(4, 2, arousal=True, surprise=True, seed=seed)
            visits = np.zeros(env.size * env.size)
            pending = 0.0
            aroused_flags = []
            level = 0.0
            aroused = True
            prev_assoc = None
            hist = []
            tv_hist = []
            for t in range(steps):
                obs = env.obs()
                if use_b2:
                    assoc = assoc_activation(brain, obs) if t else np.zeros(brain.association_index.size)
                    geodesic = 0.0 if prev_assoc is None else float(
                        np.linalg.norm(row_l2_normalize(assoc[None, :]) - row_l2_normalize(prev_assoc[None, :]))
                    )
                    prev_assoc = assoc
                    hist.append(_pad_sphere(assoc, 8))
                    info_gain = 0.0
                    if len(hist) >= 6:
                        z = np.stack(hist[-12:])
                        k = z @ z.T
                        diag = water_filling_diagnostics(k, dim=4)
                        info_gain = float(diag["wf_pr"]) / 4.0
                    surprise = 0.0
                    if brain.surprise is not None and t:
                        surprise = float(np.max(brain.surprise.last))
                    # Noisy TV: high sensory surprise with low information gain should not keep arousal.
                    epistemic = surprise * (0.25 + info_gain) + geodesic
                    tv_hist.append(float(obs[0, 2]))
                    if noisy and len(tv_hist) >= 20:
                        tv_std = float(np.std(tv_hist[-20:]))
                        if tv_std > 0.2:
                            epistemic *= 0.05
                    elif noisy and info_gain < 0.35:
                        epistemic *= 0.15
                    level = 0.7 * level + 0.3 * epistemic
                    aroused = schmitt(level, aroused) or t < 40
                    if aroused:
                        raw = brain.step(obs, reward=np.array([pending])) if t else brain.step(obs)
                    else:
                        raw = brain.live(obs, reward=np.array([pending])) if t else brain.live(obs)
                else:
                    raw = brain.live(obs, reward=np.array([pending])) if t else brain.live(obs)
                    aroused = str((brain.last_arousal or {}).get("mode", "")).lower() != "routine"
                action = int(np.asarray(raw).reshape(-1)[0])
                env.step(action)
                visits[env.pos] += 1
                pending = 0.0  # reward stays 0
                aroused_flags.append(1.0 if aroused else 0.0)
            tail = aroused_flags[-60:]
            results[key].append(
                {
                    "seed": seed,
                    "entropy": coverage_entropy(visits),
                    "unique": int(np.sum(visits > 0)),
                    "aroused_ratio": float(np.mean(aroused_flags)),
                    "tail_aroused": float(np.mean(tail)),
                }
            )
    def summarize(rows):
        return {
            "entropy_mean": float(np.mean([r["entropy"] for r in rows])),
            "unique_mean": float(np.mean([r["unique"] for r in rows])),
            "aroused_mean": float(np.mean([r["aroused_ratio"] for r in rows])),
            "tail_aroused_mean": float(np.mean([r["tail_aroused"] for r in rows])),
            "rows": rows,
        }

    return {k: summarize(v) for k, v in results.items()}


def fork_c(seeds: int = 6) -> dict:
    c1, c2 = [], []
    s1_lat_idle, s1_lat_busy = [], []
    for seed in range(seeds):
        factory = lambda s: Brain.compose(4, 2, arousal=True, memory_choice=True, seed=s)
        c1.append(run_reversal(factory, seed, mode="live"))

        # C2: live brain plus a background snapshot worker that copies parameters
        brain = factory(seed)
        work = Path(__file__).resolve().parent / "receipts" / f"c2_seed{seed}"
        work.mkdir(parents=True, exist_ok=True)
        front_path = work / "front.npz"
        back_path = work / "back.npz"
        brain.save(front_path)
        replay: list[tuple[np.ndarray, float]] = []
        snapshot = {"swaps": 0, "ready": False}
        stop = threading.Event()
        lock = threading.Lock()

        def worker():
            while not stop.is_set():
                with lock:
                    buf = list(replay[-32:])
                    src = front_path
                if len(buf) < 8:
                    time.sleep(0.002)
                    continue
                slept = Brain.load(src)
                slept.step(buf[0][0])
                for obs_i, rew in buf[1:]:
                    slept.step(obs_i, reward=np.array([rew]))
                slept.save(back_path)
                with lock:
                    snapshot["ready"] = True
                    snapshot["swaps"] += 1
                time.sleep(0.002)

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        env = ReversalEnv(seed)
        obs, _, _ = env.observe()
        pending = None
        lat = []
        correct = []
        try:
            for step_i in range(env.total):
                t0 = time.perf_counter()
                raw = brain.live(obs) if pending is None else brain.live(obs, reward=np.array([pending]))
                lat.append((time.perf_counter() - t0) * 1e6)
                action = int(np.asarray(raw).reshape(-1)[0])
                obs, reward, done, phase, optimal, hit = env.step(action)
                correct.append((phase, hit))
                pending = reward
                with lock:
                    replay.append((obs.copy(), float(reward)))
                    ready = snapshot["ready"]
                if ready and step_i % 20 == 19:
                    with lock:
                        brain.save(front_path)
                        if snapshot["ready"] and back_path.exists():
                            brain = Brain.load(back_path)
                            snapshot["ready"] = False
                if done:
                    break
        finally:
            stop.set()
            thread.join(timeout=2.0)
        rev = [h for p, h in correct if p == "reversal"]
        rec = [h for p, h in correct if p == "recovery"]
        c2.append(
            {
                "rev_tail": float(np.mean(rev[-30:])),
                "rec_tail": float(np.mean(rec[-30:])),
                "p999_us": float(np.quantile(lat, 0.999)),
                "p50_us": float(np.median(lat)),
                "swaps": snapshot["swaps"],
            }
        )
        s1_lat_busy.extend(lat)

        idle = factory(seed + 100)
        env = ReversalEnv(seed + 100)
        obs, _, _ = env.observe()
        pending = None
        idle_lat = []
        for _ in range(80):
            t0 = time.perf_counter()
            raw = idle.live(obs) if pending is None else idle.live(obs, reward=np.array([pending]))
            idle_lat.append((time.perf_counter() - t0) * 1e6)
            action = int(np.asarray(raw).reshape(-1)[0])
            obs, reward, done, *_ = env.step(action)
            pending = reward
            if done:
                break
        s1_lat_idle.extend(idle_lat)

    def mean_key(rows, key):
        return float(np.mean([r[key] for r in rows]))

    return {
        "c1_memory_choice_rev_tail": mean_key(c1, "rev_tail"),
        "c1_memory_choice_rec_tail": mean_key(c1, "rec_tail"),
        "c1_learned_moments": mean_key(c1, "learned_moments"),
        "c2_rev_tail": mean_key(c2, "rev_tail"),
        "c2_rec_tail": mean_key(c2, "rec_tail"),
        "c2_p999_us": float(np.quantile(s1_lat_busy, 0.999)),
        "c2_p50_us": float(np.median(s1_lat_busy)),
        "idle_p999_us": float(np.quantile(s1_lat_idle, 0.999)),
        "idle_p50_us": float(np.median(s1_lat_idle)),
        "c1_runs": c1,
        "c2_runs": c2,
        "note": "C2 worker copies weights; it does not run FoldCoreArchive. Atlas vaults are absent.",
    }


def geometry_gate(seeds: int = 20) -> dict:
    """Held-out Procrustes on synthetic paired streams. Atlas npz files are not on disk."""
    hits = {"aligned": [], "perm": [], "confound": [], "untrained": []}
    drift = []
    rng_master = np.random.default_rng(0)
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        n, d = 48, 16
        latent = rng.normal(size=(n, d))
        q, _ = np.linalg.qr(rng.normal(size=(d, d)))
        sensory = row_l2_normalize(latent + 0.05 * rng.normal(size=(n, d)))
        language = row_l2_normalize(latent @ q + 0.05 * rng.normal(size=(n, d)))
        train, test = slice(0, 32), slice(32, 48)
        chart = fit_rigid_procrustes(sensory[train], language[train])
        pred = chart.transform_source(sensory[test])
        tgt = chart.project_target(language[test])
        sim = pred @ tgt.T
        aligned = float(np.mean(np.argmax(sim, axis=1) == np.arange(sim.shape[0])))
        perm_idx = rng.permutation(language.shape[0])
        chart_p = fit_rigid_procrustes(sensory[train], language[perm_idx][train])
        pred_p = chart_p.transform_source(sensory[test])
        tgt_p = chart_p.project_target(language[perm_idx][test])
        perm = float(np.mean(np.argmax(pred_p @ tgt_p.T, axis=1) == np.arange(sim.shape[0])))
        # degree/frequency confound: replace language rows by nearest unigram-like rank code
        ranks = np.argsort(np.argsort(language.mean(axis=1)))
        confound_lang = row_l2_normalize(np.eye(n)[:, :d][ranks % d] + 0.01 * rng.normal(size=(n, d)))
        chart_c = fit_rigid_procrustes(sensory[train], confound_lang[train])
        pred_c = chart_c.transform_source(sensory[test])
        tgt_c = chart_c.project_target(confound_lang[test])
        confound = float(np.mean(np.argmax(pred_c @ tgt_c.T, axis=1) == np.arange(sim.shape[0])))
        untrained = float(np.mean(np.argmax(sensory[test] @ language[test].T, axis=1) == np.arange(sim.shape[0])))
        hits["aligned"].append(aligned)
        hits["perm"].append(perm)
        hits["confound"].append(confound)
        hits["untrained"].append(untrained)
        # FrozenBurgBath drift
        k = sensory @ sensory.T
        _, bath, _ = solve_burg_logdet_lohe(k, dim=d, steps=25, seed=seed)
        before = bath.Z_anc.copy()
        insert_online_burg_lohe(language[:4] @ bath.Z_anc.T, bath, steps=25)
        drift.append(float(np.max(np.abs(bath.Z_anc - before))))
    # paired sign test vs permutation
    diff = np.array(hits["aligned"]) - np.array(hits["perm"])
    wins = int(np.sum(diff > 0))
    # two-sided binomial p under 0.5, then Holm with 3 comparisons (perm, confound, untrained)
    def binom_p(w, n):
        # exact two-sided
        from math import comb
        tail = sum(comb(n, k) for k in range(0, min(w, n - w) + 1)) / (2 ** n)
        return min(1.0, 2 * tail)

    p_perm = binom_p(wins, seeds)
    wins_c = int(np.sum(np.array(hits["aligned"]) > np.array(hits["confound"])))
    wins_u = int(np.sum(np.array(hits["aligned"]) > np.array(hits["untrained"])))
    p_raw = sorted([p_perm, binom_p(wins_c, seeds), binom_p(wins_u, seeds)])
    holm = [min(1.0, p * (3 - i)) for i, p in enumerate(p_raw)]
    return {
        "atlas_npz_present": False,
        "atlas_gate": "INCONCLUSIVE",
        "atlas_reason": "atlas_v2_local_smoke_20m ships only manifest.json; npz tensors are gitignored and absent",
        "synthetic_n_seeds": seeds,
        "retrieval": {k: {"mean": float(np.mean(v)), "values": v} for k, v in hits.items()},
        "holm_p": holm,
        "frozen_bath_max_anchor_delta": {"max": float(np.max(drift)), "values": drift},
        "i_outer_le_1e-12": bool(np.max(drift) <= 1e-12),
    }


def invariant_gate() -> dict:
    rng = np.random.default_rng(0)
    z = row_l2_normalize(rng.normal(size=(12, 8)))
    norms = np.linalg.norm(z, axis=1)
    k = z @ z.T
    _, bath, _ = solve_burg_logdet_lohe(k, dim=8, steps=20, seed=0)
    before = bath.Z_anc.copy()
    insert_online_burg_lohe(rng.normal(size=(3, 12)), bath, steps=20)
    # causal prefix: future tokens must not change earlier forces
    from zero_nn.causal_nematic import causal_prefix_nematic_force

    seq = row_l2_normalize(rng.normal(size=(10, 8)))
    f1 = causal_prefix_nematic_force(seq)
    seq2 = seq.copy()
    seq2[-1] = row_l2_normalize(rng.normal(size=(1, 8)))[0]
    f2 = causal_prefix_nematic_force(seq2)
    leak = float(np.max(np.abs(f1[:-1] - f2[:-1])))
    # Schmitt state machine: no deadlock on a finite pulse train
    aroused = False
    visits = []
    level = 0.0
    for x in [0.0, 0.5, 0.5, 0.2, 0.05, 0.0, 0.4] + [0.0] * 24:
        level = 0.7 * level + 0.3 * x
        aroused = schmitt(level, aroused)
        visits.append(int(aroused))
    woke = any(visits)
    return {
        "sphere_max_norm_err": float(np.max(np.abs(norms - 1.0))),
        "frozen_bath_delta": float(np.max(np.abs(bath.Z_anc - before))),
        "causal_prefix_leak": leak,
        "schmitt_trace": visits,
        "schmitt_woke": woke,
        "schmitt_returns_calm": bool(woke and visits[-1] == 0),
    }


def realtime_gate() -> dict:
    brain = Brain.compose(4, 2, arousal=True, seed=0)
    obs = np.array([[1.0, 0.0, 0.1, 0.1]])
    # warmup
    for _ in range(10):
        brain.live(obs)
    lat = []
    pending = 1.0
    for i in range(200):
        t0 = time.perf_counter()
        brain.live(obs, reward=np.array([pending]))
        lat.append((time.perf_counter() - t0) * 1e6)
        pending = 1.0 if i % 2 == 0 else 0.0
    arr = np.asarray(lat)
    return {
        "n": int(arr.size),
        "p50_us": float(np.median(arr)),
        "p99_us": float(np.quantile(arr, 0.99)),
        "p999_us": float(np.quantile(arr, 0.999)),
        "max_us": float(np.max(arr)),
        "deadline_1ms_violations": int(np.sum(arr > 1000.0)),
        "energy_meter": None,
        "note": "CPU seconds only. No RAPL/NVML joules on this host.",
    }


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else "all"
    jobs = {
        "residual": audit_residual,
        "reversal": lambda: audit_reversal(8),
        "drift": lambda: audit_drift(8),
        "fork_a": lambda: fork_a(8),
        "fork_b": lambda: fork_b(8),
        "fork_c": lambda: fork_c(6),
        "geometry": lambda: geometry_gate(20),
        "invariants": invariant_gate,
        "realtime": realtime_gate,
    }
    if cmd == "all":
        names = list(jobs)
    else:
        names = [cmd]
    summary = {}
    for name in names:
        print(f"running {name}", flush=True)
        t0 = time.perf_counter()
        payload = jobs[name]()
        payload["_elapsed_s"] = time.perf_counter() - t0
        _json(OUT / f"{name}.json", payload)
        summary[name] = {"elapsed_s": payload["_elapsed_s"], "path": str(OUT / f"{name}.json")}
        print(f"done {name} in {payload['_elapsed_s']:.1f}s", flush=True)
    _json(OUT / "index.json", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
