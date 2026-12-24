from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime import DeployConfig, TfcdRuntime


def main() -> int:
    config = DeployConfig.load()
    runtime = TfcdRuntime(config)
    obs = np.array([[1.0, 0.0, 0.1, 0.1]])
    runtime.live(obs)
    for _ in range(10):
        runtime.live(obs, reward=1.0)
    lat = []
    for i in range(200):
        t0 = time.perf_counter()
        runtime.live(obs, reward=1.0 if i % 2 == 0 else 0.0)
        lat.append((time.perf_counter() - t0) * 1e3)
    arr = np.asarray(lat)
    probes = [
        np.array([[1.0, 0.0, 0.0, 0.0]]),
        np.array([[0.0, 1.0, 0.0, 0.0]]),
        np.array([[1.0, 0.0, 0.3, 0.0]]),
        np.array([[0.0, 1.0, 0.0, 0.3]]),
    ]
    runtime.fit_bath(probes)
    before = runtime.bath.z_anc.copy()
    runtime.bridge(np.array([[0.2, 0.8, 0.4, 0.1]]))
    drift = float(np.max(np.abs(runtime.bath.z_anc - before)))
    refused = False
    try:
        runtime.emit(0)
    except RuntimeError:
        refused = True
    report = {
        "deadline_ms": config.deadline_ms,
        "p50_ms": float(np.median(arr)),
        "p99_ms": float(np.quantile(arr, 0.99)),
        "p999_ms": float(np.quantile(arr, 0.999)),
        "max_ms": float(np.max(arr)),
        "deadline_violations": int(np.sum(arr > config.deadline_ms)),
        "anchor_drift": drift,
        "actuator_refused": refused,
        "memory_choice": runtime.brain.memory_choice,
    }
    out = ROOT / "receipts" / "healthcheck.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    ok = (
        report["deadline_violations"] == 0
        and report["p999_ms"] <= config.deadline_ms
        and report["anchor_drift"] == 0.0
        and report["actuator_refused"]
        and report["memory_choice"] is False
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
