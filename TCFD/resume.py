"""Run in the matching Cadence checkout with PYTHONPATH=. python /path/to/resume.py."""

from pathlib import Path

import cadence as cd
from benchmarks.tcfd.life import Life, probe, sources, topology, world

here = Path(__file__).resolve().parent
path = here / "blocked.json"
ok, reason = cd.Receipt.verify(path, sources=sources())
if not ok:
    raise ValueError(reason)
reference = next(
    r for r in cd.Receipt.read(path).body["runs"] if r["seed"] == 0 and r["arm"] == "raw"
)
life = Life("raw", 0)
life.brain = cd.Brain.load(here / "raw-0-cycle4.npz", backend="cpu")
for i, (phase, batch) in enumerate(world(0, 96), 1):
    if i <= 4:
        continue
    result = life.cycle(batch)
    expected = reference["cycles"][i - 1]
    if result["actions"] != expected["actions"] or result["work"] != expected["work"]:
        raise ValueError(f"cycle {i} differs from the recorded run")
    print(i, phase, expected["hits"], "/", expected["trials"])
print(topology(life.brain), probe(life))
