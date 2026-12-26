"""Post-confirmation stress replay. Change only the switch criterion on the two failing panels."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

from fault_eval import demand, save
from live_context_eval import ROOT, train_data
from switch_confirm_eval import STARTS
from switch_range_eval import NOW, WIDTH, compile_drivers, family, group, store_blocks

from tfcd.artifacts import digest, fixture

DESIGN = ROOT / "research/SWITCH_OUTAGE_PROTOCOL.md"
PLAN = "03f2eb8c019141f13772a653c883e56f17d8ff07742fd42d7215f25249bae66a"
CONFIRM = ROOT / "research/evidence/switch-confirm.json"
RANGE = ROOT / "research/evidence/switch-range.json"
PARENT = "f09dd32b24a4f8ab8613e2eaacfc4d9b0e2dfe86ed7e1ff7788dc20c8b178a9d"
PREVIOUS = "44009b8a886edc9005d94c7003b3c1843d7e11797e6e1cc601c9712deb6106d1"
PHASE, PERSON, BAD, ITEM = 1, 17, 8, 621
CUTS = (160, 296, 416, 560)


def shifted():
    models, x, _ = fixture()
    y = x[:, :, :2].argmax(2).astype("<u8")
    y[:, 160:296] ^= 1
    y[:, 416:560] ^= 1
    return models, x, y


def generate(har, folder, workers):
    demand(
        1 <= workers <= 8
        and digest(CONFIRM) == PARENT
        and digest(RANGE) == PREVIOUS
        and digest(DESIGN) == PLAN,
        "scope",
    )
    confirmation = json.loads(CONFIRM.read_bytes())
    demand(digest(har) == confirmation["har"], "source")
    folder.mkdir()
    inputs = train_data(har)[0][:2]
    models, x, y = shifted()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        compile_drivers(root)
        raw = family(root / "deferred", models[PERSON], x, y, PHASE, PERSON)
        late = store_blocks(folder, "late", WIDTH, [raw])
        with ProcessPoolExecutor(max_workers=workers) as pool:
            tasks = [(root, inputs, s) for s in STARTS]
            now = store_blocks(folder, "now", NOW.size, pool.map(group, tasks))
    save(
        folder / "segments.json",
        dict(
            schema="tfcd.switch-outage-tape.v1",
            protocol=PLAN,
            parent=PARENT,
            previous=PREVIOUS,
            har=digest(har),
            now=now,
            late=late,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("har", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()
    generate(args.har, args.output, args.workers)
