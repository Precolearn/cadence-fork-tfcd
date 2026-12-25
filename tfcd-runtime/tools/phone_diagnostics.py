"""Descriptive only. Locate unsupported evidence and concentrated errors in verified phone runs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from check_validity import require, sha


def summarize(records, study):
    cells = defaultdict(Counter)
    for r in records:
        if r["world"] not in ("fixed", "reverse"):
            continue
        if study == "calibration" and r["start"] != "both":
            continue
        order = r.get("order", "ordered" if r["repeat"] == 32 else "shuffled")
        data = cells[(order, r["person"])]
        s = r["scoped"]
        if r["world"] == "reverse":
            a, b = r["changes"]
            few = sum(s["support"][a : a + 8]) < 3
            data.update(trials=1, few=few)
            for k, flags in (("scoped", s["flag"]), ("personal", r["warning"])):
                onset = not flags[a] and any(flags[a + 1 : a + 9])
                clear = bool(flags[b]) and not all(flags[b + 1 : b + 9])
                data[k + "_on"] += int(onset)
                data[k + "_off"] += int(clear)
                data[k + "_both"] += int(onset and clear)
                if k == "scoped":
                    data["few_missed"] += int(few and not onset)
            continue
        past = set(r["reported"][:16])
        data.update(one=len(past) == 1)
        for i in range(16, 88):
            y = r["truth"][i]
            data.update(
                n=1,
                unknown=y not in past,
                alarm=s["flag"][i],
                personal_alarm=r["warning"][i],
                alert_unknown=int(y not in past and s["flag"][i]),
                personal_error=r["history"][i] != y,
                known_error=y in past and r["history"][i] != y,
                shared_error=r["candidate"][i] != y,
                support=s["support"][i],
                joint_error=int(s["support"][i] and r["candidate"][i] != y),
            )
    for order in ("ordered", "shuffled"):
        people = {p: v for (o, p), v in cells.items() if o == order}
        require(set(people) == set(range(1630, 1651)), "incomplete phone cohort")
        count = 16 if study == "calibration" else (32 if order == "shuffled" else 1)
        require(
            all(d["trials"] == count and d["n"] == count * 72 for d in people.values()), "stream count"
        )
        yield order, people, {k: sum(v[k] for v in people.values()) for k in next(iter(people.values()))}


def main(folder, study):
    ledger = folder / "events.jsonl"
    result = json.loads((folder / (study + ".json")).read_bytes())
    require(sha(ledger) == result["trace"], "event fingerprint")
    with ledger.open() as f:
        for order, people, stats in summarize(map(json.loads, f), study):
            group = result["groups"][order if study == "handset" else order + "/both"]
            require(stats["alarm"] == group["fixed"]["events"]["alarm"], "alert count")
            print(order, json.dumps(stats, sort_keys=True))
            for p, v in sorted(people.items()):
                if v["alarm"] or v["support"] == 0:
                    print(p, json.dumps(v, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("study", choices=["handset", "calibration"])
    options = cli.parse_args()
    main(options.folder, options.study)
