"""Synthetic clock audit, including a real overrun and a delayed stdout reader in the fixture."""

import copy

import numpy as np
import pytest


def test_two_independent_clocks_and_corruption_checks(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import pace_clock
    import paced_eval

    from tfcd.artifacts import digest

    period = paced_eval.NORMAL
    rows = []
    host = ["START 0 1000000000", "1000000 1 starting 0"]
    offset = 10**9
    guest = []
    for person in range(1, 9):
        rec = dict(person=person)
        path = tmp_path / str(person)
        path.mkdir()
        for mode, n in pace_clock.COUNT.items():
            a = np.ones((n, 2), dtype="<u8")
            a[:, 0] *= 52
            a[:, 1] *= 254
            if person == 5 and mode == "test":
                a[700, 1] = period + 12
            file = path / (mode + ".bin")
            a.tofile(file)
            rec[mode] = dict(
                sha256=digest(file),
                timing=paced_eval.summary(a, period),
                max_rss_kib=1024,
                start_ns=offset,
                raw_ns=n * period,
            )
            previous = 0
            for done in [*range(1500, n, 1500), n]:
                current = a[previous:done, 1]
                elapsed = (done - 1) * period + 1000000
                value = f"{person} {mode} {done} {n} {elapsed} {int(max(current))} {int((current > period).sum())}"
                t = offset + elapsed + int(done == 1500) * 3127000
                guest.append(value)
                host.append(f"{t} {t // 1000000} {value}")
                previous = done
            offset += n * period + 10**8
        v = f"verified {person} done"
        guest.append(v)
        host.append(f"{offset - 100} {(offset - 100) // 1000000} {v}")
        rows.append(rec)
    host.append(f"{offset} {offset // 1000000} finished 0")
    host.append(f"END {offset} {offset // 1000000} 0")
    clock = tmp_path / "clock-windows.log"
    clock.write_text("\r\n".join(host))
    (tmp_path / "pace-day-01.log").write_text("\n".join(guest))
    doc = dict(rows=rows, totals=dict(raw_ns=1139000 * period))
    result = pace_clock.examine(tmp_path, doc)
    pace_clock.audit(result, doc)
    assert result["all_samples"]["finish"]["late"] == 1
    assert result["stages"]["test"]["entry"]["late"] == 0
    assert result["interval_delta_ns"] == [-3127000, 0]
    altered = copy.deepcopy(result)
    altered["per_stage"][2]["slowest_index"] = 80000
    with pytest.raises(ValueError):
        pace_clock.audit(altered, doc)
    for change in (host[:-1], host[:8] + host[9:], host[:8] + host[9:10] + host[8:]):
        clock.write_text("\n".join(change))
        with pytest.raises(ValueError):
            pace_clock.examine(tmp_path, doc)
