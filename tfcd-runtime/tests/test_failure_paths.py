"""A lost observation invalidates steering authority for the whole session."""

from __future__ import annotations

import json
import os
import subprocess

import numpy as np
import pytest

from tfcd import hardware
from tfcd.artifacts import BIN, DATA
from tfcd.energy import Limits
from tfcd.session import AuditSession


def _step(session, signals, tick):
    stamp = 1 + 10_000 * tick
    return session.observe(
        signals[tick % len(signals)],
        None if tick == 0 else True,
        release_ns=stamp,
        entered_ns=stamp,
        stamp_ns=stamp + 10,
    )


def test_stopped_teacher_latches_local_even_when_age_is_permitted(packed, signals):
    s = AuditSession(packed, tau_ns=100_000_000)
    for i in range(2):
        _step(s, signals, i)
    assert s.update() is not None
    for t in range(2, 4098):
        before = _step(s, signals, t)
        assert not before.local and not before.detached and before.version == 1
    lost = _step(s, signals, 4098)
    assert lost.local and lost.detached and lost.version == 0
    assert lost.source_ns is None and lost.action == np.frombuffer(lost.raw, "<u8")[10]
    with pytest.raises(RuntimeError, match="lost feedback"):
        s.update()
    # Directly exercise the old worker continuing to publish from its backlog.
    row = np.empty(8, dtype="<u8")
    assert (
        s._lib.tfcd_microstep(
            s._channel, s._teacher, s._model.ctypes.data, 1, s._length, 0, row.ctypes.data
        )
        == 1
    )
    assert s._lib.tfcd_submit(s._channel, s._teacher, 1) == 0
    later = _step(s, signals, 4099)
    assert later.local and later.detached and later.version == 0
    assert not _step(AuditSession(packed), signals, 0).detached


@pytest.mark.parametrize(("seal_tau", "seal_worker"), [(100, 1), (10, 0)])
def test_reject_changed_lease(packed, signals, seal_tau, seal_worker):
    s = AuditSession(packed, tau_ns=10)
    frame = np.empty(16, dtype="<u8")
    assert (
        s._lib.tfcd_begin(
            s._channel,
            s._actor,
            s._model.ctypes.data,
            signals[0].ctypes.data,
            0,
            s._length,
            1,
            1,
            2,
            10,
            1,
            frame.ctypes.data,
        )
        == 0
    )
    assert s._lib.tfcd_seal(s._actor, 2, seal_tau, seal_worker, frame.ctypes.data) == 7


@pytest.mark.parametrize("change", ["tau", "worker", "length", "clock"])
def test_reject_midstream_changes(packed, signals, change):
    s = AuditSession(packed, tau_ns=10)
    _step(s, signals, 0)
    frame = np.empty(16, dtype="<u8")
    rc = s._lib.tfcd_begin(
        s._channel,
        s._actor,
        s._model.ctypes.data,
        signals[1].ctypes.data,
        1,
        s._length - int(change == "length"),
        2,
        9 if change == "clock" else 12,
        1,
        11 if change == "tau" else 10,
        0 if change == "worker" else 1,
        frame.ctypes.data,
    )
    assert rc == (1 if change == "clock" else 9)


def test_native_failure_reports_code_and_preserves_prefix(tmp_path, packed):
    cpus = sorted(os.sched_getaffinity(0))
    values = np.fromfile(DATA / "inputs.bin", "<f8", count=3400)
    values[160:164] = np.nan
    packed.tofile(tmp_path / "one.bin")
    values.tofile(tmp_path / "bad.bin")
    result = subprocess.run(
        [
            BIN / "tfcd-probe",
            "one.bin",
            "bad.bin",
            "1",
            "680",
            str(cpus[0]),
            str((cpus[0] + 1) % 1024),
            "0",
            "0",
            "0",
            "10000",
            "8000000",
            "0",
        ],
        cwd=tmp_path,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 74
    assert b"native rejection op=begin rc=1 tick=40 completed=40" in result.stderr
    assert (tmp_path / "partial.bin").stat().st_size == 40 * 21 * 8
    assert not (tmp_path / "measured.tsv").exists()

    (tmp_path / "native.log").write_bytes(result.stderr)
    hardware._diagnose_partial(tmp_path, hardware.Run(10**6, 10**6, 8 * 10**6, 80, Limits()))
    receipt = json.loads((tmp_path / "withdrawal.json").read_bytes())
    assert receipt["frame_scope"] == "last completed frame" and receipt["index"] == 39
    assert receipt["rejections"] == [{"operation": "begin", "code": 1, "tick": 40, "completed": 40}]
