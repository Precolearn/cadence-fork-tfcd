"""Pinned, non-executable fixture inputs and local native build identity."""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .certificates import Array
from .session import check_model
from .trace import ensure

HOME = Path(__file__).resolve().parent
DATA = HOME / "data"
BIN = HOME / "bin"
IMU_DIGEST = "c947dbf9fe90291dc746cc077336556086754100c4f69876a607c2dab0db1cbd"
SOURCES = {
    "models.bin": "db53e480a787f85967549644138b8b64351c8e64c005a4cd2fb42dedabf6d3d9",
    "inputs.bin": "82786acfb6c473a8249adc18c2b9f962e9600813d8a88c0fcd3876b65b07ca1e",
    "proofs.json": "eb94e5dbd29fb73edb9d59a705aebaa35da10872b319db5a511af78e7bccdcbf",
    "imu.npz": IMU_DIGEST,
    "isa.json": "e986af5352ef84ca8d4bf1f685419a10c2847f8d72b67257e2bb38caf94598b4",
    "affine.json": "8ead1bedcd772936b2b2ff8d8b3047b0477bc5d2d34eefddc507e17d2b54fcf7",
    "imu.json": "e54de98ae74a5c6ac769e199d5529bcf0e876b899b8d9402fb939e4b714fe4d9",
}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fixture() -> tuple[Array, Array, NDArray[np.uint64]]:
    for name, expected in SOURCES.items():
        ensure(digest(DATA / name) == expected, f"changed fixture {name}")
    models = np.fromfile(DATA / "models.bin", "<f8").reshape(20, 1346)
    raw = np.fromfile(DATA / "inputs.bin", "<f8").reshape(20, 3400)
    for model in models:
        check_model(model)
    return models, raw[:, :2720].reshape(20, 680, 4), raw[:, 2720:].view("<u8")


def programs() -> dict[str, str]:
    lines = (BIN / "native.sha256").read_text("ascii").splitlines()
    record = {line.split()[1]: line.split()[0] for line in lines}
    paths = [
        "bin/tfcd-probe",
        "bin/tfcd-replay",
        "bin/tfcd-soak",
        "libtfcd_s1.so",
        "libtfcd_ans.so",
        "libtfcd_signal.so",
        "bin/arch",
    ]
    ensure(set(record) == set(paths) and len(lines) == len(record), "invalid native manifest")
    for name in paths:
        ensure(digest(HOME / name) == record[name], f"changed binary {name}")
    ensure(
        (BIN / "arch").read_text("ascii").strip() == platform.machine(), "different build architecture"
    )
    if platform.machine() == "aarch64":
        flags = Path("/proc/cpuinfo").read_text("ascii")
        ensure("atomics" in flags and "asimd" in flags, "AArch64 LSE and Advanced SIMD required")
    return record


def write(path: Path, value: object) -> None:
    temp = path.with_suffix(path.suffix + ".new")
    with temp.open("x", encoding="utf8") as file:
        json.dump(value, file, default=str, sort_keys=True, allow_nan=False, ensure_ascii=False, indent=2)
        file.write("\n")
    temp.replace(path)
