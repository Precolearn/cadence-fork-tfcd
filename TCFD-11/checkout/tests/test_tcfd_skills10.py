"""Procedures retain observed outcomes across sessions, never arguments or answers."""

import sqlite3
import stat
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from benchmarks.tcfd.skills10 import SkillStore

KEY = "doc:qty+save"
PATH = ("lookup", "price", "multiply", "verify", "save", "readback")
OTHER = ("broad", *PATH)


def test_witnessed_use_survives_reopen_without_renewing_on_read(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    store.tick()
    store.observe(KEY, PATH, False)
    assert store.stats() == []
    store.observe(KEY, PATH, True)
    other = SkillStore(tmp_path)
    assert other.recall(KEY) == PATH
    first = other.stats()[0]
    assert first == dict(
        key=KEY, recipe=PATH, successes=1, failures=0, reliability=2 / 3, active=True, age=0
    )
    other.tick()
    assert store.recall(KEY) == PATH
    assert store.stats()[0]["age"] == 1
    assert store.stats()[0]["reliability"] < first["reliability"]
    other.observe(KEY, PATH, True)
    assert store.stats()[0]["reliability"] == 0.75
    assert store.stats()[0]["age"] == 0
    assert not stat.S_IMODE(store.path.stat().st_mode) & 0o077
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone() == ("delete",)
        assert db.execute("SELECT key, recipe FROM skills").fetchall() == [(KEY, ",".join(PATH))]
    assert list(tmp_path.iterdir()) == [store.path]
    other.clear()
    assert not store.stats()


def test_quarantine_recovery_and_replacement(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    for _ in range(5):
        store.observe(KEY, PATH, True)
    store.tick()
    store.observe(KEY, PATH, False)
    suspended = SkillStore(tmp_path).stats()[0]
    assert not suspended["active"] and suspended["reliability"] > 0.4
    assert suspended["age"] == 1
    assert store.recall(KEY) is None
    store.observe(KEY, PATH, True)
    assert store.recall(KEY) == PATH
    assert store.stats()[0]["failures"] == 1
    store.observe(KEY, PATH, False)
    store.observe(KEY, OTHER, True)
    # A delayed negative outcome for the abandoned path cannot ban the new one.
    store.observe(KEY, PATH, False)
    assert store.recall(KEY) == OTHER
    row = store.stats()[0]
    assert (row["successes"], row["failures"], row["age"]) == (1, 0, 0)


def test_negative_evidence_needs_fresh_successes(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    store.observe(KEY, PATH, True)
    for _ in range(5):
        store.observe(KEY, PATH, False)
    store.observe(KEY, PATH, True)
    assert store.stats()[0]["reliability"] < 0.4
    assert store.recall(KEY) is None
    store.observe(KEY, PATH, True)
    assert store.stats()[0]["reliability"] == 0.4
    assert store.recall(KEY) == PATH


def test_reliability_declines_before_hard_expiration(tmp_path: Path) -> None:
    store = SkillStore(tmp_path, ttl=10)
    store.observe(KEY, PATH, True)
    for _ in range(9):
        store.tick()
    assert store.stats()[0]["age"] == 9
    assert store.recall(KEY) is None
    assert SkillStore(tmp_path, ttl=10).stats() == store.stats()
    store.tick()
    assert store.stats() == []


def test_eviction_prefers_verified_use_over_age_alone(tmp_path: Path) -> None:
    store = SkillStore(tmp_path, capacity=2)
    for _ in range(3):
        store.observe("confirmed", PATH, True)
    store.tick()
    store.observe("rare", PATH, True)
    store.tick()
    store.observe("recent", PATH, True)
    assert [r["key"] for r in store.stats()] == ["confirmed", "recent"]
    store.observe("confirmed", PATH, False)
    store.observe("new", OTHER, True)
    assert [r["key"] for r in store.stats()] == ["new", "recent"]
    store.observe("another", PATH, True)
    assert [r["key"] for r in store.stats()] == ["another", "new"]


@pytest.mark.parametrize("bad", [0, -1, True, 0.2, 2**63])
def test_limits(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(ValueError):
        SkillStore(tmp_path, ttl=bad)
    with pytest.raises(ValueError):
        SkillStore(tmp_path, capacity=bad)


@pytest.mark.parametrize("key", ["", "a" * 97, "A", "a/b", "b\n", "a b", "a?", "商品"])
def test_key_validation(tmp_path: Path, key: str) -> None:
    store = SkillStore(tmp_path)
    with pytest.raises(ValueError):
        store.observe(key, PATH, True)
    with pytest.raises(ValueError):
        store.recall(key)
    assert not store.path.exists()


@pytest.mark.parametrize(
    "bad", [(), ("save",) * 65, ("answer",), ("price,save",), ("500",), ["save"], "lookup"]
)
def test_recipe_validation(tmp_path: Path, bad: Any) -> None:
    store = SkillStore(tmp_path)
    with pytest.raises(ValueError):
        store.observe(KEY, bad, True)
    assert not store.path.exists()


def test_reject_malformed_stored_op_then_clear(tmp_path: Path) -> None:
    store = SkillStore(tmp_path)
    store.observe(KEY, PATH, True)
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("UPDATE skills SET recipe='lookup,unsafe'")
    with pytest.raises(ValueError):
        store.recall(KEY)
    store.clear()
    assert not store.stats()


@pytest.mark.parametrize("suffix", ["", "-journal", "-wal", "-shm"])
def test_reject_linked_store_and_sidecars(tmp_path: Path, suffix: str) -> None:
    store = SkillStore(tmp_path)
    outside = tmp_path / "untouched.txt"
    outside.write_text("untouched")
    alias = tmp_path / (store.path.name + suffix)
    alias.symlink_to(outside)
    with pytest.raises(ValueError):
        store.observe(KEY, PATH, True)
    alias.unlink()
    alias.hardlink_to(outside)
    with pytest.raises(ValueError):
        store.observe(KEY, PATH, True)
    assert outside.read_text() == "untouched"


def test_two_sessions_preserve_all_outcomes(tmp_path: Path) -> None:
    def run(_: int) -> None:
        SkillStore(tmp_path).observe(KEY, PATH, True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run, range(12)))
    assert SkillStore(tmp_path).stats()[0]["successes"] == 12
