"""Bounded host-side procedure memory. No operands, results, prompts or executable plans.

The host supplies a structural key and a trace of symbolic operations it actually
verified. A hit is a proposal: authorization and verification belong to the current
request. The store does not train Cadence or estimate a semantic truth probability.
"""

import os
import re
import sqlite3
import stat
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

OPERATIONS = frozenset(
    "lookup price multiply sum shipping subtract verify save readback list read calculate "
    "compare web search write divide quantity exact broad budget total".split()
)
_KEY = re.compile(r"[a-z0-9_:+-]{1,96}")
MIN_RELIABILITY = 0.4


def _key(key: str) -> str:
    if type(key) is not str or not _KEY.fullmatch(key):
        raise ValueError("invalid procedural key")
    return key


def _recipe(recipe: tuple[str, ...]) -> tuple[str, ...]:
    if (
        type(recipe) is not tuple
        or not 1 <= len(recipe) <= 64
        or any(type(op) is not str or op not in OPERATIONS for op in recipe)
    ):
        raise ValueError("expected 1 to 64 symbolic operations")
    return recipe


class SkillStore:
    """One verified candidate per key in a trusted private workspace.

    Reliability is a smoothed success fraction multiplied by a freshness
    factor decreasing linearly from 1 to 0.5 over the TTL. A failed check
    suspends reuse regardless of past performance. Time advances only on tick.
    """

    def __init__(self, root: Path, *, capacity: int = 32, ttl: int = 96) -> None:
        if any(type(n) is not int or not 1 <= n < 2**63 for n in (capacity, ttl)):
            raise ValueError("expected positive integer bounds")
        self.path = Path(root) / "skills.sqlite3"
        self.capacity = capacity
        self.ttl = ttl

    def _check_files(self) -> None:
        # The host owns the parent. File tools may never name this directory.
        if not stat.S_ISDIR(self.path.parent.lstat().st_mode):
            raise ValueError("private root required")
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(fd)
        for suffix in ("", "-journal", "-wal", "-shm"):
            try:
                info = self.path.with_name(self.path.name + suffix).lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("unsafe skill store or sidecar")

    @contextmanager
    def _transaction(self, *, advance: bool = False) -> Iterator[sqlite3.Connection]:
        self._check_files()
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("PRAGMA trusted_schema=OFF")
            if db.execute("PRAGMA journal_mode=DELETE").fetchone()[0] != "delete":
                raise ValueError("skill store needs rollback journaling")
            # Serialize read/modify/write, including expiration and eviction.
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS skills ("
                "key TEXT NOT NULL UNIQUE, recipe TEXT NOT NULL, successes INTEGER NOT NULL, "
                "failures INTEGER NOT NULL, passed INTEGER NOT NULL, age INTEGER NOT NULL)"
            )
            if advance:
                db.execute("UPDATE skills SET age=age+1")
            db.execute("DELETE FROM skills WHERE age>=?", (self.ttl,))
            yield db

    def _rows(self, db: sqlite3.Connection) -> list[dict[str, Any]]:
        rows = []
        for key, ops, s, f, passed, age in db.execute(
            "SELECT key,recipe,successes,failures,passed,age FROM skills ORDER BY rowid"
        ):
            if (
                type(ops) is not str
                or len(ops) > 640
                or any(type(i) is not int for i in (s, f, passed, age))
                or s < 1
                or f < 0
                or passed not in (0, 1)
                or not 0 <= age < self.ttl
            ):
                raise ValueError("invalid skill record")
            reliability = (s + 1) / (s + f + 2) * (1 - age / (2 * self.ttl))
            rows.append(
                dict(
                    key=_key(key),
                    recipe=_recipe(tuple(ops.split(","))),
                    successes=s,
                    failures=f,
                    reliability=reliability,
                    active=bool(passed) and reliability >= MIN_RELIABILITY,
                    age=age,
                )
            )
        # Stable ties remove the least recently recorded candidate first.
        if len(rows) > self.capacity:
            rows.sort(key=lambda r: (r["active"], r["reliability"], -r["age"]))
            victims = rows[: -self.capacity]
            db.executemany("DELETE FROM skills WHERE key=?", [(r["key"],) for r in victims])
            rows = rows[-self.capacity :]
        return sorted(rows, key=lambda r: r["key"])

    def tick(self) -> None:
        """Advance exactly one interaction, even if no procedure is used."""
        with self._transaction(advance=True) as db:
            self._rows(db)

    def stats(self) -> list[dict[str, Any]]:
        with self._transaction() as db:
            return self._rows(db)

    def recall(self, key: str) -> tuple[str, ...] | None:
        _key(key)
        for row in self.stats():
            if row["key"] == key and row["active"]:
                return tuple(row["recipe"])
        return None

    def observe(self, key: str, recipe: tuple[str, ...], success: bool) -> None:
        """Only a verified use renews TTL. A replacement starts with fresh evidence."""
        _key(key)
        _recipe(recipe)
        if type(success) is not bool:
            raise ValueError("expected a witnessed boolean outcome")
        with self._transaction() as db:
            prior = next((row for row in self._rows(db) if row["key"] == key), None)
            same = prior is not None and prior["recipe"] == recipe
            if not success:
                if same:
                    db.execute(
                        "UPDATE skills SET failures=failures+1, passed=0 WHERE key=?", (key,)
                    )
                return
            successes, failures = 1, 0
            if prior and same:
                successes += prior["successes"]
                failures = prior["failures"]
            db.execute(
                "INSERT OR REPLACE INTO skills (key,recipe,successes,failures,passed,age)"
                " VALUES (?,?,?,?,1,0)",
                (key, ",".join(recipe), successes, failures),
            )
            self._rows(db)

    def clear(self) -> None:
        with self._transaction() as db:
            db.execute("DELETE FROM skills")
