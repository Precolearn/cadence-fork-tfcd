"""Host-side, per-workspace procedural memory. No prompts, answer cache or executable plans."""

import sqlite3
import stat
from contextlib import closing
from pathlib import Path

# Keys encode only capabilities independently authorized by the current request.
RECIPES = ("exact", "broad", "web", "read", "list", "write")


class Experience:
    def __init__(self, root: Path):
        self.path = root / "experience.sqlite3"

    def _open(self):
        # The deployment owns this private parent. Model/file tools have no
        # permission to name the database, sidecars or parent directories.
        for suffix in ("", "-journal", "-shm", "-wal"):
            path = self.path.with_name(self.path.name + suffix)
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("invalid memory file")
        db = sqlite3.connect(self.path, timeout=2)
        try:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute(
                "CREATE TABLE IF NOT EXISTS routines("
                "family TEXT PRIMARY KEY, recipe TEXT, successes INTEGER)"
            )
        except sqlite3.Error:
            db.close()
            raise
        return db

    def recall(self, family):
        with closing(self._open()) as db:
            row = db.execute(
                "SELECT recipe FROM routines WHERE family=? AND successes>0", (family,)
            ).fetchone()
        return row[0] if row and row[0] in RECIPES else None

    def observe(self, family, recipe):
        """A failed verification evicts only the affected routine."""
        with closing(self._open()) as db, db:
            if recipe is None:
                db.execute("DELETE FROM routines WHERE family=?", (family,))
            elif recipe in RECIPES:
                db.execute(
                    "INSERT INTO routines VALUES (?, ?, 1) ON CONFLICT(family) DO UPDATE SET "
                    "recipe=excluded.recipe, successes=successes+1",
                    (family, recipe),
                )
            else:
                raise ValueError("unknown routine")

    def clear(self):
        with closing(self._open()) as db, db:
            db.execute("DELETE FROM routines")
