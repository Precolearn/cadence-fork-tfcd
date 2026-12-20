"""Crash, exhaustion and quota tests for the optional local simulator host."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from .reserved_revisit import LIMIT, exclusive, initialize, read_ceiling, reserve, run

DATA = Path(__file__).with_name("observations.jsonl").read_text()


class ReservationTests(TestCase):
    def setUp(self) -> None:
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name) / "account"
        initialize(self.root)

    def ceiling(self) -> int:
        with exclusive(self.root) as fd:
            return read_ceiling(fd)

    def test_crash_does_not_reuse_unreported_ordinals(self) -> None:
        child = subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path\nimport sys,os\n"
                "from examples.reserved_revisit import reserve\n"
                "with reserve(Path(sys.argv[1]), 768): os._exit(74)",
                str(self.root),
            ],
            cwd=Path(__file__).resolve().parents[1],
            timeout=30,
            check=False,
        )
        self.assertEqual(child.returncode, 74)
        with reserve(self.root, 2) as recovered:
            self.assertEqual(recovered, (768, 770))
        self.assertEqual(self.ceiling(), 770)

    def test_denies_reinitialize_and_parallel_use(self) -> None:
        with self.assertRaises(FileExistsError):
            initialize(self.root)
        with reserve(self.root, 23), self.assertRaises(BlockingIOError), reserve(self.root, 1):
            self.fail("overlapping owners")
        self.assertEqual(self.ceiling(), 23)

    def test_missing_account_and_malformed_state(self) -> None:
        with self.assertRaises(FileNotFoundError), reserve(self.root / "unknown", 3):
            self.fail("implicit initialization")
        state = self.root / "ceiling"
        data = bytearray(state.read_bytes())
        data[-1] ^= 1
        state.write_bytes(data)
        with self.assertRaises(ValueError), reserve(self.root, 7):
            self.fail("restored corrupt state")

    def test_pending_or_fsync_failure_releases_nothing(self) -> None:
        writer = io.StringIO()
        with patch("os.fsync", side_effect=OSError("storage unavailable")), self.assertRaises(OSError):
            run(self.root, 8, io.StringIO(DATA), writer)
        self.assertEqual(writer.getvalue(), "")
        with self.assertRaises(FileExistsError), reserve(self.root, 8):
            self.fail("reused interrupted write")

    def test_reservation_precedes_observations(self) -> None:
        writer = io.StringIO()
        with self.assertRaises(ValueError):
            run(self.root, 83, io.StringIO("[1,2]\n"), writer)
        self.assertEqual(self.ceiling(), 83)
        self.assertFalse(writer.getvalue())

    def test_floor_and_horizon(self) -> None:
        with self.assertRaises(ValueError), reserve(self.root, 2, floor=1):
            self.fail("rollback accepted")
        with reserve(self.root, LIMIT):
            pass
        with self.assertRaises(ValueError), reserve(self.root, 1):
            self.fail("ordinal wrapped")

    def test_symlink_and_permissions(self) -> None:
        link = self.root.parent / "alias"
        link.symlink_to(self.root)
        with self.assertRaises(OSError), reserve(link, 2):
            self.fail("followed symlink")
        self.root.chmod(0o755)
        with self.assertRaises(PermissionError), reserve(self.root, 2):
            self.fail("shared ledger")

    def test_stream_quota_across_restarts(self) -> None:
        used: list[bool] = []
        base = 0
        for limit in (32, 31, 95, 192, 223, 1, 97):
            output = io.StringIO()
            run(self.root, limit, io.StringIO(DATA * 8), output, isolate=True, floor=base)
            rows = [json.loads(s) for s in output.getvalue().splitlines()]
            self.assertEqual(len(rows), limit)
            for j, row in enumerate(rows):
                self.assertFalse(row["physical_authority"])
                self.assertEqual(row["reserved_through"], base + limit)
                self.assertTrue(base <= row["spent_pairs"] <= base + j + 1)
                used.append(row["tier"] == "MICRO")
                if base and j < 95:
                    self.assertFalse(used[-1])
                self.assertLessEqual(sum(used[-96:]), 2)
            base += limit
        self.assertEqual(self.ceiling(), base)
        self.assertTrue(any(used))
