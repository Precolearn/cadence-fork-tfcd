"""Read-only TFCD JSON Lines audit host. The local socket is opt-in."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
from pathlib import Path
from typing import Protocol

from .artifacts import fixture, programs
from .runtime import MODES, Record, Settings, stream

MAX_FRAME = 256 * 1024


def _object(pairs: list[tuple[str, object]]) -> Record:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("repeated JSON field")
    return result


def _invalid(token: str) -> None:
    raise ValueError(f"nonfinite value {token}")


def _encode(data: Record) -> bytes:
    return (json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n").encode("utf8")


class Input(Protocol):
    def readline(self, size: int, /) -> bytes: ...


class Output(Protocol):
    def write(self, data: bytes, /) -> object: ...
    def flush(self) -> None: ...


def serve(reader: Input, writer: Output, settings: Settings) -> int:
    """A truncated, ambiguous or invalid frame retires this session immediately."""
    try:
        run = stream(settings)
        while line := reader.readline(MAX_FRAME + 1):
            if len(line) > MAX_FRAME or not line.endswith(b"\n"):
                raise ValueError("oversized or incomplete frame")
            frame = json.loads(line.decode("utf8"), object_pairs_hook=_object, parse_constant=_invalid)
            if not isinstance(frame, dict):
                raise ValueError("object required")
            writer.write(_encode(run(frame)))
            writer.flush()
    except (OSError, ArithmeticError, ValueError, TypeError, RuntimeError, LookupError) as exc:
        writer.write(_encode({"physical_authority": False, "retired": True, "error": type(exc).__name__}))
        writer.flush()
        return 2
    return 0


def unix(path: Path, settings: Settings, *, once: bool = False) -> int:
    """Bind a fresh path in a private directory. Only one client can own the session."""
    parent = path.parent.stat()
    if not path.is_absolute() or parent.st_uid != os.geteuid() or parent.st_mode & 0o077:
        raise ValueError("use an absolute socket path inside an owned 0700 directory")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(path))
        identity = path.lstat()
        try:
            path.chmod(0o600)
            listener.listen(1)
            while True:
                connection, _ = listener.accept()
                with connection:
                    connection.settimeout(30)
                    try:
                        with connection.makefile("rwb") as file:
                            rc = serve(file, file, settings)
                    except OSError:
                        rc = 2
                if once:
                    return rc
        finally:
            if path.exists() and os.path.samestat(identity, path.lstat()):
                path.unlink()


def self_test() -> Record:
    models, samples, _ = fixture()
    status = programs()
    actor = stream(Settings())
    rows = [
        actor(
            {
                "x": x.tolist(),
                "last_reward": True if i else None,
                "release_ns": i * 1000000 + 1,
                "entered_ns": i * 1000000 + 2,
                "stamp_ns": i * 1000000 + 3,
            }
        )
        for i, x in enumerate(samples[0, :4])
    ]
    if not rows[0]["local"] or not rows[-1]["version"] or rows[-1]["local"]:
        raise RuntimeError("snapshot switch failed")
    sim = stream(Settings(mode="simulator"))({"x": [0.5] * 24})
    imu = stream(Settings(mode="imu"))({"g": [0, 0, 1], "stamp_ns": 1})
    move = stream(Settings(mode="motion"))(
        {"position": [0, 0], "velocity": [0, 0], "previous": [0, 0], "commands": [[1, 0], [0, 1]]}
    )
    return {
        "status": "OK",
        "physical_authority": False,
        "founders": len(models),
        "programs": status,
        "profiles": [sim["tier"], imu["confirmed"], move["steps"]],
        "snapshot_versions": [r["version"] for r in rows],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("stream", "self-test"), default="stream", nargs="?")
    parser.add_argument("--mode", choices=MODES, help="stream type, default motor")
    parser.add_argument("--config", type=Path, help="TOML stream configuration")
    parser.add_argument("--atlas", help="qualified external atlas directory for isa or vault")
    parser.add_argument("--socket", type=Path, help="opt into private local socket instead of stdio")
    parser.add_argument("--once", action="store_true", help="exit after one local socket session")
    args = parser.parse_args(argv)
    try:
        if args.command == "self-test":
            if any((args.mode, args.config, args.atlas, args.socket, args.once)):
                parser.error("self-test uses the packaged defaults")
            sys.stdout.buffer.write(_encode(self_test()))
            return 0
        settings = Settings.load(args.config, mode=args.mode, atlas=args.atlas)
        if args.socket:
            if settings.mode == "simulator":
                parser.error("intervention simulations require an explicit, uninterrupted stdio run")
            return unix(args.socket, settings, once=args.once)
        if args.once:
            parser.error("--once requires --socket")
        return serve(sys.stdin.buffer, sys.stdout.buffer, settings)
    except (OSError, ArithmeticError, ValueError, TypeError, RuntimeError, LookupError) as exc:
        print(f"TFCD offline. {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
