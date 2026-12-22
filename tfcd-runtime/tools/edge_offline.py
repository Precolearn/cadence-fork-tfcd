"""Deterministic intervention draws used only by the accelerated edge replay."""

from agent_offline import draws

from tfcd.lab import main

if __name__ == "__main__":
    with draws():
        raise SystemExit(main())
