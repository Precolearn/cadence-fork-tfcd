"""Frozen intervention draws for comparison on public data, never a live option."""

from agent_offline import draws

from tfcd.brief_cli import main

if __name__ == "__main__":
    with draws():
        raise SystemExit(main())
