"""Give the two offline input formats the same intervention draws. Never installed as a command."""

from functools import partial
from unittest.mock import patch

from tfcd.agent import main
from tfcd.intervention import Interventions


def draws():
    return patch("tfcd.continuity.Interventions", partial(Interventions, randomize=False))


if __name__ == "__main__":
    with draws():
        raise SystemExit(main())
