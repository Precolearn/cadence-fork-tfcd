"""Optional MiniGrid input adapter. Only the public reset/step output crosses this boundary."""

from __future__ import annotations

import hashlib
import re
from importlib.metadata import version

from tfcd.door_walk import walk

SITES = {
    "four": "BabyAI-OpenDoorsOrderN4-v0",
    "two": "BabyAI-OpenDoorsOrderN2-v0",
    "strict4": "BabyAI-OpenDoorsOrderN4Debug-v1",
    "strict2": "BabyAI-OpenDoorsOrderN2Debug-v1",
}


def packages():
    return {
        n: version(n)
        for n in (
            "minigrid",
            "gymnasium",
            "numpy",
            "pygame-ce",
            "cloudpickle",
            "Farama-Notifications",
            "typing_extensions",
        )
    }


def create(site):
    import gymnasium
    import minigrid

    if (minigrid.__version__, gymnasium.__version__) != ("3.3.0", "1.4.0"):
        raise ValueError("unexpected MiniGrid or Gymnasium release")
    return gymnasium.make(SITES[site])


class Alphabet:
    """Assign each word an unused opaque byte, independently of sensor IDs.

    All assignment is by first encounter. Cloning the encoder at the checkpoint
    prevents test names from influencing later training or other test episodes.
    """

    def __init__(self, recode=False):
        self.seen = {}
        self.recode = recode
        self.sensors = (3, 5, 1, 0, 2, 4) if recode else (1, 4, 0, 5, 3, 2)

    def encode(self, mission):
        words = tuple(re.findall(r"\w+|[^\w\s]", mission.lower()))
        codes = []
        for w in words:
            if w not in self.seen:
                n = len(self.seen)
                if n >= 128:
                    raise ValueError("token limit")
                self.seen[w] = (59 * n + 163) % 256 if self.recode else (37 * n + 7) % 256
            codes.append(self.seen[w])
        return tuple(codes)

    def copy(self):
        fork = Alphabet(self.recode)
        fork.seen = self.seen.copy()
        fork.sensors = self.sensors
        return fork

    def view(self, obs):
        image = obs["image"]
        if image.shape != (7, 7, 3) or image.dtype.name != "uint8":
            raise ValueError("unexpected local observation")
        cells = bytearray(49)
        v = image.tobytes(order="C")
        for i in range(49):
            k = v[3 * i]
            if k == 4 and v[3 * i + 2] in (0, 1):
                cells[i] = self.sensors[v[3 * i + 1]] + (3 if v[3 * i + 2] else 9)
            else:
                cells[i] = 0 if not k else 1 if k in (1, 3) else 2
        return bytes(cells)


def episode(env, seed, alphabet, lexicon, *, survey=False, literal=False, book=None, log=None):
    # All fields in the audit trace come from the permitted interface.
    obs, _ = env.reset(seed=seed)
    mission = obs["mission"]
    words = alphabet.encode(mission)
    first = alphabet.view(obs)
    trace = bytearray(first)

    def step(action):
        obs, reward, terminated, truncated, _ = env.step(action)
        if obs["mission"] != mission:
            raise ValueError("mission changed in the middle of a trial")
        view = alphabet.view(obs)
        paid = reward > 0
        done = bool(terminated or truncated)
        trace.extend((action, int(paid), int(done)))
        trace.extend(view)
        return view, paid, done

    trial = walk(
        words,
        first,
        step,
        lexicon,
        survey=survey,
        literal=literal,
        recall=None if book is None else book.get(words, ()),
    )
    if log is not None:
        log.extend(trace)
    return trial, mission, hashlib.sha256(trace).hexdigest()
