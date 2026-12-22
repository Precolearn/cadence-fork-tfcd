"""Independent integer replay of single-second recognition and five-second support."""

from collections import deque

import numpy as np

from tfcd.trace import ensure

REASONS = ("warming", "silent", "ambiguous", "different", "distant", "supported")
FLOOR, CEILING = 230400, 3686400
PULSE = 294912


def descriptors(a):
    z = np.asarray(a, dtype=np.int64).reshape(-1, 5, 36)
    sums = z.sum(1)
    # Nearest integers, no half ties with denominator five.
    variation = np.rint(np.abs(5 * z - sums[:, None]).mean(1)).astype(np.int64)
    return np.hstack((sums, variation))


def squared(v, matrix):
    diff = v - matrix
    return np.einsum("ij,ij->i", diff, diff)


class Replay:
    def __init__(self, memory, *, short=False):
        self.short = short
        self.words = list(memory.clips)
        self.windows = deque(maxlen=5)
        self.labels = []
        radii = []
        frames = []
        for k, word in enumerate(self.words):
            values = memory.clips[word].astype(np.int64)
            frames.append(values)
            features = descriptors(values)
            self.labels.extend([k] * len(features))
            for v in features:
                if len(features) == 1:
                    estimate = FLOOR + 4 * int(sum(v[36:] ** 2))
                else:
                    estimate = 2 * int(np.sort(squared(v, features))[1])
                radii.append(max(FLOOR, min(CEILING, estimate)))
        self.radii = radii
        self.labels = np.asarray(self.labels, dtype=np.int64)
        self.frame_labels = np.repeat(self.labels, 5)
        self.bank = np.vstack(frames) if frames else np.empty((0, 36), np.int64)
        self.series = descriptors(self.bank)

    def nearest(self, v):
        if not len(self.bank):
            return None, 0
        d = squared(v, self.bank)
        i = int(d.argmin())
        first = int(d[i])
        k = self.frame_labels[i]
        alternatives = d[self.frame_labels != k]
        second = int(alternatives.min()) if len(alternatives) else 2147483647
        if first > PULSE or first == second or 5 * first > 4 * second:
            return None, 0
        return self.words[k], 2 if 5 * first <= 3 * second else 1

    def result(self, frames):
        primary, power = self.nearest(frames[-1])
        result = dict(
            primary=primary,
            raw_strength=power,
            seconds=len(frames),
            matched=None,
            nearest2=None,
            other2=None,
            radius2=None,
        )
        minimum = 2 if self.short else 5
        if len(frames) < minimum or primary is None:
            return dict(result, reason="warming" if len(frames) < minimum else "silent")
        if len(frames) == 5:
            z = descriptors(frames)[0]
        else:
            values = np.asarray(frames, dtype=np.float64)
            mean = values.mean(0)
            mad = np.abs(values - mean).mean(0)
            z = np.floor(5 * np.hstack([mean, mad]) + 0.5).astype(np.int64)
        d = squared(z, self.series)
        j = int(d.argmin())
        k = self.labels[j]
        best = int(d[j])
        rivals = d[self.labels != k]
        second = int(rivals.min()) if len(rivals) else None
        radius = self.radii[j]
        winner = self.words[k]
        reason = "supported"
        if best > radius:
            reason = "distant"
        if winner != primary:
            reason = "different"
        if second is not None and (best >= second or 5 * best > 3 * second):
            reason = "ambiguous"
        result.update(reason=reason, matched=winner, nearest2=best, other2=second, radius2=radius)
        return result

    def push(self, code):
        self.windows.append(code)
        return self.result(list(self.windows))

    def choose(self, candidates, older):
        current = descriptors(candidates)
        refs = np.vstack([*older, current])
        score = np.zeros(10, dtype=np.int64)
        for z in refs:
            ceiling = int(squared(z, self.series).min(initial=CEILING))
            score += ceiling - np.minimum(ceiling, squared(z, current))
        older.extend(current)
        return int(score.argmax()), score.tolist()


def compare(item, expected):
    keep = expected["reason"] == "supported"
    ensure(
        item["familiarity"] == expected
        and item["physical_authority"] is False
        and item["observed"] == (expected["primary"] if keep else None)
        and item["strength"] == (expected["raw_strength"] if keep else 0),
        "incorrect familiarity decision",
    )


def letter(answer, names):
    return bytes((names[answer["primary"]] + 1, answer["raw_strength"], REASONS.index(answer["reason"])))
