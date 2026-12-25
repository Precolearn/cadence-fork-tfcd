"""Offline controls for APPLICABILITY_PROTOCOL. No model sees the evaluator's labels or change points."""

from collections import deque

import numpy as np


class Neighbors:
    def __init__(self, limit):
        self.rows = deque(maxlen=limit)

    def predict(self, x):
        if not self.rows:
            return 0
        # Reverse insertion order + stable sort gives newer samples precedence on ties.
        points, bits = zip(*reversed(self.rows), strict=True)
        order = np.argsort(np.sum((points - x) ** 2, axis=1), kind="stable")[:5]
        votes = sum(bits[i] for i in order)
        return bits[min(order)] if votes * 2 == len(order) else int(votes * 2 > len(order))

    def learn(self, x, prediction, reward):
        self.rows.append((x.copy(), prediction ^ int(not reward)))


class Ridge:
    def __init__(self, size=5, decay=1.0):
        self.gram = np.eye(size)
        self.rhs = np.zeros(size)
        self.weights = np.zeros(size)
        self.decay = decay

    def predict(self, features):
        return int(features @ self.weights > 0)

    def fit(self, features, label):
        self.gram *= self.decay
        self.gram += np.outer(features, features)
        self.rhs *= self.decay
        self.rhs += features * (2 * label - 1)
        self.weights = np.linalg.solve(self.gram, self.rhs)


CROSS = np.triu_indices(4)


class Readout:
    def __init__(self, mode):
        if mode not in ("single", "forget", "quadratic", "polarity", "multi"):
            raise ValueError(mode)
        self.mode = mode
        self.models = [Ridge(15 if mode == "quadratic" else 5, 0.95 if mode == "forget" else 1.0)]
        self.context = 0
        self.recent = deque(maxlen=10)

    def features(self, x):
        if self.mode == "quadratic":
            return np.concatenate((x, x[CROSS[0]] * x[CROSS[1]], [1.0]))
        return np.append(x, 1.0)

    def predict(self, x):
        if self.mode == "polarity":
            return self.models[0].predict(self.features(x)) ^ self.context
        return self.models[self.context].predict(self.features(x))

    def _alternative(self):
        best, hits = self.context, 7
        for index, model in enumerate(self.models):
            if index == self.context:
                continue
            score = sum(model.predict(features) == y for features, y, _ in self.recent)
            if score > hits:
                best, hits = index, score
        if best == self.context and len(self.models) < 8:
            best = len(self.models)
            self.models.append(Ridge())
        return best

    def learn(self, x, prediction, reward):
        y = prediction ^ int(not reward)
        features = self.features(x)
        if self.mode in ("polarity", "multi"):
            self.recent.append((features, y, not reward))
            if len(self.recent) == 10 and sum(row[2] for row in self.recent) >= 7:
                chosen = self.context ^ 1 if self.mode == "polarity" else self._alternative()
                if chosen != self.context:
                    self.context = chosen
                    self.recent.clear()
        if self.mode == "polarity":
            self.models[0].fit(features, y ^ self.context)
        else:
            self.models[self.context].fit(features, y)
