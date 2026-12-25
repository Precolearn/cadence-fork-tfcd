"""Independent input replay for both validity splits using the two pinned accelerometer archives."""

import io
from zipfile import ZipFile

import har_eval
import numpy as np
import pocket_eval


def extract(x):
    axes = np.asarray(x, dtype=float)
    strength = np.sqrt((axes**2).sum(axis=2))
    return np.column_stack([axes.mean(axis=1), strength.std(axis=1)])


def fit(train, y, test, labels, people):
    """Solve penalized regression by augmenting the design, independently of normal equations."""
    mean, scale = train.mean(0), train.std(0)
    x = np.column_stack([(train - mean) / scale, np.ones(len(train))])
    keep = np.isin(y, (3, 4))
    design = np.vstack([x[keep], np.eye(5)[:4]])
    response = np.r_[y[keep] - 3, np.zeros(4)]
    weights = np.linalg.lstsq(design, response, rcond=None)[0]
    test = (test - mean) / scale
    predictions = (test @ weights[:4] + weights[4] >= 0.5).astype(int)
    result = {}
    for p in np.unique(people):
        mask = (people == p) & np.isin(labels, (3, 4))
        result[int(p)] = test[mask], labels[mask] - 3, predictions[mask]
    return result


def banks(har, motion, swapped):
    with ZipFile(har) as z, ZipFile(io.BytesIO(z.read("UCI HAR Dataset.zip"))) as data:
        tr, te = ("test", "train") if swapped else ("train", "test")
        train, y, _ = har_eval.load(data, tr)
        test, labels, _ = har_eval.load(data, te)
        with data.open(f"UCI HAR Dataset/{te}/subject_{te}.txt") as f:
            people = np.loadtxt(f, dtype=int)
    features = extract(train)
    reference = fit(features, y, extract(test), labels, people)
    mask = np.isin(y, (3, 4))
    original = ((features - features.mean(0)) / features.std(0))[mask], y[mask] - 3, None
    points, targets, owners = [], [], []
    with ZipFile(motion) as z:
        for (person, label, _), path in pocket_eval.files(z).items():
            if label in (3, 4):
                values = pocket_eval.accel(z, path)
                windows = values[: len(values) // 128 * 128].reshape(-1, 128, 3)
                points.extend(windows)
                targets.extend([label] * len(windows))
                owners.extend([person] * len(windows))
    x, y, people = extract(points), np.array(targets), np.array(owners)
    known = (people <= 12) ^ swapped
    return {
        "har": reference,
        "original": original,
        "motion": fit(x[known], y[known], x[~known], y[~known], people[~known]),
    }


def prepare(row, rng, bank):
    x, y, shared = bank if row["data"] == "original" else bank[row["person"]]
    n = len(row["truth"])
    ids = np.hstack([rng.choice(np.where(y == bit)[0], size=n // 2, replace=False) for bit in (0, 1)])
    rng.shuffle(ids)
    expected = y[ids]
    if row["data"] == "original":
        if row["world"] == "reversing":
            expected[160:300] ^= 1
            expected[420:560] ^= 1
    elif ids.tolist() != row["pick"]:
        raise ValueError("wrong source indices")
    if expected.tolist() != row["truth"]:
        raise ValueError("wrong sampling or label")
    if shared is not None and shared[ids].tolist() != row["histories"]["shared"]["vote"]:
        raise ValueError("cross-participant model disagrees with independent least squares")
    return geometry(x[ids], row["warm"])


def geometry(x, warm):
    n = len(x)
    t = np.arange(n)
    age = t[:, None] - t
    units = x / np.linalg.norm(x, axis=1, keepdims=True)
    # Ties in local similarity use physical ring-slot order. No current or future observation.
    slots = np.argsort(t % 24, kind="stable")
    similarity = np.where((age >= 1) & (age <= 24), units @ units.T, 0)
    top = slots[np.argsort(-similarity[:, slots], axis=1, kind="stable")[:, :3]]
    weights = np.maximum(0, similarity[t[:, None], top] - 0.7)
    dist = np.sum((x[:, None, :] - x[None, :, :]) ** 2, axis=-1)
    dist = np.where((age >= 1) & (age <= 48), dist, np.inf)
    nearest = n - 1 - np.argsort(dist[:, ::-1], axis=1, kind="stable")[:, :5]
    valid = np.isfinite(dist[t[:, None], nearest])
    partial = x[:, 3] >= np.median(x[:warm, 3])
    return top, weights, nearest, valid, partial


def verify_votes(row, reference):
    top, weights, nearest, valid, partial = reference
    y = np.asarray(row["reported"])
    # For binary actions, a failed vote for one bit favors the opposite bit by the same amount.
    local = ((weights * (2 * y[top] - 1)).sum(axis=1) > 0).astype(int)
    if local.tolist() != row["local"]:
        raise ValueError("local 24-slot reconstruction mismatch")
    balance = ((2 * y[nearest] - 1) * valid).sum(axis=1)
    latest = np.where(valid, nearest, -1).max(axis=1)
    knn = np.where(balance == 0, np.where(latest >= 0, y[latest], 0), balance > 0)
    if knn.tolist() != row["knn48"]:
        raise ValueError("48-example neighbor reconstruction mismatch")
    return partial
