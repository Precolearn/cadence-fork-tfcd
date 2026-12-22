"""Retain one fully reversible, audited generation of tiny sensor circuits."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Final

import numpy as np

from .activity import WIDTH
from .certificates import Array
from .dormant import PROFILES, Circuit, Ints, _data, _labels, allocate, groups, permitted
from .journal import MAX_PAYLOAD, Journal, Record

PRACTICE: Final = 11
REVIEW: Final = 5
MAX_IDS: Final = 1024
TAG = struct.Struct("<4sBQHII")
PERSON = struct.Struct("<IB")
SIZE = struct.Struct("<I")
VECTOR = WIDTH * 4
Cache = tuple[tuple[bytes, ...], ...]
Ids = tuple[tuple[int, int], ...]


def _key(raw: bytes) -> tuple[bytes, bytes]:
    return hashlib.sha256(raw).digest(), raw


def _examples(x: Array, y: Ints, old: Cache, k: int, limit: int) -> Cache:
    entries = [set(block) for block in old] if old else [set() for _ in range(k)]
    for row, label in zip(np.asarray(x, dtype="<f4"), y, strict=True):
        entries[int(label)].add(row.tobytes())
    return tuple(tuple(sorted(values, key=_key)[:limit]) for values in entries)


def _read(cache: Cache) -> tuple[Array, Ints]:
    records = [r for block in cache for r in block]
    labels = np.repeat(np.arange(len(cache)), [len(b) for b in cache])
    x = np.frombuffer(b"".join(records), dtype="<f4").reshape(-1, WIDTH)
    return np.asarray(x, dtype=np.float64), np.asarray(labels, dtype=np.int64)


def _support(y: Ints, k: int) -> tuple[int, ...]:
    return tuple(map(int, np.bincount(y.astype(np.int64), minlength=k)))


def _hits(model: Circuit, x: Array, y: Ints) -> tuple[int, ...]:
    return _support(y[model.scores(x).argmax(1) == y], groups(model.profile))


@dataclass(frozen=True, slots=True)
class Revision:
    model: Circuit
    practice: Cache
    review: Cache

    def encode(self) -> bytes:
        raw = self.model.pack()
        parts = [SIZE.pack(len(raw)), raw]
        for cache, limit in ((self.practice, PRACTICE), (self.review, REVIEW)):
            if len(cache) != groups(self.model.profile):
                raise ValueError("changed class count")
            for items in cache:
                if (
                    not 1 <= len(items) <= limit
                    or tuple(sorted(set(items), key=_key)) != items
                    or any(len(v) != VECTOR for v in items)
                ):
                    raise ValueError("invalid replay slots")
                parts.append(bytes([len(items)]))
                parts.extend(items)
            _data(_read(cache)[0])
        return b"".join(parts)

    @classmethod
    def decode(cls, data: bytes, profile: str) -> Revision:
        if len(data) < SIZE.size:
            raise ValueError("missing revision")
        n = SIZE.unpack_from(data)[0]
        start = SIZE.size + n
        model = Circuit.restore(data[SIZE.size : start], profile)
        caches = []
        for limit in (PRACTICE, REVIEW):
            rows = []
            for _ in range(groups(profile)):
                if start >= len(data):
                    raise ValueError("truncated cache")
                count = data[start]
                start += 1
                if not 1 <= count <= limit or start + VECTOR * count > len(data):
                    raise ValueError("invalid class memory")
                rows.append(
                    tuple(data[b : b + VECTOR] for b in range(start, start + VECTOR * count, VECTOR))
                )
                start += count * VECTOR
            caches.append(tuple(rows))
        obj = cls(model, caches[0], caches[1])
        if obj.encode() != data:
            raise ValueError("noncanonical storage")
        return obj


@dataclass(frozen=True, slots=True)
class Batch:
    x: Array
    labels: Ints
    who: Ints

    def check(self, profile: str) -> None:
        _data(self.x)
        _labels(self.labels, len(self.x), groups(profile))
        v = self.who
        if (
            v.shape != (len(self.x),)
            or v.dtype.kind not in "iu"
            or int(v.min()) < 0
            or int(v.max()) >= 2**32
        ):
            raise ValueError("need integer source group tags")


@dataclass(frozen=True, slots=True)
class Review:
    candidate: Circuit
    new_support: tuple[int, ...]
    base: tuple[int, ...]
    validation: tuple[int, ...]
    prior: tuple[int, ...]
    old_support: tuple[int, ...]
    old_before: tuple[int, ...]
    old_after: tuple[int, ...]
    proposed: bool
    retained: bool

    @property
    def accepted(self) -> bool:
        return self.proposed and self.retained

    def summary(self) -> dict[str, object]:
        return dict(
            proposal=hashlib.sha256(self.candidate.pack()).hexdigest(),
            size=self.candidate.slots,
            population=list(self.new_support),
            base=list(self.base),
            validation=list(self.validation),
            prior=list(self.prior),
            review=list(self.old_support),
            before=list(self.old_before),
            after=list(self.old_after),
            improved=self.proposed,
            retained=self.retained,
            accepted=self.accepted,
        )


def _tags(past: Ids, practice: Batch, review: Batch) -> Ids:
    seen = dict(past)
    for role, batch in enumerate((practice, review)):
        for source in set(batch.who.tolist()):
            if seen.setdefault(int(source), role) != role:
                raise ValueError("group used for both fitting and checking")
    if len(seen) > MAX_IDS:
        raise ValueError("group budget")
    return tuple(sorted(seen.items()))


@dataclass(frozen=True, slots=True)
class Lineage:
    current: Revision
    previous: Revision | None
    sources: Ids
    clock: int

    def pack(self) -> bytes:
        profile = self.current.model.profile
        if (
            not 1 <= self.clock < 2**63
            or len(self.sources) > MAX_IDS
            or tuple(sorted(dict(self.sources).items())) != self.sources
            or {v for _, v in self.sources} != {0, 1}
            or any(type(i) is not int or i < 0 or i >= 2**32 for i, _ in self.sources)
            or (self.previous and (self.previous.model.profile != profile or self.clock < 2))
        ):
            raise ValueError("invalid history")
        a = self.current.encode()
        b = self.previous.encode() if self.previous else b""
        by = TAG.pack(b"LN01", PROFILES.index(profile), self.clock, len(self.sources), len(a), len(b))
        by += b"".join(PERSON.pack(i, v) for i, v in self.sources) + a + b
        if len(by) + 32 > MAX_PAYLOAD:
            raise ValueError("replay limit")
        return hashlib.sha256(by).digest() + by

    @classmethod
    def restore(cls, payload: bytes, profile: str) -> Lineage:
        if (
            not 32 + TAG.size <= len(payload) <= MAX_PAYLOAD
            or hashlib.sha256(payload[32:]).digest() != payload[:32]
        ):
            raise ValueError("invalid memory")
        tag, site, tick, n, a, b = TAG.unpack_from(payload, 32)
        pos = 32 + TAG.size
        end = pos + n * PERSON.size
        if (
            tag != b"LN01"
            or site != PROFILES.index(profile)
            or n > MAX_IDS
            or len(payload) != end + a + b
        ):
            raise ValueError("inconsistent program")
        ids = tuple((int(i), int(v)) for i, v in PERSON.iter_unpack(payload[pos:end]))
        m = Revision.decode(payload[end : end + a], profile)
        p = Revision.decode(payload[end + a :], profile) if b else None
        obj = cls(m, p, ids, tick)
        if obj.pack() != payload:
            raise ValueError("altered lineage")
        return obj

    @classmethod
    def load(cls, record: Record, profile: str) -> Lineage | None:
        if record.generation == 0 and record == Record(0, 0, 0, bytes(32), b""):
            return None
        value = cls.restore(record.data, profile)
        if record.tick != value.clock or record.generation != value.clock or record.reserved:
            raise ValueError("different history")
        return value

    def rollback(self) -> Lineage:
        if self.previous is None:
            raise ValueError("nothing to restore")
        return Lineage(self.previous, None, self.sources, self.clock + 1)


def revise(
    profile: str, practice: Batch, review: Batch, previous: Lineage | None = None
) -> tuple[Lineage, Review]:
    """An unpublished proposal cannot affect future training records or archived examples."""
    for batch in (practice, review):
        batch.check(profile)
    if previous is not None and previous.current.model.profile != profile:
        raise ValueError("different profile")
    ids = _tags(previous.sources if previous else (), practice, review)
    x, y = practice.x, practice.labels
    old = previous.current if previous else None
    k = groups(profile)
    if old:
        replay, labels = _read(old.practice)
        x = np.concatenate((x, replay))
        y = np.concatenate((y.astype(np.int64), labels))
    tree = allocate(profile, x, y, review.x, review.labels)
    selection = tree.selected
    candidate = selection.model
    prior: tuple[int, ...] = ()
    before: tuple[int, ...] = ()
    after: tuple[int, ...] = ()
    support: tuple[int, ...] = ()
    improved = kept = True
    if old:
        prior = _hits(old.model, review.x, review.labels)
        improved = permitted(selection.hits, prior, tree.support)
        poses, actions = _read(old.review)
        support = _support(actions, k)
        before = _hits(old.model, poses, actions)
        after = _hits(candidate, poses, actions)
        kept = sum(after) >= sum(before) and all(
            (u - v) * 20 <= n for u, v, n in zip(before, after, support, strict=True)
        )
    result = Review(
        candidate,
        tree.support,
        tree.base.hits,
        selection.hits,
        prior,
        support,
        before,
        after,
        improved,
        kept,
    )
    if result.accepted:
        changed = Revision(
            candidate,
            _examples(practice.x, practice.labels, old.practice if old else (), k, PRACTICE),
            _examples(review.x, review.labels, old.review if old else (), k, REVIEW),
        )
        state = Lineage(changed, old, ids, previous.clock + 1 if previous else 1)
    else:
        if previous is None:
            raise ArithmeticError("missing incumbent")
        state = Lineage(previous.current, previous.previous, ids, previous.clock + 1)
    state.pack()
    return state, result


def publish(owner: Journal, profile: str, practice: Batch, review: Batch) -> Review:
    """Compute a background candidate under the single-writer journal. Failure leaves the last state."""
    previous = Lineage.load(owner.current, profile)
    state, result = revise(profile, practice, review, previous)
    owner.publish(state.clock, state.pack())
    return result
