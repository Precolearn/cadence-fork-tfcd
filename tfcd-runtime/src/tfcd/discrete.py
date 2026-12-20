"""Opt-in, read-only WordNet is-a role matching with the qualified local atlas."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from .artifacts import DATA, SOURCES
from .certificates import Array
from .roles import Gauge, Vocabulary, assignment, bind, freeze, unit

ATLAS = "49bab2310c01f754791050ff2faec4024b1d5779d30b2950e1793cd8d68f7a57"
COMPACT = "ee50c689eb9d431087698e3a0ce4203edd49acb2a9302a61151ee800395ea8b1"
COUNTS = "8e88b290f7fee7004b9aae1990e303981695213518f238b078da80cfcf6303ae"
VAULT = "7248a44a93c0e2828798f5341798270e719b42209b40925705409ff417a9f4f8"
Gloss = tuple[Sequence[int], Sequence[int]]
Label = tuple[int, int]


def _load(path: Path, name: str, expected: str) -> Array:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"unqualified atlas member {path.name}")
        f.seek(0)
        with np.load(f, allow_pickle=False) as z:
            return np.asarray(z[name], dtype=np.float64)


def _pair(x: Array) -> Array:
    return bind(x[::2], x[1::2])


@dataclass(frozen=True, slots=True)
class Lexicon:
    offsets: Mapping[int, int]
    names: Mapping[str, int]
    definitions: Mapping[str, int]

    @classmethod
    def open(cls, path: Path) -> tuple[Lexicon, Vocabulary]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != COMPACT:
                raise ValueError("unqualified English directions")
            f.seek(0)
            with np.load(f, allow_pickle=False) as z:
                ids, labels, mask = (
                    z["ids"].tolist(),
                    z["terms"].astype(str).tolist(),
                    z["names"].tolist(),
                )
                vocab = Vocabulary(freeze(z["vectors"]), freeze(z["weights"]))
        offsets = {token: i for i, token in enumerate(ids)}
        names = {w: i for w, i, m in zip(labels, ids, mask, strict=True) if m}
        definitions = {w: i for w, i, m in zip(labels, ids, mask, strict=True) if not m and len(w) > 2}
        return cls(
            MappingProxyType(offsets), MappingProxyType(names), MappingProxyType(definitions)
        ), vocab

    def gloss(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise ValueError("an English definition is required")
        return [self.definitions[w] for w in re.findall("[a-z]+", text.lower()) if w in self.definitions]


def _ids(ids: Sequence[int], lexicon: Lexicon | None) -> list[int]:
    if not ids or any(type(i) is not int or i < 0 or i >= 50257 for i in ids):
        raise ValueError("invalid token identifiers")
    if lexicon is None:
        return list(ids)
    try:
        return [lexicon.offsets[i] for i in ids]
    except KeyError as exc:
        raise ValueError("outside the approved vocabulary") from exc


@dataclass(frozen=True, slots=True, eq=False)
class Relations:
    vocabulary: Vocabulary
    gauge: Gauge
    lexicon: Lexicon | None = None

    @classmethod
    def from_atlas(cls, root: Path) -> Relations:
        compact = root / "cc_english.npz"
        lexicon = None
        if compact.exists():
            lexicon, vocab = Lexicon.open(compact)
        else:
            vectors = _load(root / "atlas_manifold_v2.npz", "z_cc_d512", ATLAS)
            counts = _load(root / "counts_checkpoint.npz", "unigram", COUNTS)
            vocab = Vocabulary.centered(vectors, counts, eos=50256)
        rows = (DATA / "isa.json").read_bytes()
        if hashlib.sha256(rows).hexdigest() != SOURCES["isa.json"]:
            raise ValueError("calibration mismatch")
        calibration = json.loads(rows)
        x = np.stack([vocab.pool(_ids(gloss, lexicon)) for r in calibration for gloss in r[2:]])
        y = unit(vocab.vectors[_ids([token for r in calibration for token in r[:2]], lexicon)])
        return cls(vocab, Gauge.fit(x, y), lexicon)

    def match_isa(self, queries: Sequence[Gloss], candidates: Sequence[Label]) -> NDArray[np.int64]:
        """Return a bijection from pairs of tokenized definitions to ordered name pairs."""
        n = len(queries)
        if not 1 <= n <= 512 or len(candidates) != n:
            raise ValueError("one to 512 query pairs and equally many candidates required")
        if any(len(r) != 2 for r in (*queries, *candidates)):
            raise ValueError("a child and a parent are required")
        if any(not 1 <= len(q) <= 256 for pair in queries for q in pair):
            raise ValueError("invalid definition size")
        ids = _ids([token for pair in candidates for token in pair], self.lexicon)
        if any(type(k) is not int or not 0 <= k < len(self.vocabulary.vectors) for k in ids):
            raise ValueError("invalid name token")
        x = np.stack([self.vocabulary.pool(_ids(q, self.lexicon)) for pair in queries for q in pair])
        y = unit(self.vocabulary.vectors[ids])
        a, b = _pair(self.gauge.query(x)), _pair(self.gauge.target(y))
        return assignment(a @ b.T)

    def match_text(
        self, glosses: Sequence[tuple[str, str]], names: Sequence[tuple[str, str]]
    ) -> NDArray[np.int64]:
        """English single-token name pairs and definitions, using the frozen word partition."""
        table = self.lexicon
        if table is None:
            raise ValueError("text input requires the optional English table")
        if any(
            not isinstance(row, (list, tuple))
            or len(row) != 2
            or any(not isinstance(v, str) for v in row)
            for row in (*glosses, *names)
        ):
            raise ValueError("two strings per relation are required")
        queries = [(table.gloss(a), table.gloss(b)) for a, b in glosses]
        try:
            targets = [(table.names[c], table.names[p]) for c, p in names]
        except KeyError as exc:
            raise ValueError("name is outside the approved vocabulary") from exc
        return self.match_isa(queries, targets)
