"""Independently decode request-equivalence groups via the feasible cut intervals."""

import gzip
import hashlib
import json

import numpy as np
from check_context_lock import check
from check_shifted_delay import LAYOUT, intervals
from check_write_reasons import family

from tfcd.artifacts import digest


def exact(stream, n):
    data = stream.read(n)
    check(len(data) == n, "incomplete shift record")
    return data


def read_path(stream, layout):
    data = exact(stream, 850)
    requests = np.unpackbits(np.frombuffer(data, "u1", 85, offset=85), bitorder="little")
    options = intervals(requests, LAYOUT[layout])
    domain = sum(1 << int(j) for j in options)
    check((domain >> layout) & 1, "unreachable representative")
    return data, requests, domain


def frame(stream, groups, layout):
    tag = int.from_bytes(exact(stream, 2), "little")
    here = 1 << layout
    active = [domain for domain in groups if domain & here]
    check(len(active) <= 1, "duplicate normal")
    added = 0
    if not active:
        check(tag == 65535, "missing normal")
        normal, queries, domain = read_path(stream, layout)
        check(not any(other & domain for other in groups), "intersecting normal groups")
        check(queries.sum() >= 218, "query schedule")
        groups[domain] = (normal, {t: {} for t in np.flatnonzero(queries).tolist()})
        added = 1
    else:
        domain = active[0]
    normal, forks = groups[domain]
    out = [normal]
    fresh = 0
    for t, variants in forks.items():
        found = [payload for space, payload in variants.items() if space & here]
        check(len(found) <= 1, "duplicate branch")
        if found:
            out.extend(found)
        else:
            payload, queries, region = read_path(stream, layout)
            check(queries[t] == 1, "unrequested branch")
            region &= domain
            check(not any(v & region for v in variants), "intersecting fault groups")
            variants[region] = payload
            out.append(payload)
            fresh += 1
    check(added or fresh == tag, "branch count")
    if domain.bit_length() == layout + 1:
        del groups[domain]
    return b"".join(out), added + fresh


def verify_shift(path, key, lib):
    n = 80 * len(LAYOUT)
    first = None
    count = total = distinct = 0
    states = [{} for _ in range(80)]
    chain = hashlib.sha256()
    with gzip.open(path, "rb") as tape:
        check(exact(tape, 13) == b"TFCD-SHIFT-1\n", "shift format")
        for j in range(n):
            layout, slot = divmod(j, 80)
            raw, added = frame(tape, states[slot], layout)
            row, _, _, reissued = family((key, lib, slot, raw), trace_reasons=False, layout=layout)
            if not j:
                first = row
            chain.update(json.dumps(row, sort_keys=True, separators=(",", ":")).encode())
            count += reissued
            total += row["paths"]
            distinct += added
            if row["failed"]:
                break
        check(not tape.read(1), "continued beyond first failure")
    return dict(
        archive=digest(path),
        paths=total,
        distinct=distinct,
        visited=j + 1,
        untested=n - 1 - j,
        first=first,
        last=row,
        trace=chain.hexdigest(),
        passed=not row["failed"],
    ), count
