"""Paged chronology shares query meanings with the original retained suffix."""

import json
import random
import subprocess
import sys
import zlib
from dataclasses import replace

import pytest

from tfcd import page_codes
from tfcd.chronicle import Chronicle, _encode
from tfcd.imu import HEADER
from tfcd.inlet import demo_data
from tfcd.intervals import Event
from tfcd.journal import initialize, journal
from tfcd.lab import Lab
from tfcd.page_room import other_size
from tfcd.pages import DENSE, FLAG, PAGE, PAGES, PackedPages, Pages, blocks, convert, read_page


def append(book, rows):
    for r in rows:
        book = book.push(r)
    return book


def regular(n, start=0):
    return [Event(2 * (i + 1), i % 2, i % 1000 == 0) for i in range(start, start + n)]


def test_intervals_and_pages():
    book = Pages()
    events = regular(8500)
    for i, v in enumerate(events, 1):
        book = book.push(v)
        assert len(book.data) <= 4096 and book.size <= PAGES * PAGE
        if i in {1, 255, 256, 257, 511, 512, 513, 4096, 8192, 8193, 8500}:
            assert list(book.events()) == events[book.dropped : i]
            assert book.start == events[book.dropped].at and book.end == v.at
            assert len(list(blocks(book.data, book.size))) == (book.size + 255) // 256
    assert book.dropped == 512
    with pytest.raises(ValueError, match="容納"):
        convert(book, compact=False)
    assert convert(book, compact=True, deflate=True) is book


def test_large_intervals_unusual_transitions_and_rollover():
    rng = random.Random(211)
    book = Pages()
    t = 0
    rows = []
    for i in range(6901):
        t += rng.randrange(2, 1 << 46)
        item = Event(t, rng.randrange(8), True)
        rows.append(item)
        book = book.push(item)
        assert book.dropped % PAGE == 0 and len(book.data) <= 4096 and book.size >= min(i + 1, 16)
        if i % 130 == 0:
            assert list(book.events()) == rows[book.dropped :]
    assert book.dropped > 0 and list(book.events()) == rows[book.dropped :]
    top = Pages().push(Event((1 << 63) - 1, 7, True))
    assert next(top.events()).at == (1 << 63) - 1
    with pytest.raises(ValueError):
        top.push(Event(1 << 63, 6, False))


def test_exact_migration_preserves_preexisting_truncation():
    original = append(Chronicle(), regular(4201))
    page = convert(original, compact=True)
    assert type(page) is PackedPages and page.dropped == original.dropped == 105
    assert list(page.events()) == list(original.events())
    assert convert(page, compact=False) == original
    assert convert(Chronicle(), compact=True) == PackedPages()
    for ev in (Event(1, 1, True), Event(2, 1, False), Event(5, 8, True), Event(5, 0, 1)):
        with pytest.raises(ValueError):
            Pages().push(ev)
    old = append(Pages(), regular(256))
    with pytest.raises(ValueError):
        old.push(Event(514, 1, False))
    assert old.push(Event(514, 1, True)).size == 257


def test_malformed_page_fails_before_returning_a_history():
    book = append(Pages(), regular(256))
    page = book.data
    assert int.from_bytes(page[:2], "little") & FLAG
    raw = read_page(page)

    def pack(v):
        z = zlib.compress(v, wbits=-15)
        return (FLAG + len(z)).to_bytes(2, "little") + z

    for body in [
        b"",
        page[:-1],
        page + b"!",
        bytes(2),
        pack(raw[:-1]),
        pack(raw + b"0"),
        pack(raw * 100),
        pack(bytes([0]) + raw[1:]),
        pack(raw[:2] + b"\0" + raw[3:]),
        pack(b"\x80\x00" + raw[1:]),
        (int.from_bytes(page[:2], "little") + 1).to_bytes(2, "little") + page[2:] + b"!",
    ]:
        with pytest.raises(ValueError):
            list(replace(book, data=body).events())
    for changed in [dict(total=255), dict(start=3), dict(total=PAGES * PAGE + 1)]:
        with pytest.raises(ValueError):
            list(replace(book, **changed).events())


def test_interactive_switch_query_reopen_and_timing(tmp_path):
    path = tmp_path / "learning"
    initialize(path)

    def exchange(op, **kw):
        with journal(path) as owner:
            lab = Lab(owner, 200)
            return lab.apply(dict(action="chronicle", op=op, sha256=owner.current.digest, **kw))

    a = exchange("compact")
    assert a["chronicle"]["enabled"] and a["chronicle"]["compact"]
    assert exchange("compact")["sha256"] == a["sha256"]
    sizes = exchange("show", format_sizes=True)
    assert sizes["chronicle"]["other_bytes"] == 0 and sizes["sha256"] == a["sha256"]
    with pytest.raises(ValueError):
        exchange("show", format_sizes=1)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tfcd.lab",
            "--pipe",
            "packed",
            "--timing",
            "--retain",
            "--store",
            str(path),
        ],
        input=HEADER + demo_data(),
        capture_output=True,
        check=True,
        timeout=90,
    )
    q = dict(text="ABA", since=None, until=None)
    original = exchange("rule", **q)
    preview = exchange("show", format_sizes=True)
    assert preview["sha256"] == original["sha256"] and "other_bytes" not in original["chronicle"]
    assert original["chronicle"]["kept"] == 95
    with journal(path) as j:
        assert json.loads(j.current.data)["schema"] == 26
    assert exchange("deflate")["chronicle"]["format"] == "deflate"
    with journal(path) as j:
        assert json.loads(j.current.data)["schema"] == 25
    assert exchange("rule", **q)["result"] == original["result"]
    down = exchange("rows")
    assert preview["chronicle"]["other_bytes"] == down["chronicle"]["used"]
    assert (
        not down["chronicle"].get("compact", False)
        and exchange("rule", **q)["result"] == original["result"]
    )
    with journal(path) as j:
        assert json.loads(j.current.data)["schema"] == 24
    command = [sys.executable, "-m", "tfcd.page_cli", "--store", str(path), "--json"]
    assert json.loads(subprocess.check_output([*command, "--compact"], timeout=10))["chronicle"][
        "compact"
    ]
    assert exchange("rule", **q)["result"] == original["result"]
    with pytest.raises(ValueError):
        exchange("disable", confirm="確認")
    cleared = exchange("disable", confirm="清除延長記憶")
    assert not cleared["chronicle"]["enabled"]
    assert cleared["chronicle"]["kept"] == 16
    assert (
        json.loads(subprocess.check_output([*command, "--compact"], timeout=10))["chronicle"]["dropped"]
        == 79
    )


def populated(seed, gap=5):
    rng = random.Random(seed)
    now = 0
    rows = []
    for _ in range(PAGE):
        now += rng.randrange(2, gap + 2)
        rows.append(Event(now, rng.randrange(8), True))
    return rows


def test_compact_format_seal_expose_and_reject_corrupt_header():
    rows = populated(1901, gap=32)
    plain = append(Chronicle(), rows)
    book = convert(plain, compact=True)
    page = book.data
    assert type(book) is PackedPages
    assert int.from_bytes(page[:2], "little") & DENSE
    assert read_page(page, packed=True) == _encode(plain.start) + plain.data
    assert list(book.events()) == rows
    assert list(book.push(Event(rows[-1].at + 3, 0, True)).events())[:-1] == rows
    back = convert(book, compact=True, deflate=True)
    assert type(back) is Pages
    assert convert(back, compact=True) == book
    assert convert(book, compact=False) == plain
    with pytest.raises(ValueError, match="older"):
        list(Pages(book.total, book.dropped, book.start, book.end, page).events())
    with pytest.raises(ValueError):
        convert(book, compact=False, deflate=True)
    for change in (1, 2, 3, 4, 8, 16, 32, 128):
        bad = page[:1] + bytes([page[1] ^ change]) + page[2:]
        with pytest.raises(ValueError):
            list(replace(book, data=bad).events())
    with pytest.raises(ValueError):
        list(replace(book, total=PAGE - 1).events())


def test_canonical_round_trips_bounds_and_padding():
    single = bytes([2, 8]) + bytes(255)
    one = page_codes.compress(single)
    assert page_codes.expand(one) == single
    assert one[-1] & 1 == 0
    for bad in (
        b"",
        one + b"\0",
        one[:-1],
        one[:-1] + bytes([one[-1] | 1]),
        one[:1] + b"\x0b" + one[2:],
        one[:2] + bytes(8) + one[10:],
        one[:2] + bytes([0x11]) * 8 + one[10:],
        one[:2] + bytes([0x20]) + bytes(7) + one[10:],
        one[:10] + bytes(120),
        _encode((1 << 63) - 1) + one[1:],
        b"\0" + one[1:],
    ):
        with pytest.raises(ValueError):
            page_codes.expand(bad)
    for bad in (
        b"",
        single[:-1],
        single + b"\0",
        b"\x01" + single[1:],
        b"\x02\x10" + single[2:],
        bytes(2561),
    ):
        with pytest.raises(ValueError):
            page_codes.compress(bad)
    rng = random.Random(24811)
    for power in range(0, 24):
        ds = [rng.randrange(1 << power) for _ in range(255)]
        if power == 12:
            ds[0] = (1 << 63) - 1 - 512 - sum(ds[1:])
        raw = _encode(2) + bytes([15]) + b"".join(_encode(16 * d + rng.randrange(16)) for d in ds)
        assert page_codes.expand(page_codes.compress(raw)) == raw
    all_same = bytes([2]) + bytes([8]) * 256
    assert page_codes.expand(page_codes.compress(all_same)) == all_same


def test_conversion_must_keep_every_queryable_row_even_if_changing_pages():
    rows = populated(901)
    book = PackedPages()
    for turn in range(21):
        offset = turn * (rows[-1].at + 6)
        for row in rows:
            book = book.push(Event(offset + row.at, row.state, True))
    assert book.size > 4096
    assert other_size(book) is None
    visible = tuple(book.events())
    assert convert(book, compact=True) is book
    with pytest.raises(ValueError, match="容納"):
        convert(book, compact=False)
    assert tuple(book.events()) == visible
