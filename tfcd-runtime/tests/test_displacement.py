"""Failures at the file boundary and repeatability without accessing held-out logs."""

import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest


@pytest.fixture()
def rd(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    import displacement_eval

    return displacement_eval


def sample(i, k):
    sec, usec = divmod((i + 1) * 20000, 1000000)
    return [sec, usec, *[k * (1 + (i % 5 + j % 3) / 10) for j in range(117)], k]


def data(rows):
    return b"".join(("\t".join(map(str, row)) + "\n").encode() for row in rows)


def test_faults_never_advance_the_block_boundary(rd):
    samples = [sample(i, 1) for i in range(602)]
    samples[51][0] += 10
    samples[125][3] = float("nan")
    samples[165][119] = 2
    samples[217] = samples[217][:-1]
    samples[279][119] = "absent"
    samples[348][93] = 157
    for row in samples[350:400]:
        row[28:31] = [0, 0, 0]
    samples[407][1] = 1_000_000
    samples[499][57] = "na"
    samples[519][51] = float("inf")
    for row in samples[550:600]:
        row[119] = 0
    page, report = rd.raw.from_log(io.BytesIO(data(samples)), crosscheck=True)
    assert page.labels.tolist() == [1, 1, 1, -1, 0, 0, 1, 1, 1, 1, 1, 0]
    quality = report["summary"]
    assert (quality["full"], quality["tail"], quality["jump_rows"]) == (12, 2, 2)
    mask = page.problems["uci"]
    assert [rd.raw.invalid(int(k)) for k in mask] == [
        [],
        ["jump"],
        ["sensor"],
        [],
        ["width"],
        [],
        ["range"],
        [],
        ["time"],
        ["sensor"],
        ["sensor"],
        [],
    ]
    assert not page.problems["manual"][6]
    assert rd.raw.invalid(int(page.problems["manual"][7])) == ["zero0"]
    assert quality["both_valid"] == 4
    assert not page.codes["uci"][mask > 0].any()
    exported = rd.raw.decode(page.export())
    assert exported.export() == page.export()


def test_zero_columns_and_layout_order(rd):
    samples = [sample(i, 1) for i in range(50)]
    for row in samples:
        for col, m in ((54, 2), (93, 3), (2, 4), (28, 5), (106, 6)):
            row[col : col + 3] = [m, -m, m]
    page, _ = rd.raw.from_log(io.BytesIO(data(samples)), crosscheck=True)
    for layout, mags in (("uci", (2, 3, 4)), ("manual", (5, 4, 6))):
        absolute, ok = rd.features(page, layout + "-axes")
        neutral, _ = rd.features(page, layout + "-neutral")
        assert ok[0] and absolute[0, 7::10].tolist() == [128 * x for x in mags]
        assert np.count_nonzero(absolute) == 9 and not neutral.any()
        assert np.count_nonzero(page.codes[layout]) == 9


def test_no_predictions_depend_on_labels_and_invalid_input_breaks_repetition(rd):
    page, _ = rd.raw.from_log(io.BytesIO(data([sample(i, 1) for i in range(250)])))
    page.problems["uci"][2] = 1
    reader = rd.Reader.build(
        rd.Teacher(),
        (
            ("R01", tuple(page.codes["uci"][0].tolist())),
            ("R03", tuple(int(x) * 3 for x in page.codes["uci"][0])),
        ),
    )
    rows = rd.evaluate(reader, page, "uci-axes")
    assert [row[-1][5] for row in rows] == [0, 1, 0, 0, 1]
    assert [row[-1][8] for row in rows] == [0, 1, 0, 0, 1]
    page.labels[:] = 2
    assert rows == rd.evaluate(reader, page, "uci-axes")
    counts, _ = rd.scores(page, "uci-axes", {1, 3}, rows)
    assert counts["raw"]["unknown"] == 5 and counts["raw"]["intrusion"] == 4
    assert counts["stable"]["invalid"] == 1
    rows[-1][-1][-1] = 0
    with pytest.raises(ValueError):
        rd.scores(page, "uci-axes", {1, 3}, rows)


def test_independent_full_archive_replay_with_dummy_data(rd, monkeypatch, tmp_path):
    import hashlib

    manual = b"synthetic"
    monkeypatch.setattr(rd.raw, "MANUAL", hashlib.sha256(manual).hexdigest())
    archive = tmp_path / "fixture.zip"
    p = tmp_path / "run"
    training = data([sample(i, 1 + 2 * (i // 200)) for i in range(400)])
    evaluation = data([sample(i, (0, 1, 2, 3, 1)[i // 50]) for i in range(250)])
    with ZipFile(archive, "x") as z:
        z.writestr("dataset manual.pdf", manual)
        for i in range(1, 18):
            if i < 5:
                z.writestr(f"subject{i}_ideal.log", training)
            else:
                for suffix in ("ideal", "self", "mutual5"):
                    z.writestr(f"subject{i}_{suffix}.log", evaluation)
    report = rd.run(archive, p, crosscheck=True)
    rd.write(p / "report.json", report)
    actual = rd.fmt.read(p / "report.json")
    rd.audit(actual, p, replay=True)
    assert all(len(m["selected"]) == 32 and len(m["short"]) == 60 for m in actual["models"].values())
    assert actual["conditions"]["uci-neutral"]["self"]["total"]["both"]["unknown"] == 13
    actual["conditions"]["uci-neutral"]["self"]["total"]["both"]["unknown"] = 12
    with pytest.raises(ValueError):
        rd.audit(actual)
