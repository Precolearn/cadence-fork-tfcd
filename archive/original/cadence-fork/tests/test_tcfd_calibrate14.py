"""Independent checks of the self-play influence estimate and its provenance."""

import hashlib
import json
import math
import random
from pathlib import Path

import pytest

chess = pytest.importorskip("chess")


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import calibrate14

    return calibrate14


def test_reconstruct_frozen_values_and_receipt(calibration):
    source = Path(calibration.__file__)
    frozen = json.loads(source.with_name("influence14.json").read_bytes())
    receipt = frozen.pop("receipt")
    payload = json.dumps(frozen, sort_keys=True, separators=(",", ":")).encode()
    assert receipt["source_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert receipt["data_sha256"] == hashlib.sha256(payload).hexdigest()
    info = frozen["summary"]
    assert info["uniform"] == info["guided"] == info["games"] // 2
    assert sum(info["results"].values()) == info["games"]
    assert info["counts"][chess.KING - 1] == 2 * info["samples"]
    scores = []
    for piece in chess.PIECE_TYPES:
        i = piece - 1
        count = info["counts"][i]
        reach = info["reach"][i]
        targets = info["targets"][i]
        potential = info["potential"][i]
        assert 0 <= targets <= reach <= potential
        scores.append(math.sqrt((reach + targets) / count * (potential / count)))
    assert frozen["values"] == [round(score * 100 / min(scores), 3) for score in scores]


def test_same_version_regenerates_artifact(calibration):
    path = Path(calibration.__file__).with_name("influence14.json")
    frozen = json.loads(path.read_bytes())
    if chess.__version__ != frozen["summary"]["chess"]:
        pytest.skip("legal move ordering can vary with the python-chess version")
    assert calibration.calibrate() == frozen


def test_observation_colour_symmetry_and_nonmutating_candidate_selection(calibration):
    rng = random.Random(14)
    board = chess.Board()

    def observed(position):
        arrays = [[0] * len(chess.PIECE_TYPES) for _ in range(4)]
        calibration.observe(position, *arrays)
        return arrays

    for _ in range(16):
        original = board.fen(), list(board.move_stack)
        assert observed(board) == observed(board.mirror())
        moves = list(board.legal_moves)
        if not moves:
            break
        move = calibration.choose(board, moves, rng, guided=True)
        assert move in moves and original == (board.fen(), board.move_stack)
        board.push(move)


def test_small_balanced_run_and_rejected_budgets(calibration):
    report = calibration.calibrate(seed=15, games=2, plies=9)
    assert report["summary"]["samples"] == 4
    for games, plies in [(0, 1), (3, 1), (2, 0)]:
        with pytest.raises(ValueError):
            calibration.calibrate(games=games, plies=plies)
