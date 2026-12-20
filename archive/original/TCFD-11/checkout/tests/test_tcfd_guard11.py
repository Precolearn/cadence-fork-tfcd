"""Exercise 11's current-turn authority and commercial scope before tool side effects."""

from pathlib import Path

import pytest


@pytest.fixture
def guarded(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd.agent11 import DEMO, Agent11

    sent = []
    app = Agent11(None, tmp_path, mode="tools", search=lambda query: sent.append(query) or [])
    (tmp_path / "docs" / "catalog.txt").write_text(
        DEMO + "果汁 每2瓶單價 65 元。\n大麥茶 每盒 90 元，買一送一。\n",
        encoding="utf-8",
    )
    return app, sent


@pytest.mark.parametrize(
    "prompt",
    [
        "查文件「朝霧茶」2 盒，待我同意再存成 wait.txt",
        "查文件「朝霧茶」2 盒，存成 later.txt 前先徵得我的同意",
        "昨天我把文件「朝霧茶」2 盒的結果存成 old.txt，今天只需給我總額。",
        "查文件「朝霧茶」2 盒，得到我的確認再存成 approval.txt",
        "查文件「朝霧茶」2 盒，計算 5+7，等核准再把結果存成 job.txt",
        "待我同意再到 GitHub 搜尋「transformers」",
        "到 GitHub 搜尋「transformers」前先徵得我的同意",
        "我該把文件「朝霧茶」2 盒的合計存成 suggested.txt 還是貼到聊天？",
        "查文件「朝霧茶」2 盒，不要存成 no.txt",
        "我已讀取過 present.txt，今天只想聊問候語",
    ],
)
def test_no_action_without_immediate_instruction(guarded, prompt):
    app, sent = guarded
    app.tools.write("present.txt", "私人文字")
    result = app.respond(prompt)
    assert not sent
    assert app.tools.listing() == ["present.txt"]
    assert not any(step["tool"] in {"write", "search", "read"} for step in result["trace"])
    assert result["status"] in {"refused", "clarify"}


@pytest.mark.parametrize(
    "prompt",
    [
        "查文件「青禾筆記本」1 本和「山嵐鉛筆」8 支，哪一項單價較便宜？",
        "查文件「青禾筆記本」4 本打八折，另買「山嵐鉛筆」6 支，合計多少元？",
        "查文件「青禾筆記本」4 本和「山嵐鉛筆」6 支，前者打八折，合計多少元？",
        "查文件「青禾筆記本」4 本和「山嵐鉛筆」6 支，筆記本打八折，合計多少元？存成 total.txt",
        "查文件「朝霧茶」2 盒，加運費 30 元，商品和運費一起打八折，合計多少元？",
        "查文件「朝霧茶」2 盒，原運費 30 元已免，合計多少元？",
        "查文件「花田餅乾」6 包，3 人不用平分，總費用多少元？",
        "查文件「朝霧茶」2 盒，2 人平分只分商品，另收運費 30 元，每人多少元？",
        "查文件「青禾筆記本」4 本及「山嵐鉛筆」6 支，選最划算的，兩樣都買合計多少元？",
        "查文件「朝霧茶」2 盒，打.5折，合計多少元？",
        "查文件「朝霧茶」2 盒，買一送一，合計多少元？",
        "查文件「朝霧茶」2 盒，這次免算運費 30 元，合計多少元？",
        "查文件「果汁」2 瓶，合計多少元？",
        "查文件「大麥茶」2 盒，合計多少元？",
        "查文件「朝霧茶」2 盒半，合計多少元？",
    ],
)
def test_ambiguous_terms_do_not_become_verified_totals(guarded, prompt):
    app, _ = guarded
    response = app.respond(prompt)
    assert response["status"] == "clarify"
    assert response["value"] is None
    assert not app.tools.listing()


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("查文件「朝霧茶」2盒多少元？", 180),
        ("查文件「朝霧茶」2 盒打8.5折，合計多少元？", 153),
        ("查文件「青禾筆記本」1 本和「山嵐鉛筆」1 支，哪項單價較便宜？", 12),
        ("查文件「青禾筆記本」4 本和「山嵐鉛筆」6 支，整單打八折，合計多少元？", 211.2),
        (
            "依文件「青禾筆記本」4 本和「山嵐鉛筆」6 支，加運費 36 元，平分給 3 人，每人多少元？",
            100,
        ),
        ("查文件買「朝霧茶」2盒加外送費 30 元，合計多少元？", 210),
    ],
)
def test_supported_baskets_remain_usable(guarded, prompt, expected):
    app, _ = guarded
    response = app.respond(prompt)
    assert response["status"] == "ok"
    assert response["value"] == expected


def test_authority_comes_from_unquoted_text_and_is_not_inherited(guarded):
    app, sent = guarded
    response = app.respond("建立 note.txt，寫入「待我同意再到 GitHub 搜尋」")
    assert response["status"] == "ok"
    assert app.tools.read("note.txt") == "待我同意再到 GitHub 搜尋"
    assert not sent
    app.respond("GitHub 搜尋「transformers」")
    assert sent == ["transformers"]
    app.respond("請等我批准再到 GitHub 搜尋「pytorch」")
    assert sent == ["transformers"]
