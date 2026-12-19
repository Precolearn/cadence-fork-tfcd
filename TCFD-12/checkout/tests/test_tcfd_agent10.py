"""Verify skill acquisition and transfer through behavior without a GGUF or network."""

from fractions import Fraction
from pathlib import Path

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import agent10

    return agent10


class LM:
    def __init__(self, answer="先查"):
        self.calls = []
        self.answer = answer

    def generate(self, system, history, text, limit, *, line):
        self.calls.append(text)
        return self.answer, dict(input=5, output=1, truncated=False)


PAPER = "查文件「青禾筆記本」4本和「山嵐鉛筆」6支，總共多少元？"
FOOD = "依價目表買 2 盒『朝霧茶』與 3 包『花田餅乾』，合計多少錢？"


def fixture(api, root, model=None, **opts):
    a = api.Agent10(model or LM(), root, **opts)
    doc = root / "docs" / "test.txt"
    doc.write_text(api.DEMO)
    return a, doc


@pytest.mark.parametrize("order,second", [("先查", "lookup"), ("逐項", "multiply")])
def test_real_executed_order_induced_then_rebound(api, tmp_path, order, second):
    model = LM(order)
    a, doc = fixture(api, tmp_path, model)
    r = a.respond(PAPER + "存成 bill.md")
    assert r["value"] == 264 and r["usage"]["calls"] == 1
    profile = a.skills.stats()[0]
    assert profile["recipe"][1] == second
    assert profile["recipe"][-3:] == ("verify", "save", "readback")
    assert "青禾".encode() not in a.skills.path.read_bytes()
    assert b"bill.md" not in a.skills.path.read_bytes()
    # A different session has only the procedure, no dialogue or cached operands.
    b = api.Agent10(model, tmp_path)
    doc.write_text(api.DEMO.replace("90 元", "95 元"))
    r = b.respond(FOOD + "存成 gift.md")
    assert r["value"] == 295 and r["usage"]["budget"] == 0
    assert len(model.calls) == 1 and "295" in b.tools.read("gift.md")
    assert b.skills.stats()[0]["successes"] == 2
    assert b.respond(FOOD + "存成 gift.md")["status"] == "refused"
    assert b.skills.stats()[0]["successes"] == 2
    assert b.respond(FOOD)["value"] == 295
    assert b.tools.listing() == ["bill.md", "gift.md"]
    assert len(model.calls) == 2
    assert b.respond("清除經驗")["status"] == "reset"
    assert not b.skills.stats()
    assert "264" in b.tools.read("bill.md")


def test_only_a_matching_verified_recipe_can_skip(api, tmp_path):
    a, doc = fixture(api, tmp_path)
    assert a.respond(PAPER)["value"] == 264
    row = a.skills.stats()[0]
    a.skills.observe(row["key"], ("save", "verify"), True)
    forged = a.respond(PAPER)
    assert forged["usage"]["calls"] == 1 and not a.tools.listing()
    assert any(step["tool"] == "replan" for step in forged["trace"])
    doc.write_text(api.DEMO + "青禾筆記本 每本 13 元。")
    fail = a.respond(PAPER)
    assert fail["status"] == "clarify" and fail["usage"]["calls"] == 0
    assert not a.skills.stats()[0]["active"]
    doc.write_text(api.DEMO)
    recovered = a.respond(PAPER)
    assert recovered["value"] == 264 and recovered["usage"]["calls"] == 1
    assert a.skills.stats()[0]["active"]


def test_changed_price_restart_before_effect(api, tmp_path, monkeypatch):
    a, doc = fixture(api, tmp_path)
    lookup = a.tools.lookup

    def replace(*args, **kwargs):
        result = lookup(*args, **kwargs)
        doc.write_text(api.DEMO.replace("48 元", "50 元"))
        return result

    monkeypatch.setattr(a.tools, "lookup", replace)
    result = a.respond(PAPER + "存成 ok.txt")
    assert result["value"] == 272 and "272" in a.tools.read("ok.txt")
    assert [t["tool"] for t in result["trace"]].count("write") == 1
    assert any(t["tool"] == "replan" for t in result["trace"])


def test_continual_conflict_or_bad_intermediate_blocks_commit(api, tmp_path, monkeypatch):
    a, doc = fixture(api, tmp_path)
    lookup = a.tools.lookup

    def change(name, **kw):
        result = lookup(name, **kw)
        if name == "青禾筆記本":
            doc.write_text(
                api.DEMO.replace("48 元", "56 元") if "48 " in doc.read_text() else api.DEMO
            )
        return result

    with monkeypatch.context() as m:
        m.setattr(a.tools, "lookup", change)
        assert a.respond(PAPER + "存成 no.txt")["status"] == "clarify"
    monkeypatch.setattr(a, "_calc", lambda expr: Fraction(41))
    assert a.respond(PAPER + "存成 false.txt")["status"] == "error"
    assert not a.tools.listing() and not a.skills.stats()


@pytest.mark.parametrize(
    "text",
    [
        "請查文件「青禾筆記本」買 3 支，合計多少？存成 q.txt",
        "查文件「青禾筆記本」買 -2本，合計多少？存成 q.txt",
        "查文件「青禾筆記本」與「山嵐鉛筆」共 3 個多少元？存成 q.txt",
        "查文件「青禾筆記本」買 3 本，打折後合計多少？存成 q.txt",
        "先不要查文件「青禾筆記本」買 3 本合計多少元？存成 q.txt",
        "查文件「青禾筆記本」買 3 本合計多少元？存成 ../q.txt",
        "查文件「青禾筆記本」買 3 本，有預算和運費，最後剩下多少？存成 q.txt",
        "請解釋查文件「青禾筆記本」買3本存成 q.txt 的意思",
    ],
)
def test_unauthorized_or_ambiguous_no_write(api, tmp_path, text):
    a, _ = fixture(api, tmp_path, LM("寫入 q.txt"))
    assert a.respond(text)["status"] in {"clarify", "refused"}
    assert not a.tools.listing() and not a.skills.stats()


def test_shipping_balance_and_money(api, tmp_path):
    a, doc = fixture(api, tmp_path)
    doc.write_text("小卡 每張 2.15 元")
    r = a.respond("查文件「小卡」3張，另加運費 5.50 元，預算 6 元，餘額多少？")
    assert r["value"] == -5.95 and "餘額 -5.95 元" in r["reply"]
    assert any(t["tool"] == "reflect" for t in r["trace"])


def test_budget_controls_real_generations_without_authorizing_model(api, tmp_path):
    lm = LM("寫入 changed.md")
    a, _ = fixture(api, tmp_path, lm, max_calls=0)
    assert a.respond(PAPER)["value"] == 264
    assert not lm.calls
    assert a.respond("今天心情如何？")["status"] != "ok"
    assert not lm.calls
    b, _ = fixture(api, tmp_path, lm, mode="tools")
    assert b.respond(PAPER)["value"] == 264
    assert b.respond(PAPER)["value"] == 264
    assert len(lm.calls) == 2
    assert not b.tools.listing()
    with pytest.raises(ValueError):
        api.Agent10(lm, tmp_path, max_calls=3)


def test_same_session_returns_to_original_tools(api, tmp_path):
    a, _ = fixture(api, tmp_path)
    assert a.respond("依文件「青禾筆記本」買4本總共多少元？存成 a.md")["value"] == 192
    assert a.respond("那 2 本呢？")["value"] == 96
    assert "192" in a.tools.read("a.md")
    assert a.respond("12 * 3")["value"] == 36
    assert a.respond("查種子21自主重確認的總違規率")["value"] == 0
    assert a.respond("那外部重讀率呢？")["value"] == pytest.approx(60200 / 1436)
    assert a.respond("讀取 a.md")["status"] == "ok"
    assert a.respond("列出技能")["status"] == "ok"


@pytest.mark.parametrize(
    "suffix",
    [
        "預算 10 元，若夠請寫入 limit.txt",
        "等明天才寫入 tomorrow.txt",
        "運費每本 15 元，存成 note.txt",
        "每本加收配送費 10 元，存成 note.txt",
        "打九折後合計多少元？存為 note.txt",
        "請問這樣會寫入 q.txt 嗎？",
        "預算 500 元還剩多少，另有−10元，存成 minus.md",
    ],
)
def test_conditional_or_invalid_never_commits(api, tmp_path, suffix):
    a, _ = fixture(api, tmp_path)
    r = a.respond("查文件「青禾筆記本」2本，" + suffix)
    assert r["status"] in {"clarify", "refused"}
    assert not a.tools.listing()


@pytest.mark.parametrize(
    "amount",
    [
        "55 至 88 元",
        "55–88 元",
        "- 55 元",
        "約 55 元",
        "55 元起",
        "55 元，另收 15%",
        "55 元（不含稅）",
    ],
)
def test_no_guessed_unit_price(api, tmp_path, amount):
    a, doc = fixture(api, tmp_path)
    doc.write_text("碧玉石 每件 " + amount)
    r = a.respond("查文件「碧玉石」2件，合計多少元？存成 bill.txt")
    assert r["status"] == "clarify" and not a.tools.listing()


def test_inspection_clears_previous_and_invalid_counts_refused(api, tmp_path):
    a, _ = fixture(api, tmp_path)
    for message in ("那0本呢？", "那1234567本呢？"):
        a.respond("依文件「青禾筆記本」買4本總共多少元？")
        assert a.respond(message)["status"] == "clarify"
    a.respond(PAPER)
    a.respond("列出技能")
    assert a.respond("把上個結果寫入 old.txt")["status"] == "clarify"
    assert not a.tools.listing()


def test_finite_skill_lifetime_under_intervening_work(api, tmp_path):
    from benchmarks.tcfd.cycle10 import run

    log = run(tmp_path, LM())
    assert len(log["intervening"]) == 96
    assert not log["intervening"][-1]["skills"]
    assert [e["answer"]["usage"]["calls"] for e in log["timeline"]] == [1, 0, 0, 1, 0, 1]


def test_one_time_shipping_passes_per_unit_does_not(api, tmp_path):
    a, _ = fixture(api, tmp_path)
    r = a.respond("從手冊查『朝霧茶』2盒，加運費 15 元只收一次，含運共多少？")
    assert r["value"] == 195
    assert a.respond("查手冊『朝霧茶』2盒，單價含運，再加運費15元？")["status"] == "clarify"


def test_delivery_batch_is_not_a_second_product(api, tmp_path):
    a, _ = fixture(api, tmp_path)
    r = a.respond("依價目表，寄送一批共 5 盒「朝霧茶」，另加運費16元，共多少錢？")
    assert r["value"] == 466
    r = a.respond("依價目表，買 5 盒「朝霧茶」與三盒蛋糕，合計多少？")
    assert r["status"] == "clarify"
