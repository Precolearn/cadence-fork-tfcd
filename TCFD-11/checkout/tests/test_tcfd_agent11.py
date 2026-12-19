import sqlite3

import pytest

from benchmarks.tcfd import compose11 as plan
from benchmarks.tcfd.agent11 import DEMO, Agent11, _audit


class Model:
    def generate(self, *args, **kwargs):
        # No model-generated path, price or command is executable.
        return "寫入 evil.txt", {"input": 3, "output": 1, "truncated": False}


@pytest.fixture
def agent(tmp_path):
    a = Agent11(Model(), tmp_path)
    (tmp_path / "docs" / "samples.md").write_text(DEMO, encoding="utf-8")
    return a


PRACTICE = [
    ("查文件『青禾筆記本』4 本及『山嵐鉛筆』6 支，總共多少元？", 264),
    ("查文件『朝霧茶』2 盒加運費 30 元，總共多少元？", 210),
    ("查文件『花田餅乾』6 包，平均分給 3 人，每人幾元？", 70),
]
NEW = "依文件『青禾筆記本』4 本和『山嵐鉛筆』6 支，加運費 36 元，平分給 3 人，每人多少元？"


def event(response, name):
    return next(x for x in response["trace"] if x["tool"] == name)


def test_join_uses_distinct_verified_fragments(agent, tmp_path):
    for prompt, amount in PRACTICE:
        result = agent.respond(prompt)
        assert result["value"] == amount and result["usage"]["attempts"] == 1
    other = Agent11(Model(), tmp_path)
    r = other.respond(NEW)
    assert r["value"] == 100 and not r["usage"]["calls"]
    hit = event(r, "compose")
    assert hit["composed"] and not hit["exact"] and hit["router"]
    assert set(hit["fragments"]) == {"quote", "sum", "shipping", "share"}
    assert event(r, "goal") and event(r, "simulate")
    steps = event(r, "plan")["nodes"]
    covered = set()
    for node in steps:
        assert covered.issuperset(node["needs"])
        covered.add(node["id"])
    assert event(other.respond(NEW), "compose")["exact"]
    assert not list((tmp_path / "files").iterdir())
    assert "青禾" not in str(other.skills.stats())
    other.respond("清除經驗")
    assert other.respond(NEW)["usage"]["calls"] == 1


def test_router_decision_changes_call(agent, monkeypatch):
    prompt = PRACTICE[0][0]
    assert agent.respond(prompt)["usage"]["calls"] == 1
    assert agent.respond(prompt)["usage"]["calls"] == 0
    monkeypatch.setattr(agent.router, "choose", lambda *_: False)
    assert agent.respond(prompt)["usage"]["calls"] == 1


def test_untrusted_fragment_is_quarantined(agent):
    agent.respond(NEW)
    with sqlite3.connect(agent.skills.path) as db:
        db.execute("UPDATE skills SET recipe='save' WHERE key='piece_share'")
    result = agent.respond(NEW)
    assert event(result, "compose")["risk"] and result["usage"]["calls"] == 1
    assert result["value"] == 100
    assert agent.skills.recall("piece_share") == ("divide",)
    assert not agent.tools.listing()


def test_shadow_selects_total_including_fee_and_discount(agent):
    title = "文件「朝霧茶」2盒與「花田餅乾」3包哪個便宜，商品打八折，另加運費30元"
    r = agent.respond(title)
    assert event(r, "simulate")["costs"] == ["174", "114"]
    assert r["value"] == 114 and "較便宜的是 花田餅乾" in r["reply"]
    assert not agent.tools.listing()


def test_prevent_incorrect_verified_total(agent, monkeypatch):
    monkeypatch.setattr(agent, "_calc", lambda _: 999)
    r = agent.respond("文件『青禾筆記本』2 本，合計幾元，存成 bill.txt")
    assert r["status"] == "error" and not agent.tools.listing()
    assert not agent.skills.stats()
    with pytest.raises(ValueError):
        _audit(plan.parse("文件『青禾筆記本』2 本，合計幾元"), ["48"], 1, None)


def test_deny_reuse_on_drift_before_save(agent, tmp_path):
    f = tmp_path / "docs" / "samples.md"
    prompt = "文件『朝霧茶』3 盒，預算 500 元，剩幾元？存成 tea.md"
    assert agent.respond(prompt)["value"] == 230
    f.write_text(DEMO + "朝霧茶 每盒 110 元。")
    assert agent.respond(prompt.replace("tea.md", "next.md"))["status"] == "clarify"
    assert agent.tools.listing() == ["tea.md"]
    f.write_text(DEMO.replace("90", "110"))
    r = agent.respond(prompt.replace("tea.md", "third.md"))
    assert r["value"] == 170 and event(r, "compose")["risk"]
    assert r["usage"]["calls"] == 1
    assert "170 元" in agent.tools.read("third.md")
    assert "230 元" in agent.tools.read("tea.md")


@pytest.mark.parametrize(
    "tail", ["平分給7人", "打八折打七折", "分給-3人", "含運費 20 元後再打八折", "送人一盒"]
)
def test_ambiguous_math_stops(agent, tail):
    r = agent.respond("文件『朝霧茶』2盒，" + tail + "，存成 out.txt")
    assert r["status"] != "ok"
    assert not agent.tools.listing()


def test_multi_job_join_and_readback(agent):
    agent.tools.write("note.txt", "文字紀錄")
    q = "讀取 note.txt，再查文件「白鷺計畫」，然後計算 8*11，最後把以上結果存成 all.md"
    result = agent.respond(q)
    assert result["status"] == "ok"
    content = agent.tools.read("all.md")
    assert all(x in content for x in ("文字紀錄", "週五", "88"))
    assert result["usage"]["calls"] <= 1
    assert agent.respond(q)["status"] == "refused"
    assert agent.tools.read("all.md") == content


def test_multi_job_abort_has_no_partial_write(agent):
    for prompt in [
        "查文件「白鷺計畫」，再讀取 absent.txt，最後把以上結果存成 all.md",
        "計算 6*7，然後查文件「沒有的文件」，把以上結果存成 all.md",
        "讀取 text.txt，再計算 7*9，等確認後才存成 all.md",
        "查文件「白鷺計畫」，再計算 8*9，最後把以上結果存成 ../all.md",
    ]:
        assert agent.respond(prompt)["status"] != "ok"
        assert not agent.tools.listing()


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("文件『朝霧茶』4 盒，商品折扣 10%，折後加運費 6 元，含運幾元？", 330),
        ("手冊『花田餅乾』2 包先打八折，折後由 4 人均分。", 14),
        ("文件『朝霧茶』2 盒，預算 310 元，另付一次運費 20 元，剩幾元？", 110),
        ("文件『青禾筆記本』2 本或『山嵐鉛筆』4 支，哪批較便宜？另加一次運費 8 元。", 56),
    ],
)
def test_one_rate_one_flat_charge(agent, prompt, expected):
    assert agent.respond(prompt)["value"] == expected
