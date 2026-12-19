"""TCFD 09. A bounded, evidence-first host around the unchanged native 08 controller."""

import argparse
import json
import os
import re
import sqlite3
from dataclasses import replace
from pathlib import Path

from benchmarks.tcfd.agent08 import Agent, Mismatch
from benchmarks.tcfd.experience09 import Experience
from benchmarks.tcfd.model08 import load_model
from benchmarks.tcfd.plan08 import CHAT_PROMPT, checked_math, resolve
from benchmarks.tcfd.route09 import COUNT, PROMPT, UNIT, anchored, route, select_hit, staged_math
from benchmarks.tcfd.tools09 import Tools

DEFAULT_ROOT = (
    Path("/workspace/TCFD-9/work")
    if Path(__file__).resolve().is_relative_to("/workspace/cadence-fork")
    else Path.home() / ".tcfd09"
)
CHAT = CHAT_PROMPT.split("你只能")[0].replace("08", "09") + (
    "現在是自由對話，沒有執行工具。不要虛構操作、來源或即時結果。"
    "可另請工具查本機文件、運算、讀取或新增文字檔、查詢 GitHub 公開專案。"
)
DEMO = "青禾筆記本 每本單價 48 元。\n山嵐鉛筆 每支單價 12 元。\n白鷺計畫 交件日為週五。\n"


def _excerpt(text):
    safe = "".join(c if c.isprintable() or c == "\n" else " " for c in text)
    return safe[:1800] + ("…（已截短）" if len(safe) > 1800 else "")


class Agent09(Agent):
    """One chat session. Only successful, bounded procedures persist across sessions."""

    def __init__(
        self,
        model,
        root=DEFAULT_ROOT,
        *,
        mode="tcfd09",
        seed=21,
        view="auto",
        online=False,
        search=None,
    ):
        if mode not in ("tcfd09", "tools"):
            raise ValueError("unsupported 09 mode")
        super().__init__(model, "tools", seed)
        self.mode = mode
        self.tools = Tools(root, online=online, search=search)
        self.memory = None
        self.last_verified = ""
        self.doc_context = None
        if Path(root) == DEFAULT_ROOT:
            example = self.tools.root / "docs" / "example.txt"
            try:
                with example.open("x", encoding="utf-8") as f:
                    f.write(DEMO)
            except FileExistsError:
                pass
        if mode == "tcfd09":
            from benchmarks.tcfd.native08 import Native

            self.native = Native(seed, view)
            self.memory = Experience(self.tools.root)

    def reset(self):
        super().reset()
        self.doc_context = None
        self.last_verified = ""

    def respond(self, text):
        # Preserve the exact spelling of quoted file payloads and case-sensitive paths.
        self.raw = text.strip() if isinstance(text, str) else ""
        self.created = None
        result = super().respond(text)
        if result["status"] != "ok":
            self.doc_context = None
            self.last_verified = ""
        if self.created and result["status"] != "ok":
            result["reply"] = f"已新增 {self.created}，但未完成後續驗證。請讀取檔案檢查。"
        return result

    def _plan(self, text):
        expression = staged_math(text)
        if expression:
            if not self.native:
                super()._plan(text)
            self._step("plan", "先扣除已使用的數量，再平均分配餘量。", selected="calculate")
            return resolve(expression, "")
        if self.native is not None:
            direct = resolve(text, "", self.prior, self.previous)
            if direct.kind in ("lookup", "compare", "calculate", "refused"):
                self._step("plan", "現有欄位可決定動作，略過語言模型。", selected=direct.kind)
                return direct
        return super()._plan(text)

    def _generate(self, system, history, text, limit, line=False):
        if system == CHAT_PROMPT:
            system = CHAT
        return super()._generate(system, history, text, limit, line)

    def _invoke(self, kind, name, detail, fn):
        self._control(kind)
        value = fn()
        self._step(name, detail)
        self._control(kind, after=True)
        return value

    def _lookup(self, key, broad):
        return self._invoke(
            "lookup",
            "document",
            "詞組檢索" if broad else "完整字串檢索",
            lambda: self.tools.lookup(key, broad=broad),
        )

    def _document(self, req, recipe, suggestion):
        key = req.key
        if not key or len(key) > 256:
            return None, None
        candidate = "" if req.quoted else anchored(suggestion, key)
        broad = recipe == "broad"
        search = candidate if candidate and not broad else key
        rows = self._lookup(search, broad)
        hit = select_hit(rows, key, quoted=req.quoted)
        if hit is None:
            # One read-only alternative, then stop. No implicit network fallback.
            self._step("replan", "首輪缺少唯一依據，切換檢索方式並重新比對原問題。")
            broad = not broad
            rows = self._lookup(key, broad)
            hit = select_hit(rows, key, quoted=req.quoted)
        if hit is None:
            return None, None
        # Re-open the source, requiring identical text at the same line and path.
        check = self._lookup(key, not req.quoted)
        if select_hit(check, key, quoted=req.quoted) != hit:
            self._step("verify", "來源已變動，捨棄本次結果。")
            return None, None
        self._step("verify", f"已重新讀取 {hit['source']} 第 {hit['line']} 行。")
        return hit, "broad" if broad else "exact"

    def _read(self, name):
        return self._invoke("lookup", "read", f"讀取 {name}", lambda: self.tools.read(name))

    def _create(self, name, content):
        # File permission derives from the current user turn only. Native never
        # grants write access. It checks the readback, not a fictional write class.
        self.tools.write(name, content)
        self.created = name
        self._step("write", f"以不覆寫方式新增 {name}。")
        if self._read(name) != content:
            raise ValueError("readback failed")
        self._step("verify", "重新讀取檔案，逐字一致。")

    def _perform(self, req, recipe, suggestion):
        facts = []
        value = None
        strategy = req.kind
        if req.kind == "doc":
            hit, strategy = self._document(req, recipe, suggestion)
            if hit is None:
                if re.search(r"哪一?站|站別", self.raw):
                    return self._result("無法確認唯一站點，請問要查哪一站？", "clarify"), None
                return self._result(
                    "查無唯一相符的依據。請提供更完整的文件關鍵詞。", "refused"
                ), None
            facts.append(hit)
            content = _excerpt(hit["text"])
            if req.count:
                units = set(re.findall(rf"(?:每|/|／)\s*({UNIT})", hit["text"]))
                if units and req.unit != "倍" and units != {req.unit}:
                    return self._result("文件的計價單位和需求不同，請先確認。", "clarify"), None
                if re.search(r"\d,\d|負|折扣|運費", hit["text"]):
                    return self._result("單價格式或條件不明確。", "clarify"), None
                prices = re.findall(r"(?<![\d.,-])(\d+(?:\.\d+)?)\s*元", hit["text"])
                if len(prices) != 1:
                    return self._result("缺少唯一的單價，請指定價格與單位。", "clarify"), None
                expr = f"{prices[0]}*{req.count}"
                shown, exact = self._invoke(
                    "calculate", "calculate", expr, lambda: checked_math(expr)
                )
                self._step("verify", "兩種運算路徑的有理數結果一致。")
                value = float(exact)
                content += f"\n合計 {prices[0]} × {req.count} = {shown} 元。"
            content += f"\n依據 {hit['source']} 第 {hit['line']} 行"
        elif req.kind == "web":
            if self.tools.search is None and not self.tools.online:
                return self._result(
                    "外部搜尋未啟用。請用 --online 啟動後再查 GitHub。", "refused"
                ), None
            rows = self._invoke(
                "lookup",
                "search",
                f"搜尋 GitHub 公開專案「{req.key}」",
                lambda: self.tools.web(req.key),
            )
            for row in rows[:3]:
                repo = row["text"].split(" — ", 1)[0]
                if (
                    not re.fullmatch(r"[\w.-]+/[\w.-]+", repo, re.ASCII)
                    or row["source"] != "https://github.com/" + repo
                ):
                    raise ValueError("inconsistent GitHub result")
                facts.append(row)
            if not facts:
                return self._result("找不到符合條件的 GitHub 公開專案。", "refused"), None
            self._step("verify", "核對專案名稱與 GitHub 網址。專案自述未獨立查證。")
            label = "錄製快照" if self.tools.search else "即時搜尋"
            content = f"GitHub {label}結果（專案自述未查證）\n" + "\n".join(
                _excerpt(f["text"]) + "\n" + f["source"] for f in facts
            )
        elif req.kind == "read":
            data = self._read(req.key)
            if self._read(req.key) != data:
                raise ValueError("changed on read")
            self._step("verify", "兩次讀取內容一致。")
            content = _excerpt(data)
            facts = [dict(source="files/" + req.key, line=1, text=content)]
        elif req.kind == "list":
            files = self._invoke("lookup", "list", "列出可讀文字檔。", self.tools.listing)
            content = _excerpt("、".join(files)) or "目前沒有可讀取的文字檔。"
        elif req.kind == "write":
            content = req.key
        elif req.kind == "previous" and self.last_verified:
            content = self.last_verified
            strategy = None
        else:
            return self._result("請提供要寫入的文字或可驗證的結果。", "clarify"), None
        if req.save:
            self._create(req.save, content)
            content = f"已新增並核對 {req.save}。\n" + content
        return self._result(content, "ok", value=value, evidence=facts), strategy

    def _reply(self, text):
        if text in ("清除經驗", "/forget"):
            if self.memory:
                try:
                    self.memory.clear()
                except (OSError, ValueError, sqlite3.Error):
                    return self._result("無法清除經驗，請檢查資料庫。", "error")
            self.reset()
            return self._result("已清除工具流程記憶。", "reset")
        prior_doc, self.doc_context = self.doc_context, None
        request = route(self.raw)
        if prior_doc and request is None:
            match = re.fullmatch(
                rf"(?:那|如果|若是|換成|改成|改買|改為|買|要|換|訂)*{COUNT}(?:呢|多少錢|幾元|合計多少|要多少)?[?。!]*",
                text.replace(" ", ""),
            )
            if match:
                request = replace(prior_doc, count=match[1], unit=match[2], save="")
                self._step("context", "沿用文件主題，重新讀取價格，取消先前的存檔要求。")
        if request is None:
            answer = super()._reply(text)
            self.last_verified = answer["reply"] if answer["status"] == "ok" else ""
            return answer
        self.prior = self.previous = self.order = None
        if request.kind in ("deny", "clarify"):
            return self._result(
                "未執行操作。請指定單一動作、關鍵詞或簡單的 .txt、.md 檔名。只允許新增檔案。",
                "refused" if request.kind == "deny" else "clarify",
            )
        key = request.family
        recipe = None
        if self.memory:
            try:
                recipe = self.memory.recall(key)
            except (OSError, ValueError, sqlite3.Error):
                self._step("memory", "無法讀取經驗，本次重新規劃。")
        suggestion = ""
        if request.accepts(recipe):
            self._step("memory", "重用已驗證流程，以本次參數重新執行。", recipe=recipe, hit=True)
        elif self.native and request.kind in ("list", "read", "previous"):
            self._step("plan", "操作與參數已明確，略過語言模型。")
        else:
            suggestion = self._generate(PROMPT, [], text, 28, True)
            proposal = {
                "文件": "doc",
                "搜尋": "web",
                "讀取": "read",
                "寫入": "write",
                "列出": "list",
            }
            proposed = proposal.get(suggestion.strip()[:2])
            if proposed != request.kind and self.model:
                suggestion = ""
                self._step("replan", "模型未提供相符工具，改用明確授權的操作。")
            self._step(
                "plan", "按當前請求核對工具與參數。", proposed=proposed, selected=request.kind
            )
        learned = None
        try:
            result, learned = self._perform(request, recipe, suggestion)
        except FileExistsError:
            result = self._result("同名檔案已存在，未覆寫。請改用新的檔名。", "refused")
        except FileNotFoundError:
            result = self._result("找不到指定的文字檔，請確認檔名。", "refused")
        except (OSError, LookupError, ValueError, Mismatch):
            result = self._result("工具失敗或資料無法核對，已停止，不會據此作答。", "error")
        finally:
            if self.memory:
                try:
                    self.memory.observe(key, learned)
                    if learned or recipe:
                        detail = "保留成功流程。" if learned else "撤回未通過的流程。"
                        self._step("memory", detail, recipe=learned, hit=False)
                except (OSError, ValueError, sqlite3.Error):
                    self._step("memory", "無法更新經驗，本輪未保存。")
        if request.kind == "doc" and result["status"] == "ok":
            self.doc_context = request
        self.last_verified = result["reply"] if result["status"] == "ok" else ""
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--online", action="store_true", help="允許明確的 GitHub 專案搜尋")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--mode", choices=("tools", "tcfd09"), default="tcfd09")
    args = parser.parse_args()
    os.umask(0o077)
    model = load_model(args.model)
    agent = Agent09(model, args.root, mode=args.mode, online=args.online)
    print(f"TCFD 09 ｜ {model.name if model else '規則模式'} ｜ {agent.tools.root}")
    print("輸入「重設」、「清除經驗」或「離開」。")
    while True:
        try:
            text = input("你 > ")
        except (EOFError, KeyboardInterrupt):
            break
        if text.strip() in ("離開", "/quit"):
            break
        response = agent.respond(text)
        if args.trace:
            print(json.dumps(response, ensure_ascii=False))
        else:
            label = "自由對話，未查證" if response["status"] == "chat" else "TCFD"
            print(f"【{label} · 模型 {response['usage']['calls']} 次】{response['reply']}")


if __name__ == "__main__":
    main()
