"""Try the integrated learning loop without opening or modifying the user's store."""

import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd.journal import journal
from tfcd.lab import Lab


def main(book):
    cli = [sys.executable, "-m", "tfcd.lab", "--store", str(book)]
    rows = subprocess.check_output([*cli, "--learn", "48"], text=True).splitlines()
    first = json.loads(rows[-1])
    if first["event"]["action"] != "run" or first["physical_authority"]:
        raise RuntimeError(first["event"]["text"])
    print(f"累計 {len(rows)} 步。" + first["event"]["text"])
    print("例句", [(x["text"], x["path"]) for x in first["report"]["examples"][0]["examples"]])
    with journal(book) as j:
        a = Lab(j, 200)

        def op(kind, **fields):
            reply = a.apply(dict(action="home", op=kind, sha256=j.current.digest, **fields))
            if reply["physical_authority"] or reply["sha256"] != j.current.digest:
                raise RuntimeError("命令或記憶版本錯誤")
            return reply

        if j.current.digest != first["sha256"]:
            raise RuntimeError("讀到不同的記憶")
        op("name", rule=first["report"]["words"][0], name="交替")
        request = dict(text="交替兩次", edge=["???", "???", None, 16])
        report = op("plan", **request)["report"]
        print("原始資料中第一段", report["readings"][0]["first"])
        print(
            "限制到九次按鍵", op("plan", text="交替兩次", edge=["???", "???", None, 9])["report"]["text"]
        )
        op("redirect")
        trial = op("plan", **request)["report"]
        changed = op("test", token=trial["token"])
        print("暗中改接", changed["event"]["text"])
        if not changed["home"]["light"]["blocked"] or "token" in op("plan", **request)["report"]:
            raise RuntimeError("未擋下失準的方案")
        print("複查", op("verify")["event"]["text"])
        after = op("plan", **request)["report"]
        result = op("test", token=after["token"])
        print("重試", result["event"]["text"])
        if result["home"]["history"][0]["result"] != "done":
            raise RuntimeError("複查後仍未成功")
        expected = j.current.digest
    for line in subprocess.check_output(
        [*cli, "--ask", "自主 反例", "--ask", "自主 代價"], text=True
    ).splitlines():
        recalled = json.loads(line)
        if recalled["sha256"] != expected or recalled["keys"] or recalled["physical_authority"]:
            raise RuntimeError("查詢不應改變記憶或發出動作")
        print(recalled["text"])


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        main(Path(temp) / "example")
