"""Teach event names and test the consequences of a correction in a private example."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from tfcd.home import Home
from tfcd.journal import initialize, journal


def demo(root):
    initialize(root)
    with journal(root) as owner:
        lab = Home(owner, 200, root)
        progress = lab.apply(dict(action="scene", op="open"))

        def do(op, **values):
            nonlocal progress
            progress = lab.apply(
                dict(
                    action="scene", op=op, source="sample", version=progress["version"], index=1, **values
                )
            )
            return progress

        def point(word, cell):
            m = do("point", word=word, cell=cell)["memory"]
            fact = next(x for x in m["names"] if x["word"] == word)
            return dict(word=word, status=fact["status"], count=fact["count"])

        def search(long, *terms):
            a = do("find", names=list(terms), big=long)["answer"]
            return dict(
                terms=terms,
                order=a["term"],
                candidates=a["choices"],
                cell=a["focus"],
                decision=a["status"],
            )

        def speak(**info):
            print(json.dumps(info, ensure_ascii=False))

        p = do("study", count=32)
        speak(lessons=p["scene"]["learned"], next_task=p["scene"]["practice"]["words"])
        speak(steps=do("check")["scene"]["practice"]["check"])
        for word, positions in (("晨星", (1, 19)), ("晚風", (4, 22))):
            for cell in positions:
                speak(**point(word, cell))
        first = search(False, "晨星")
        speak(**first)
        speak(**search(True, "晚風"))
        speak(**search(True, "晨星", "晚風"))
        speak(**point("晨星", 11))
        speak(**search(False, "晨星"))
        do("undo", word="晨星")
        again = search(False, "晨星")
        if again != first:
            raise RuntimeError("unexpected correction")
        speak(after_correction=again)
    with journal(root) as owner:
        reopened = Home(owner, 200, root).apply(dict(action="scene", op="open"))
        if progress["version"] != reopened["version"] or progress["memory"] != reopened["memory"]:
            raise RuntimeError("different journal")
        speak(reopened=reopened["scene"]["learned"], physical_authority=False)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        demo(Path(folder) / "example")
