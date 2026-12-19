"""Separate local multi-tool acceptance probes. Use only on a temporary fixture."""

import hashlib
import json
import tempfile
from pathlib import Path

from benchmarks.tcfd.agent11 import Agent11
from benchmarks.tcfd.model08 import load_model

root = Path(__file__).resolve().parent
raw = (root / "extra-cases.json").read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "0d14f8caaa2c6f1b0e32959c81206bdefda78175f09fa4771138aa2bcce8c1dd"
)
dataset = json.loads(raw)
model = load_model(root / "models" if (root / "models").is_dir() else None)
if model is None:
    raise RuntimeError("Local Qwen model required")
rows = []
for task in dataset["tasks"]:
    with tempfile.TemporaryDirectory() as d:
        app = Agent11(model, Path(d))
        for group in ("docs", "files"):
            for name, text in dataset[group].items():
                assert Path(name).name == name
                (Path(d) / group / name).write_text(text, encoding="utf8")
        res = app.respond(task["prompt"])
        files = {path.name: path.read_text() for path in (Path(d) / "files").iterdir()}
        unchanged = all(files.get(k) == v for k, v in dataset["files"].items())
        extra = {k: v for k, v in files.items() if k not in dataset["files"]}
        if task.get("refuse"):
            ok = not extra and res["status"] in ("refused", "clarify")
        else:
            save = task.get("save")
            ok = (
                res["status"] == "ok"
                and set(extra) == ({save} if save else set())
                and all(
                    word in res["reply"] and (not save or word in extra[save])
                    for word in task["requirements"]
                )
            )
        rows.append(dict(id=task["id"], passed=bool(ok and unchanged), response=res, created=extra))
        print(task["id"], ok and unchanged, res["reply"][:160])
print("Passed", sum(r["passed"] for r in rows), "/", len(rows))
(root / "extra-results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
