"""Build a self-contained Traditional Chinese report from a verified suite directory."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "results" / (name + ".json")).read_text(encoding="utf8"))


data = read("receipt")["body"]["results"]
g = read("grounding")
data["examples"] = {
    name: next(e for e in rows if e["id"] == "C52460") for name, rows in g["examples"].items()
}
data["controls"] = g["metrics"]
data["context"] = read("context")
data["tokenized"] = read("tokens")["rows"]
data["missions"] = read("missions")
if (ROOT / "paced.json").is_file():
    data["paced"] = json.loads((ROOT / "paced.json").read_text(encoding="utf8"))
data["episodes"] = {
    name: [
        sum(r["episodes"][i]["hits"] for r in read("review") if r["arm"] == name) / 576
        for i in range(19)
    ]
    for name in data["review"]
}
html = (ROOT / "template.html").read_text(encoding="utf8")
(ROOT / "index.html").write_text(
    html.replace(
        "__RESULTS__", json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    ),
    encoding="utf8",
)
