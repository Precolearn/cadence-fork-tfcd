"""Build isolated Rust controls. The source tree, package and live library are never edited."""

import shutil
import subprocess
from pathlib import Path

from tfcd.artifacts import digest

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "native"
ACTOR = "adff73a3b2ba22cf22012f973d03a178215183dba2e2bcee73d62503c288093b"
# Last feedback belongs to its original context. Select today's context only after enqueue.
CUE = """        self.context = usize::from(matches!(tick, 160..=299 | 420..=559));
        self.count = self.count.max(self.context + 1);
"""
WRITES = "if wrong || self.ans.mode == 1 || self.votes(self.context, &self.last_key, enabled)[a] < 0.2"
ARMS = ("native", "cue", "cue_all", "cue_hot", "cue_all_hot")


def replace_one(source: str, needle: str, change: str) -> str:
    if source.count(needle) != 1:
        raise ValueError(f"expected a unique source site for {needle!r}")
    return source.replace(needle, change)


def controlled(source: str, arm: str, reverse: bool) -> str:
    if arm not in ARMS or type(reverse) is not bool:
        raise ValueError("unknown context intervention")
    if arm == "native":
        return source
    # Leave 'wrong' intact for arousal and the original local write policy.
    start = source.index("        if wrong {\n")
    end = source.index("        let mut obs =", start)
    source = replace_one(source, source[start:end], "")
    if reverse:
        site = "        let w = if fresh {"
        source = replace_one(source, site, CUE + site)
    if "_all" in arm:
        source = replace_one(source, WRITES, "let _ = enabled;")
    if arm.endswith("_hot"):
        start = source.index("        let mut result = self.hot[context]")
        end = source.index("\n    }", start)
        source = replace_one(
            source,
            source[start:end],
            "        let _ = enabled;\n        self.hot[context].votes(&key[..4])",
        )
    return source


def build(folder: Path, source: str, control: str | None = None) -> Path:
    """Use a new build directory for each variant, even for the unmodified comparison."""
    folder.mkdir()
    shutil.copytree(BASE / "src", folder / "src")
    for name in ("Cargo.toml", "Cargo.lock"):
        shutil.copyfile(BASE / name, folder / name)
    (folder / "src/actor.rs").write_text(source, encoding="utf8", newline="\n")
    if control is not None:
        (folder / "src/control.rs").write_text(control, encoding="utf8", newline="\n")
    subprocess.run(
        ["cargo", "build", "--quiet", "--release", "--locked", "--offline", "--target-dir", "target"],
        cwd=folder,
        check=True,
    )
    return (folder / "target/release/libtfcd_s1.so").resolve(strict=True)


def libraries(folder: Path) -> dict[tuple[str, bool], Path]:
    actor = BASE / "src/actor.rs"
    if digest(actor) != ACTOR:
        raise ValueError("the native actor changed, review this experiment")
    source = actor.read_text(encoding="utf8")
    base = build(folder / "native", source)
    result = {}
    for reverse in (False, True):
        for arm in ARMS:
            path = folder / (arm + ("_flip" if reverse else "_fixed"))
            result[arm, reverse] = (
                base if arm == "native" else build(path, controlled(source, arm, reverse))
            )
    return result
