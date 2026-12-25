"""Research-only 192-entry Rust layouts. Each library has its own temporary source and checkpoint."""

from pathlib import Path

from context_lock_build import ACTOR, BASE, build, replace_one

from tfcd.artifacts import digest

CONTROL = "e2f9411df8adc88a7aaac24d6d4b7260e5d5af53e360ce62f692bc3728aed6f9"
MAIN = "dual64"
LAYOUTS = {
    "native": (24, False, False),
    "dual24": (24, True, True),
    "original48": (48, False, False),
    "dual48": (48, True, True),
    "original64": (64, False, False),
    MAIN: (64, True, True),
    "margin64": (64, True, False),
    "fast64": (64, False, True),
}


def sources(variant: str) -> tuple[str, str]:
    size, margin, fast = LAYOUTS[variant]
    slots = 192 // size
    for name, expected in (("actor", ACTOR), ("control", CONTROL)):
        if digest(BASE / f"src/{name}.rs") != expected:
            raise ValueError("changed native sources")
    actor = (BASE / "src/actor.rs").read_text(encoding="utf8")
    control = (BASE / "src/control.rs").read_text(encoding="utf8")
    if size != 24:
        # Make only the contextual bank generic. Actor.fallback keeps the default 24.
        start = control.index("pub(crate) struct Hot {")
        stop = control.index("\n#[inline]\nfn inv_norm", start)
        ring = control[start:stop]
        if ring.count("24") != 9:
            raise ValueError("unexpected local ring layout")
        generic = replace_one(
            ring.replace("24", "N"), "struct Hot {", "struct Hot<const N: usize = 24> {"
        )
        control = replace_one(
            control, ring, replace_one(generic, "impl Hot {", "impl<const N: usize> Hot<N> {")
        )
        for a, b in (
            ("hot: [Hot; 8]", f"hot: [Hot<{size}>; {slots}]"),
            ("hot: [Hot::ZERO; 8]", f"hot: [Hot::ZERO; {slots}]"),
            ("self.count < 8", f"self.count < {slots}"),
            ("&mut self.count, 8", f"&mut self.count, {slots}"),
            ("&mut self.context, 7", f"&mut self.context, {slots - 1}"),
            ("impl Hot {", "impl<const N: usize> Hot<N> {"),
            ("&mut self.size, 24", "&mut self.size, N as u64"),
            ("&mut self.next, 23", "&mut self.next, (N - 1) as u64"),
            ("self.size < 24", "self.size < N"),
        ):
            actor = replace_one(actor, a, b)
    if margin:
        actor = replace_one(
            actor,
            "let wrong = if reward {",
            "let limit = if self.slow < 0.03 { 0.2 } else { 1.0 };\n        let wrong = if reward {",
        )
        actor = replace_one(actor, "self.last_votes[a] < -0.2", "self.last_votes[a] < -limit")
        actor = replace_one(actor, "self.last_votes[a] > 0.2", "self.last_votes[a] > limit")
    if fast:
        actor = replace_one(
            actor,
            "        if wrong {\n",
            "        if wrong && (self.slow < 0.03 || self.fast >= 1.1) {\n",
        )
    return actor, control


def compile_variant(directory: Path, name: str) -> Path:
    return build(directory / name, *sources(name))
