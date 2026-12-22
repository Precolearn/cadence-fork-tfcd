"""Name one observed state and recognize it in a differently wired simulator."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .apparatus import KINDS, Device, teacher
from .atlas import PREFIX, Atlas, Conflict, Learner, align, condition, corresponding, question
from .continuity import Reserved
from .journal import Journal, initialize, journal
from .life import routine_name


def freeze(owner: Journal, graph: Atlas, word: str, elapsed: int) -> str:
    """Only the named first observation and the induced graph survive a restart."""
    if owner.current.data:
        raise ValueError("choose a new store for a different source")
    raw = json.dumps(
        dict(schema=1, word=routine_name(word), graph=graph.pack()),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
        allow_nan=False,
    ).encode()
    return owner.publish(elapsed, raw).digest


def thaw(owner: Journal, word: str) -> Atlas:
    d = json.loads(owner.current.data)
    if set(d) != {"schema", "word", "graph"} or d["word"] != routine_name(word) or d["schema"] != 1:
        raise ValueError("no matching demonstration")
    return Atlas.read(d["graph"])


def demonstrate(
    owner: Journal,
    seed: int,
    kind: str,
    word: str,
    *,
    source: bool,
    ask_once: bool = False,
    billing: Journal | None = None,
) -> dict[str, Any]:
    routine_name(word)
    if source and owner.current.data:
        raise ValueError("choose a new store for a different source")
    remembered = None if source else thaw(owner, word)
    device = Device(seed, 0 if source else 1, kind)
    window = Reserved(billing or owner, PREFIX, seed=seed, null_windows=True)
    result: dict[str, Any] = dict(
        kind=kind,
        word=word,
        physical_authority=False,
        source=source,
        generation=owner.current.generation,
        sha256=owner.current.digest,
    )
    try:
        agent = Learner.listen(window, device.read(), device.tap)
        result.update(prefix=agent.prefix, before=asdict(agent.graph.coverage))
        if not agent.authorized:
            return dict(result, status="no_evidence", text="沒有取得本輪介入證據，停止探路。")
        agent.survey(device.tap)
        graph = agent.graph
        result.update(after=asdict(graph.coverage), extra=agent.steps)
        if not graph.complete:
            return dict(result, status="partial", text="觀測尚未形成完整的雙重驗證圖，暫不推演。")
        if remembered is None:
            receipt = freeze(owner, graph, word, agent.prefix + agent.steps)
            result.update(generation=owner.current.generation, sha256=receipt)
            return dict(result, status="learned", text=f"已記住「{word}」首次出現的感測狀態和轉移關係。")
        candidates = align(remembered, graph)
        result.update(hypotheses=len(candidates))
        if not candidates:
            return dict(result, status="incompatible", text="找不到一致的整體對應，無法沿用名稱。")
        dest = corresponding(candidates, 0)
        if dest is None and ask_once:
            probe = question(candidates, 0)
            if probe is not None:
                shown = teacher(seed, kind, remembered.anchors[probe].astype(float) / 1000)
                noted = graph.locate(shown)
                candidates = condition(candidates, probe, noted)
                result.update(asked=probe, demonstrated=noted, remaining=len(candidates))
                if not candidates:
                    raise Conflict("demonstration disagrees with all structural hypotheses")
                dest = corresponding(candidates, 0)
        if dest is None:
            return dict(result, status="ambiguous", text="多個對應都符合觀測，無法唯一辨認目標。")
        keys = graph.route(agent.at, dest)
        if keys is None:
            raise Conflict("no path to a consistent target")
        pos = agent.at
        sequence = [pos]
        for k in keys:
            x = graph.locate(device.tap(k))
            if x != graph.edges[pos][k]:
                raise Conflict("contradiction while verifying route")
            sequence.append(x)
            pos = x
        if pos != dest:
            raise Conflict("did not reach corresponding state")
        return dict(
            result,
            status="matched",
            keys=keys,
            path=sequence,
            target=dest,
            text=f"由轉移關係推定「{word}」對應新裝置的第 {dest + 1} 個感測簇。模擬試走 {len(keys)} 步，逐步吻合。",
        )
    except Conflict as ex:
        return dict(result, status="conflict", reason=str(ex), text="觀測違背靜態轉移假設，停止試驗。")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--store", required=True, type=Path)
    p.add_argument("--kind", choices=KINDS, default="paired")
    p.add_argument("--seed", type=int, default=200)
    p.add_argument(
        "--ask-once",
        action="store_true",
        help="allow one external non-goal demonstration in ambiguous simulations",
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--learn", metavar="WORD")
    mode.add_argument("--seek", metavar="WORD")
    a = p.parse_args()
    if a.ask_once and a.learn is not None:
        p.error("use --ask-once only with --seek")
    if not 0 <= a.seed < 2**32:
        p.error("seed must be in [0, 2**32)")
    word = a.learn if a.learn is not None else a.seek
    try:
        routine_name(word)
        if a.learn is not None and not a.store.exists():
            a.store.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            initialize(a.store)
        with journal(a.store) as j:
            result = demonstrate(j, a.seed, a.kind, word, source=a.learn is not None, ask_once=a.ask_once)
            if "asked" in result:
                result["text"] = (
                    f"另請模擬教師指認來源第 {result['asked'] + 1} 簇，得到目標裝置第 {result['demonstrated'] + 1} 簇作為線索。"
                    + result["text"]
                )
    except (OSError, ValueError, RuntimeError) as err:
        p.error(str(err))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if result["status"] in ("learned", "matched") else 2


def compare(billing: Journal, seed: int, kind: str, ask: bool) -> dict[str, Any]:
    """Run a source/target experiment. Only paid ordinals outlive this isolated demo."""
    import tempfile

    if kind not in ("paired", "altered", "symmetric") or type(ask) is not bool:
        raise ValueError("unknown device comparison")
    with tempfile.TemporaryDirectory() as td:
        store = Path(td) / "maps"
        initialize(store)
        with journal(store) as local:
            a = demonstrate(local, seed, kind, "晨霧", source=True, billing=billing)
        b: dict[str, Any] = {}
        if a["status"] == "learned":
            with journal(store) as local:
                b = demonstrate(local, seed, kind, "晨霧", source=False, ask_once=ask, billing=billing)
    info = b or a
    msg = info["text"]
    if "asked" in info:
        msg = (
            f"模擬教師把第一台的第 {info['asked'] + 1} 簇對應到第二台的第 {info['demonstrated'] + 1} 簇。"
            + msg
        )
    return dict(
        kind="devices",
        text=msg,
        status=info["status"],
        left=a,
        right=b,
        keys=[],
        path=[],
        sha256=billing.current.digest,
        physical_authority=False,
    )


if __name__ == "__main__":
    raise SystemExit(main())
