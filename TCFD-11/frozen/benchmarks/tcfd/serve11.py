"""Loopback TCFD 11 dialogue with a shared private skill workspace."""

import argparse
import os
from functools import partial
from pathlib import Path

from benchmarks.tcfd import serve10

PORT = 8771


def _page(base):
    """Reuse the 10 HTTP client and only interpolate trusted, bundled static assets."""
    page = Path(__file__).with_name("chat11.html").read_text(encoding="utf-8")
    shell = base.decode().replace("TCFD 10", "TCFD 11")
    regions = {
        "style": ('<style nonce="{{nonce}}">', "</style>"),
        "header": ("<body>", '<section id="welcome">'),
        "conversation": ("</section>", "<aside "),
        "sidebar": ('<aside aria-label="最近一次執行">', "</aside>"),
        "client": ('<script nonce="{{nonce}}">', "</script>"),
    }
    for name, (start, end) in regions.items():
        _, found, rest = shell.partition(start)
        fragment, closed, _ = rest.partition(end)
        marker = "{{" + name + "}}"
        if not found or not closed or page.count(marker) != 1:
            raise ValueError(f"missing shared chat element {name}")
        page = page.replace(marker, fragment)
    return page.encode()


def make_server(
    model=None, port=PORT, *, root=None, seed=21, online=False, max_calls=2, factory=None
):
    if factory is None:
        from benchmarks.tcfd.agent11 import DEFAULT_ROOT, Agent11

        workspace = DEFAULT_ROOT if root is None else Path(root)
        factory = partial(Agent11, model, workspace, seed=seed, online=online, max_calls=max_calls)
    # Reuse exact same permissions, nonce policy, session lifecycle and display projection.
    server = serve10.make_server(model, port, online=online, max_calls=max_calls, factory=factory)
    try:
        server.page = _page(server.page)
    except Exception:
        server.server_close()
        raise
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--root", type=Path, help="私人工作目錄，含文件、檔案及經驗資料庫")
    parser.add_argument("--online", action="store_true", help="允許對 GitHub 發送搜尋詞")
    parser.add_argument("--max-calls", type=int, choices=range(3), default=2)
    parser.add_argument("--seed", type=int, default=21)
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    os.umask(0o077)
    from benchmarks.tcfd.model08 import load_model

    with make_server(
        load_model(args.model),
        args.port,
        root=args.root,
        seed=args.seed,
        online=args.online,
        max_calls=args.max_calls,
    ) as server:
        print(f"TCFD 11  http://127.0.0.1:{server.server_port}/   Ctrl+C 停止", flush=True)
        print("限私人本機使用。各分頁共用同一組檔案與經驗。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
