"""Private TCFD 10 loopback chat. Only the local operator sets tools and model limits."""

import argparse
import json
import os
from functools import partial
from pathlib import Path

from benchmarks.tcfd import serve09

PORT = 8770


def _page(base, max_calls):
    """Share the 09 layout, safe DOM helpers and transport without changing its receipt."""
    page = Path(__file__).with_name("chat10.html").read_text(encoding="utf-8")
    shell = base.decode().replace("TCFD 09", "TCFD 10")
    # These named regions are static assets. Fail at startup on 09 template drift.
    regions = {
        "css": ('<style nonce="{{nonce}}">', "</style>"),
        "header": ("<body>", '<section id="welcome">'),
        "conversation": ("</section>", "<aside "),
        "ui": ('<script nonce="{{nonce}}">', "function show(data)"),
        "transport": ("async function submit(reset) {", "</script>"),
    }
    for name, (start, end) in regions.items():
        _, found, rest = shell.partition(start)
        fragment, closed, _ = rest.partition(end)
        marker = "{{" + name + "}}"
        if not found or not closed or page.count(marker) != 1:
            raise ValueError(f"missing chat template region {name}")
        page = page.replace(marker, fragment)
    return page.replace("{{max_calls}}", str(max_calls)).encode()


def make_server(
    model=None, port=PORT, *, root=None, seed=21, online=False, max_calls=2, factory=None
):
    if type(max_calls) is not int or max_calls not in range(3):
        raise ValueError("expected an integer limit of 0, 1 or 2")
    if factory is None:
        from benchmarks.tcfd.agent10 import DEFAULT_ROOT, Agent10

        workspace = DEFAULT_ROOT if root is None else Path(root)
        factory = partial(Agent10, model, workspace, seed=seed, online=online, max_calls=max_calls)
    server = serve09.make_server(model, port, online=online, factory=factory)
    try:
        server.page = _page(server.page, max_calls)
        server.info = json.dumps(dict(json.loads(server.info), max_calls=max_calls)).encode()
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
        print(f"TCFD 10  http://127.0.0.1:{server.server_port}/   Ctrl+C 停止", flush=True)
        print("限私人本機使用。各分頁共用同一組檔案與經驗。", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
