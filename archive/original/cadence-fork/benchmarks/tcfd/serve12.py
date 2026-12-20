"""Private TCFD 12 chat. Reuse the tested 09 server and the 10/11 chat layout."""

import argparse
import json
import os
from functools import partial

from benchmarks.tcfd import serve09, serve10, serve11
from benchmarks.tcfd.agent12 import DEFAULT_ROOT, Agent12
from benchmarks.tcfd.model08 import load_model

PORT = 8773
DEMOS = (
    ("合計入場", "將「晨班入場」和「午後入場」相加"),
    ("合併再均分", "將「晨班入場」和「午後入場」相加；平均分給 6 人"),
    ("相減再相乘", "從「晨班入場」扣除「午後入場」；乘以 3"),
    ("套用上限", "將「晨班入場」和「午後入場」相加；再取「禮堂容量」為上限"),
)


def _page(base, limit):
    shell = serve11._page(serve10._page(base, limit)).decode()
    shell = shell.replace("TCFD 11", "TCFD 12").replace("TCFD / 11", "TCFD / 12")
    start, end = (
        shell.index('<p class="sub">', shell.index('id="welcome"')),
        shell.index('<div class="rows">', shell.index('id="welcome"')),
    )
    examples = "".join(
        f"<button data-prompt disabled><b>{i:02}</b><span><strong>{title}</strong>"
        f"<span>{question}</span></span></button>"
        for i, (title, question) in enumerate(DEMOS, 1)
    )
    intro = (
        '<p class="sub">用引號標示文件欄位，以分號分開步驟。'
        "Cadence 會預測運算，請核對顯示的算式是否符合原意。</p>"
    )
    shell = shell[:start] + intro + '<div class="examples">' + examples + "</div>" + shell[end:]
    shell = shell.replace(
        '["compose","技能組合"]', '["semantic","語意選擇"], ["compose","技能組合"]'
    )
    shell = shell.replace(
        '"02":"運費", "03":"平分", "04":"組合"', '"02":"均分", "03":"相乘", "04":"上限"'
    )
    return shell.encode()


def make_server(model=None, port=PORT, *, root=DEFAULT_ROOT, seed=21, online=False, max_calls=3):
    if type(max_calls) is not int or not 0 <= max_calls <= 3:
        raise ValueError("invalid budget")
    factory = partial(Agent12, model, root, seed=seed, online=online, max_calls=max_calls)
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
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--model")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--max-calls", type=int, choices=range(4), default=3)
    opts = vars(parser.parse_args())
    os.umask(0o077)
    opts["model"] = load_model(opts["model"])
    with make_server(**opts) as server:
        print(f"TCFD 12  http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
