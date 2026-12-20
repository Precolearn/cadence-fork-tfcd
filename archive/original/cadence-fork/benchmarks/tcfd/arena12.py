"""Run one witnessed TCFD 12 game. The browser is never a spending authority."""

import argparse
import getpass
import json
import os
import re
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import chess

from benchmarks.tcfd import chess12 as rules
from benchmarks.tcfd import grok12

SELF = "TCFD 12 (32)"
AGENT = "Codex subagent"
MAX_CALLS = 200
ERRORS = {
    "config": "請在環境設定填入 XAI_API_KEY",
    "auth": "xAI 拒絕金鑰，請檢查授權",
    "denied": "請檢查 api.x.ai 連線權限與帳戶額度",
    "model": "請確認模型支援文字對話且帳戶有權使用",
    "rate": "xAI 限流",
    "network": "連線中斷或逾時，請求可能已計費",
    "server": "服務暫時無法回應",
    "invalid": "未收到一手合法著法",
    "budget": "已達本局請求上限",
    "stopped": "已停止，保留最後確認的棋局",
    "limit": "已達安全手數上限",
    "failed": "執行失敗，請檢查最近存檔",
}


def write(path, content):
    """Same-directory durable rename. Never serve a half-written ledger."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(content.encode("utf-8"))
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(tmp, path)
            if os.name == "posix":
                fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def exclusive(folder):
    """Release the OS lock on exit or crash. A spectator never holds this lock."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (folder / "writer.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise ValueError("已有程序正在對弈，無法再開一局。") from None
        yield


def load(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["version"] != 1:
        raise ValueError("unknown record")
    if data.get("opponent") not in (None, "agent") or (
        data.get("opponent") == "agent" and data["model"] is not None
    ):
        raise ValueError("incompatible opponent")
    if data["model"] is not None:
        grok12.validate_model(data["model"])
    if type(data["cap"]) is not int or bool(data["cap"]) != bool(data["model"]):
        raise ValueError("invalid cap")
    if not 0 <= len(data["requests"]) <= data["cap"] <= MAX_CALLS:
        raise ValueError("invalid budget")
    board = chess.Board()
    accepted = []
    for call in data["requests"]:
        if type(call["ply"]) is not int or call["status"] not in (
            *ERRORS,
            "ok",
            "pending",
            "unknown",
        ):
            raise ValueError("invalid call")
        if call["ply"] % 2 or not 2 <= call["ply"] <= len(data["moves"]) + 1:
            raise ValueError("invalid request index")
        if call["status"] == "ok":
            accepted.append(call["ply"])
    for row in data["moves"]:
        rules.play(board, row["uci"])
    if data["model"] is not None:
        if accepted != list(range(2, board.ply() + 1, 2)):
            raise ValueError("missing successful requests")
    elif data["requests"]:
        raise ValueError("invalid local record")
    return data, board


def label(data):
    if data.get("opponent") == "agent":
        return AGENT
    return f"Grok {data['model']}" if data["model"] else SELF


def _black(data, board, save, pause):
    """Charge before transport. A restart never silently reuses a reserved call."""
    correction = False
    for attempt in range(3):
        if len(data["requests"]) >= data["cap"]:
            return pause("budget")
        call = dict(ply=board.ply() + 1, status="pending", at=time.time())
        data["requests"].append(call)
        save("request")
        try:
            move = grok12.request_move(board.copy(), data["model"], correction=correction)
        except grok12.GrokError as exc:
            call["status"] = exc.code
            if exc.code not in ("rate", "invalid") or attempt == 2:
                return pause(exc.code)
            if len(data["requests"]) >= data["cap"]:
                return pause("budget")
            correction = correction or exc.code == "invalid"
            delay = max(2 ** (attempt + 1), exc.retry_after or 0)
            if delay > 60:
                return pause(exc.code)
            save("retry", exc.code)
            time.sleep(delay)
        else:
            call["status"] = "ok"
            return move


def run(folder, *, model=None, cap=0, resume=False, delay=0, opening=None):
    if model is not None:
        grok12.validate_model(model)
        if type(cap) is not int or not 1 <= cap <= MAX_CALLS:
            raise ValueError("請指定整局請求上限（1 至 200）。")
        if not re.fullmatch(r"[!-~]{1,4096}", os.environ.get("XAI_API_KEY", "")):
            raise grok12.GrokError("config")
    elif cap:
        raise ValueError("本機局無需請求額度。")
    folder = Path(folder)
    with exclusive(folder):
        ledger = folder / "match.json"
        pgn = folder / "game.pgn"
        white = None
        if resume:
            if opening or ledger.is_symlink():
                raise ValueError("續局不能更換開局。")
            data, board = load(ledger)
            if data.get("opponent") == "agent":
                raise ValueError("子代理棋局請使用 duel12 續局。")
            if model != data["model"] or cap < len(data["requests"]):
                raise ValueError("續局需相同模型，總上限不能低於已使用次數。")
            data["cap"] = cap
            for call in data["requests"]:
                if call["status"] == "pending":
                    call["status"] = "unknown"
        else:
            if any(p.exists() or p.is_symlink() for p in (ledger, pgn, folder / "judge.json")):
                raise ValueError("已有紀錄。續局請指定 --resume，新局請改用未使用的目錄。")
            board = chess.Board()
            data = dict(version=1, model=model, cap=cap, moves=[], requests=[])
            if opening:
                board, seed, _ = rules.resume(opening)
                if seed != 21 or board.ply() != 1:
                    raise ValueError("只可載入種子 21 的首步。")
                white = rules.Player(21)
                if white.choose(chess.Board()) != board.peek():
                    raise ValueError("存檔與 TCFD 12 首步不符。")
                data["moves"].append(
                    dict(uci=board.peek().uci(), seconds=None, leaves=white.last["leaves"])
                )

        def save(state, reason=None):
            data.update(state=state, reason=reason, updated=time.time())
            write(ledger, json.dumps(data, ensure_ascii=False, indent=2) + "\n")

        def publish():
            write(pgn, rules.pgn(board, black=label(data)))

        def pause(reason):
            save("paused", reason)
            print(ERRORS[reason], flush=True)

        if rules.outcome(board):
            publish()
            save("over")
            return data

        save("loading")
        publish()
        try:
            white = white or rules.Player(21)
            black = None if model else rules.Player(32)
            while not rules.outcome(board):
                if board.ply() >= rules.MAX_PLIES:
                    pause("limit")
                    return data
                started = time.monotonic()
                player = white if board.turn else black
                leaves = None
                if player:
                    save("thinking")
                    move = player.choose(board.copy())
                    leaves = player.last["leaves"]
                else:
                    move = _black(data, board, save, pause)
                    if move is None:
                        return data
                spent = time.monotonic() - started
                san = board.san(move)
                rules.play(board, move.uci())
                data["moves"].append(dict(uci=move.uci(), seconds=round(spent, 5), leaves=leaves))
                save("over" if rules.outcome(board) else "moved")
                publish()
                print(f"{board.ply():3d}  {san:8}  {spent:.2f} s", flush=True)
                if delay and data["state"] != "over":
                    time.sleep(delay)
        except (KeyboardInterrupt, Exception) as exc:
            # Re-read the last committed transaction if interrupted between mutation and save.
            data, board = load(ledger)
            if data["state"] != "over":
                pause("stopped" if isinstance(exc, KeyboardInterrupt) else "failed")
            raise
        return data


def _select(args):
    if not os.environ.get("XAI_API_KEY"):
        if not sys.stdin.isatty():
            raise grok12.GrokError("config")
        os.environ["XAI_API_KEY"] = getpass.getpass("本機輸入 xAI 金鑰（僅此程序） > ")
    model = args.model or os.getenv("XAI_MODEL")
    if args.resume and not model:
        model = load(args.dir / "match.json")[0]["model"]
    if not model:
        models = grok12.list_models()
        if not models:
            raise grok12.GrokError("model")
        for number, name in enumerate(models, 1):
            print(number, name)
        choice = int(input("請選擇可用的 Grok 文字模型編號 > "))
        if not 1 <= choice <= len(models):
            raise ValueError("無效的模型編號。")
        model = models[choice - 1]
    grok12.validate_model(model)
    if args.max_requests is None:
        print(f"將發送棋譜給 xAI 的 {model}，依實際用量收費。")
        args.max_requests = int(input("本局累計請求上限 1–200（含重試） > "))
    return model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--grok", action="store_true", help="使用 xAI，可能產生費用")
    mode.add_argument("--self-play", action="store_true", help="本機種子 21 對 32")
    parser.add_argument("--dir", type=Path, help="每局專用目錄")
    parser.add_argument("--opening", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--model")
    parser.add_argument("--delay", type=float, default=0.7, help="手間等待秒數")
    parser.add_argument("--engine", type=Path, help="賽後 Stockfish 路徑")
    parser.add_argument("--show", action="store_true", help="啟動本機觀戰頁")
    parser.add_argument("--port", type=int, default=8774)
    args = parser.parse_args(argv)
    if not 0 <= args.delay <= 60 or not 1 <= args.port <= 65535:
        parser.error("請檢查埠與等待時間。")
    if args.self_play and (args.model or args.max_requests is not None):
        parser.error("本機局不接受模型或付費額度。")
    args.dir = args.dir or Path("match" if args.grok else "demo")
    viewer = None
    try:
        model = _select(args) if args.grok else None
        if args.show:
            from benchmarks.tcfd.watch12 import launch

            viewer = launch(args.dir, args.port)
        data = run(
            args.dir,
            model=model,
            cap=args.max_requests or 0,
            resume=args.resume,
            delay=args.delay,
            opening=args.opening,
        )
        if data["state"] == "over":
            from benchmarks.tcfd.judge12 import evaluate, find_engine

            print("終局", args.dir / "game.pgn", flush=True)
            try:
                engine = find_engine(args.engine)
            except FileNotFoundError:
                engine = None
            if engine:
                report = evaluate(args.dir / "game.pgn", engine)
                write(
                    args.dir / "judge.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n"
                )
                print("覆盤完成", args.dir / "judge.json", flush=True)
            else:
                print("尚未設定 Stockfish，已保存棋局供稍後覆盤。")
        if viewer:
            print("觀戰頁保留中，按 Ctrl+C 離開。", flush=True)
            viewer.join()
        return 0 if data["state"] == "over" else 2
    except grok12.GrokError as exc:
        print(ERRORS[exc.code], file=sys.stderr)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, EOFError) as exc:
        print(f"已停止。{exc}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
