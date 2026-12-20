"""Qwen3 local generation. No network, model-authored code, or tool authority."""

import hashlib
import threading
from pathlib import Path

from benchmarks.tcfd import weights08

CONTEXT = 4096


def _clean(text):
    # Escape chat control tokens in *all* conversation fields.
    return text.replace("<|", "＜|").replace("|>", "|＞").replace("\0", "")


def prompt(system, history, text):
    messages = [("system", system)]
    for user, response in history:
        messages.extend((("user", user), ("assistant", response)))
    messages.append(("user", text))
    return (
        "".join(f"<|im_start|>{role}\n{_clean(message)}<|im_end|>\n" for role, message in messages)
        + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


class LocalQwen:
    name = "Qwen3-0.6B · Q4_K_M"

    def __init__(self, path: Path):
        if path.stat().st_size != weights08.SIZE:
            raise ValueError("模型長度與 Qwen3-0.6B 指定版本不符。")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != weights08.SHA256:
            raise ValueError("模型 SHA-256 不符。")
        from llama_cpp import Llama
        from opencc import OpenCC

        self.digest = digest
        self.engine = Llama(
            model_path=str(path),
            n_ctx=CONTEXT,
            n_threads=3,
            n_threads_batch=3,
            n_batch=512,
            n_gpu_layers=0,
            seed=8,
            verbose=False,
        )
        self.lock = threading.Lock()
        self.convert = OpenCC("s2t").convert

    def clear_cache(self):
        with self.lock:
            self.engine.reset()

    def generate(self, system, history, text, limit, *, line=False):
        previous = list(history)[-6:]
        with self.lock:
            while True:
                inp = prompt(system, previous, text)
                tokens = self.engine.tokenize(inp.encode(), add_bos=False, special=True)
                if len(tokens) + limit <= CONTEXT - 2:
                    break
                if not previous:
                    raise ValueError("輸入超過上下文上限。")
                previous.pop(0)
            stop = ["<|im_end|>", "<|endoftext|>", "<|im_start|>", "<think>"]
            if line:
                stop.append("\n")
            result = self.engine.create_completion(
                tokens,
                temperature=0,
                top_k=1,
                repeat_penalty=1.0,
                max_tokens=limit,
                seed=8,
                stop=stop,
                echo=False,
            )
            choice = result["choices"][0]
            text = self.convert(choice["text"].strip())
            if "</think>" in text:
                text = text.split("</think>")[-1].strip()
            safe = "".join(c for c in text if c.isprintable() or c in "\n\t")
            return safe, {
                "input": result["usage"]["prompt_tokens"],
                "output": result["usage"]["completion_tokens"],
                "turns": len(previous),
                "truncated": choice["finish_reason"] == "length",
            }


def load_model(path=None):
    if path is not None:
        file = Path(path)
        return LocalQwen(file / weights08.MODEL if file.is_dir() else file)
    for directory in (
        Path.cwd() / "models",
        Path.cwd().parent / "models",
        Path("/workspace/TCFD-8/models"),
    ):
        file = directory / weights08.MODEL
        if file.is_file():
            return LocalQwen(file)
    return None
