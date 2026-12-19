"""Opt-in, offline comparison with a separate causal language model.

The trusted local checkpoint must include safetensors and a tokenizer chat
template. Neither TCFD tool replies nor model-generated text cross channels.
"""

import argparse
import os
from collections import deque
from pathlib import Path


class LocalLanguage:
    def __init__(self, directory: Path):
        if not directory.is_dir() or not any(directory.glob("*.safetensors")):
            raise ValueError("請指定含 safetensors 權重的可信本機模型目錄。")

        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("語言模式需安裝 torch 和 transformers==4.57.6。") from exc

        options = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = AutoTokenizer.from_pretrained(directory, **options)
        if not self.tokenizer.chat_template:
            raise ValueError("模型必須提供對話模板。")
        self.model = AutoModelForCausalLM.from_pretrained(
            directory, **options, use_safetensors=True, dtype="auto"
        ).eval()
        context = min(
            getattr(self.model.config, "max_position_embeddings", 2048),
            self.tokenizer.model_max_length,
        )
        self.output_limit = min(128, context // 4)
        self.input_limit = min(2048, context - self.output_limit)
        self.history = deque(maxlen=4)

    def reply(self, text: str) -> str:
        if not text or len(text) > 2048:
            return "請在 /聊 後輸入 1 至 2048 個字元。"
        import torch

        current = {"role": "user", "content": text}
        turns = list(self.history)
        while True:
            messages = [message for turn in turns for message in turn] + [current]
            batch = self.tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, return_tensors="pt", return_dict=True
            )
            length = batch["input_ids"].shape[1]
            if length <= self.input_limit:
                break
            if not turns:
                return "單則訊息超過模型輸入上限，請縮短內容。"
            turns.pop(0)
        with torch.inference_mode():
            ids = self.model.generate(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                max_new_tokens=self.output_limit,
                do_sample=False,
                num_beams=1,
                return_dict_in_generate=False,
            )
        answer = self.tokenizer.decode(ids[0, length:], skip_special_tokens=True).strip()
        if not answer:
            return "語言模型未產生文字。"
        self.history.clear()
        self.history.extend(turns)
        self.history.append((current, {"role": "assistant", "content": answer}))
        return answer


def respond(chat, language, text: str) -> str:
    text = text.strip()
    command = text.split(maxsplit=1)
    if command and command[0] == "/聊":
        answer = language.reply(command[1] if len(command) > 1 else "")
        # Keep generated content on one labelled terminal line.
        safe = "".join(c if c.isprintable() else " " for c in answer)
        return f"【獨立語言模型・未查證・無工具】{safe}"
    result = chat.respond(text)
    if result["trace"]["status"] == "reset":
        language.history.clear()
        return "兩個對話的脈絡都已清除。"
    return "【TCFD 07 工具介面】" + result["reply"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    try:
        language = LocalLanguage(args.model)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))
    from benchmarks.tcfd.chat07 import Chat

    chat = Chat(args.data)
    print("輸入 /聊 加空格啟用獨立本機對話，其餘輸入交給工具介面。重設清除兩邊記憶。")
    while True:
        try:
            text = input("你 > ")
        except (KeyboardInterrupt, EOFError):
            break
        if text.strip() in ("退出", "離開", "結束"):
            break
        print(respond(chat, language, text))


if __name__ == "__main__":
    main()
