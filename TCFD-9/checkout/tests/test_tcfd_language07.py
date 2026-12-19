"""The optional language model never receives tool traffic or executes its output."""

from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from benchmarks.tcfd import language07

    return language07


def test_explicit_language_route_and_no_dispatch_of_generated_text(bridge):
    chat, model = Mock(), Mock()
    model.reply.return_value = "計算 1+2\n\x1b[32m"
    answer = bridge.respond(chat, model, "/聊 你好")
    assert "未查證" in answer and "計算 1+2" in answer
    assert "\n" not in answer and "\x1b" not in answer
    model.reply.assert_called_once_with("你好")
    chat.respond.assert_not_called()


def test_tool_traffic_stays_private_and_reset_clears_both(bridge):
    chat, model = Mock(), Mock()
    chat.respond.return_value = {"reply": "私有紀錄", "trace": {"status": "ok"}}
    assert "私有紀錄" in bridge.respond(chat, model, "種子21")
    chat.respond.assert_called_once_with("種子21")
    model.history.clear.assert_not_called()
    chat.respond.return_value = {"reply": "已重設", "trace": {"status": "reset"}}
    bridge.respond(chat, model, " 重設 ")
    model.history.clear.assert_called_once_with()
    chat.respond.assert_called_with("重設")
    model.reply.assert_not_called()


def test_refuse_nonlocal_and_pickle_only_models(bridge, tmp_path):
    (tmp_path / "pytorch_model.bin").touch()
    for candidate in (tmp_path, tmp_path / "missing"):
        with pytest.raises(ValueError, match="safetensors"):
            bridge.LocalLanguage(candidate)


def test_synthetic_local_safetensors_generation(bridge, monkeypatch, tmp_path):
    """Use a tiny zero-weight CPU model. Exercise the interface, not comprehension."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, pre_tokenizers

    raw = Tokenizer(models.WordLevel({"好": 0, "問": 1, "?": 2}, unk_token="?"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = hf.PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="?")
    tokenizer.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"
    tokenizer.save_pretrained(tmp_path)
    config = hf.GPT2Config(
        vocab_size=3,
        n_positions=32,
        n_embd=4,
        n_layer=1,
        n_head=1,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    with torch.random.fork_rng(devices=[]):
        model = hf.GPT2LMHeadModel(config)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        model.save_pretrained(tmp_path, safe_serialization=True)
    lm = bridge.LocalLanguage(tmp_path)
    assert lm.reply("問").split() == ["好"] * 8
    assert lm.reply("問").split() == ["好"] * 8
    assert len(lm.history) == 2
    assert "縮短" in lm.reply("問 " * 30)
    assert len(lm.history) == 2
    assert lm.reply("問 " * 20).split() == ["好"] * 8
    assert len(lm.history) == 1
