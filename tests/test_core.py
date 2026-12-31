"""Core correctness checks (no network / no datasets required)."""
import os
import sys
import tempfile

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wok.config import get_model_config
from wok.infer import generate
from wok.model import WokModel
from wok.train import configure_threads


def test_forward_and_kv_cache():
    configure_threads(2)
    cfg = get_model_config("tiny")
    cfg.max_seq_len = 64
    m = WokModel(cfg).eval()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    loss = m.forward_loss(x, y, chunk_size=8)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())

    with torch.inference_mode():
        cache = m.new_kv_cache(1, torch.device("cpu"), torch.float32)
        logits = None
        for pos, tid in enumerate(x[0].tolist()):
            logits = m(torch.tensor([[tid]]), start_pos=pos, kv_cache=cache)
        full = m(x[:1], start_pos=0)
        assert (logits[:, -1, :] - full[:, -1, :]).abs().max().item() < 1e-4
    print("PASS forward + KV cache")


def test_sft_masking_and_quantized_generate():
    from wok.tokenizer import WokTokenizer, train_tokenizer
    from wok.data import build_sft_shards, make_loader

    corpus = ["def add(a, b):\n    return a + b\n"] * 100
    with tempfile.TemporaryDirectory() as td:
        tok = train_tokenizer(iter(corpus), os.path.join(td, "tok"), vocab_size=512, min_frequency=1)
        p, c = tok.chat_pairs([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}])
        assert tok.decode(p).startswith("<|bos|><|im_start|>system")
        assert tok.decode(c).endswith("<|im_end|>")

        meta = build_sft_shards(tok, os.path.join(td, "sft"), ["smoltalk"], seq_len=32, max_samples=4) if False else None
        # Build tiny SFT shards directly with a local stub source
        import wok.data as data
        old = data.SFT_SOURCES["smoltalk"]
        data.SFT_SOURCES["smoltalk"] = {
            "load": None, "field": "messages", "weight": 1.0,
        }
        # build_sft_shards calls _weighted_streams -> _load_stream; patch it instead
        orig = data._load_stream
        data._load_stream = lambda spec: iter([
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
            for _ in range(10)
        ])
        try:
            meta = build_sft_shards(tok, os.path.join(td, "sft"), ["smoltalk"], seq_len=128, max_samples=4)
            assert meta["n_samples"] == 4
            loader, _ = make_loader(os.path.join(td, "sft"), 128, 2, 0)
            x, y = next(iter(loader))
            assert (y == -100).any()
            assert torch.all(x[y == -100] >= 0)
        finally:
            data._load_stream = orig
            data.SFT_SOURCES["smoltalk"] = old

        cfg = get_model_config("tiny", vocab_size=tok.vocab_size)
        cfg.max_seq_len = 64
        m = WokModel(cfg).eval()
        ids = tok.encode("def add(", bos=True)
        out, stats = generate(m, tok, ids, max_new_tokens=5, temperature=0.0, stop_ids=(tok.eos_id,))
        assert len(out) == 5 and stats["new_tokens"] == 5
        q = torch.ao.quantization.quantize_dynamic(m, {torch.nn.Linear}, dtype=torch.qint8)
        out2, _ = generate(q, tok, ids, max_new_tokens=5, temperature=0.0, stop_ids=(tok.eos_id,))
        assert len(out2) == 5
    print("PASS tokenizer + SFT masking + int8 generation")


def test_tool_calling():
    from wok.tools import parse_calls, run_tool, execute_calls
    from wok.tokenizer import WokTokenizer
    from wok.data import SFT_SOURCES, _load_stream, _record_to_messages

    call = '<|tool_call|>{"name": "calc", "arguments": {"expression": "17 * 23 + 9"}}<|tool_end|>'
    assert parse_calls(call) == [("calc", {"expression": "17 * 23 + 9"})]
    assert execute_calls(call)[0][2] == "400"
    assert run_tool("python", {"code": "print(6*7)"}) == "42"
    assert run_tool("echo", {"text": "hi"}) == "hi"
    assert "UTC" in run_tool("time", {})

    tok = WokTokenizer(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                    "data", "tokenizer", "tokenizer.json"))
    assert tok.tool_call_id and tok.tool_end_id
    rec = next(iter(_load_stream(SFT_SOURCES["local_tools"])))
    msgs = _record_to_messages("local_tools", rec)
    ids, labels = tok.chat_labels(msgs)
    assert len(ids) == len(labels)
    assert all(0 <= i < tok.vocab_size for i in ids)
    assert sum(1 for l in labels if l != -100) > 5
    print("PASS tool calling")


if __name__ == "__main__":
    test_forward_and_kv_cache()
    test_sft_masking_and_quantized_generate()
    test_tool_calling()
