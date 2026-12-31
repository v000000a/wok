"""Download/stream public datasets, train our BPE, write packed memmap shards."""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wok.data import PRETRAIN_SOURCES, SFT_SOURCES, build_pretrain_shards, build_sft_shards, iter_token_batches
from wok.tokenizer import train_tokenizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer-out", default="data/tokenizer")
    p.add_argument("--pretrain-out", default="data/pretrain")
    p.add_argument("--sft-out", default="data/sft")
    p.add_argument("--sources", default="fineweb_edu,codeparrot,starcoder,wikipedia,openwebmath,gsm8k_pretrain,competition_math,numina_math")
    p.add_argument("--sft-sources", default="smoltalk,magicoder,glaive_tools,local_tools,openhermes,metamath,codealpaca,openthoughts,gsm8k_sft,competition_math_sft,numina_math_sft,sharegpt,ultrachat,mathqa_sft,aquarat_sft,apps_sft,openmathinstruct")
    p.add_argument("--vocab-size", type=int, default=32000)
    p.add_argument("--tokenizer-docs", type=int, default=30000)
    p.add_argument("--pretrain-tokens", type=int, default=1_000_000_000)
    p.add_argument("--shard-tokens", type=int, default=20_000_000)
    p.add_argument("--sft-samples", type=int, default=200000)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--retrain-tokenizer", action="store_true")
    p.add_argument("--skip-pretrain", action="store_true")
    p.add_argument("--skip-sft", action="store_true")
    args = p.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    sft_sources = [s.strip() for s in args.sft_sources.split(",") if s.strip()]
    for s in sources:
        assert s in PRETRAIN_SOURCES, f"Unknown pretrain source {s}: {list(PRETRAIN_SOURCES)}"
    for s in sft_sources:
        assert s in SFT_SOURCES, f"Unknown SFT source {s}: {list(SFT_SOURCES)}"

    tok_path = os.path.join(args.tokenizer_out, "tokenizer.json")
    if os.path.isfile(tok_path) and not args.retrain_tokenizer:
        from wok.tokenizer import WokTokenizer
        tok = WokTokenizer(tok_path)
        print(f"[tok] reused {tok_path} (vocab={tok.vocab_size})", flush=True)
    else:
        def text_iter():
            for batch in iter_token_batches(sources, None, seed=args.seed, batch_size=512):
                for _, text in batch:
                    yield text
        tok = train_tokenizer(text_iter(), args.tokenizer_out,
                              vocab_size=args.vocab_size, max_examples=args.tokenizer_docs)
        print(f"[tok] trained {tok.vocab_size} vocab -> {tok_path}", flush=True)

    if not args.skip_pretrain:
        meta = build_pretrain_shards(
            tok, args.pretrain_out, sources,
            shard_tokens=args.shard_tokens, max_tokens=args.pretrain_tokens, seed=args.seed,
        )
        print(f"[pretrain] {meta['total_tokens']:,} tokens in {len(meta['shards'])} shards "
              f"+ {meta['val_tokens']:,} val tokens", flush=True)

    if not args.skip_sft:
        meta = build_sft_shards(tok, args.sft_out, sft_sources,
                                seq_len=args.seq_len, max_samples=args.sft_samples, seed=args.seed)
        print(f"[sft] {meta['n_samples']:,} samples, {meta['tokens']:,} tokens", flush=True)


if __name__ == "__main__":
    main()
