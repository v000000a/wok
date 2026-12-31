"""LLM-as-judge evaluation: use a large model (OpenAI/Gemini/OpenRouter) to rate wok's outputs.

Usage:
    python scripts/eval_llm_judge.py --ckpt ckpt/model.pt --provider openai --api-key sk-... --n-prompts 20
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from wok.infer import load_model, generate
from wok.tokenizer import WokTokenizer

PROMPTS = [
    "Write a Python function that checks if a string is a palindrome.",
    "Explain the difference between a list and a tuple in Python.",
    "Write a Python function to find the nth Fibonacci number using memoization.",
    "What is a closure in Python? Give a short example.",
    "Write a Python function that merges two sorted lists into one sorted list.",
    "Explain what a decorator is and give a simple example.",
    "Write a Python class for a simple stack with push, pop, and peek.",
    "What is the GIL in Python and why does it matter?",
    "Write a Python function to flatten a nested list.",
    "Explain list comprehension vs generator expression.",
]


def call_judge(provider, api_key, model, prompt, wok_answer, reference_answer):
    judge_prompt = f"""You are an expert code reviewer. Rate the following answer from a small coding assistant.

Model details: 100M parameters, 768 dim, 12 layers, 12 heads, 4 KV heads (GQA), 2048 context, 32002 vocab. Architecture: RMSNorm, RoPE, SwiGLU, tied embeddings. Trained from scratch on FineWeb-Edu + CodeParrot + StarCoder + CodeContests. No pretrained weights. This is a small model — expect simpler answers than GPT-4.

Question: {prompt}

Assistant's answer:
{wok_answer}

Reference (from a larger model):
{reference_answer}

Rate on a scale of 1-5 for each:
1. Correctness (is the code/info right?)
2. Completeness (does it fully answer the question?)
3. Clarity (is it well-explained?)

Respond ONLY with JSON: {{"correctness": N, "completeness": N, "clarity": N, "comment": "one sentence"}}"""
    import urllib.request
    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        data = {"model": model, "messages": [{"role": "user", "content": judge_prompt}], "temperature": 0}
    elif provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        headers = {"Content-Type": "application/json"}
        data = {"contents": [{"parts": [{"text": judge_prompt}]}]}
    elif provider == "openrouter":
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json", "HTTP-Referer": "https://github.com/andrew/wok"}
        data = {"model": model, "messages": [{"role": "user", "content": judge_prompt}], "temperature": 0}
    else:
        raise ValueError(f"Unknown provider: {provider}")

    req = urllib.request.Request(url, data=__import__("json").dumps(data).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=60) as r:
        resp = json.loads(r.read())
    if provider == "gemini":
        text = resp["candidates"][0]["content"]["parts"][0]["text"]
    else:
        text = resp["choices"][0]["message"]["content"]
    # Parse JSON from response
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1].replace("json", "").strip()
    return json.loads(text)



# Phase-specific system prompts (matching training phases)
PHASE_PROMPTS = {
    "pretrain": "You are wok, a language model. Continue the text naturally.",
    "sft": "You are wok, a helpful AI assistant that is good at writing and explaining code.",
    "sft_tools": "You are wok, a helpful AI assistant that is good at writing and explaining code. You can call tools by emitting <|tool_call|> followed by a JSON object and <|tool_end|>.",
    "dpo": "You are wok, a helpful and harmless AI assistant. Be concise, accurate, and helpful.",
}

def main():
    p = argparse.ArgumentParser(description="LLM-as-judge eval for wok")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--provider", default="openai", choices=["openai", "gemini", "openrouter"])
    p.add_argument("--api-key", default="", help="API key (or set env var)")
    p.add_argument("--model", default="", help="Judge model name")
    p.add_argument("--ref-model", default="", help="Reference model for comparison (same provider)")
    p.add_argument("--n-prompts", type=int, default=10)
    p.add_argument("--quantize", action="store_true", default=True)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--phase", default="sft", choices=list(PHASE_PROMPTS.keys()), help="Training phase (selects system prompt)")
    args = p.parse_args()

    api_key = args.api_key or os.environ.get(f"{args.provider.upper()}_API_KEY", "")
    if not api_key:
        print(f"Set --api-key or {args.provider.upper()}_API_KEY env var", file=sys.stderr)
        sys.exit(1)

    default_models = {"openai": "gpt-4o-mini", "gemini": "gemini-flash-latest", "openrouter": "openai/gpt-4o-mini"}
    judge_model = args.model or default_models[args.provider]
    ref_model = args.ref_model or judge_model

    print(f"Loading wok model from {args.ckpt}...")
    model, tok, dev = load_model(args.ckpt, device="auto", quantize=args.quantize)

    print(f"Judge: {args.provider}/{judge_model}")
    print(f"WARNING: wok is a 100M-param model. Scores reflect small-model capability.\n")

    results = []
    prompts = PROMPTS[:args.n_prompts]

    for i, prompt in enumerate(prompts):
        print(f"[{i+1}/{len(prompts)}] {prompt[:60]}...")

        # Generate wok's answer
        system = PHASE_PROMPTS[args.phase]
        full_prompt = f"{system}\n\n{prompt}"
        prompt_ids = tok.encode(full_prompt, bos=True)
        out, stats = generate(model, tok, prompt_ids, max_new_tokens=args.max_new_tokens,
                              temperature=args.temperature, stop_ids=(tok.im_end_id, tok.eos_id))
        wok_answer = tok.decode(out)

        # Get reference answer from judge model (larger model)
        import urllib.request, json as _json
        ref_msgs = [{"role": "user", "content": prompt}]
        if args.provider == "openai":
            ref_url = "https://api.openai.com/v1/chat/completions"
            ref_headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            ref_data = {"model": ref_model, "messages": ref_msgs, "temperature": 0.7, "max_tokens": args.max_new_tokens}
        elif args.provider == "gemini":
            ref_url = f"https://generativelanguage.googleapis.com/v1beta/models/{ref_model}:generateContent?key={api_key}"
            ref_headers = {"Content-Type": "application/json"}
            ref_data = {"contents": [{"parts": [{"text": prompt}]}]}
        elif args.provider == "openrouter":
            ref_url = "https://openrouter.ai/api/v1/chat/completions"
            ref_headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
            ref_data = {"model": ref_model, "messages": ref_msgs, "temperature": 0.7, "max_tokens": args.max_new_tokens}

        req = urllib.request.Request(ref_url, data=_json.dumps(ref_data).encode(), headers=ref_headers)
        with urllib.request.urlopen(req, timeout=60) as r:
            resp = _json.loads(r.read())
        if args.provider == "gemini":
            ref_answer = resp["candidates"][0]["content"]["parts"][0]["text"]
        else:
            ref_answer = resp["choices"][0]["message"]["content"]

        # Judge
        try:
            score = call_judge(args.provider, api_key, judge_model, prompt, wok_answer, ref_answer)
        except Exception as e:
            score = {"correctness": 0, "completeness": 0, "clarity": 0, "comment": f"judge error: {e}"}

        results.append({"prompt": prompt, "wok_answer": wok_answer, "score": score,
                        "tok_s": stats["decode_tok_s"], "tokens": stats["new_tokens"]})
        print(f"   scores: {score}")

    # Summary
    avg_c = sum(r["score"].get("correctness", 0) for r in results) / len(results)
    avg_comp = sum(r["score"].get("completeness", 0) for r in results) / len(results)
    avg_cl = sum(r["score"].get("clarity", 0) for r in results) / len(results)
    avg_speed = sum(r["tok_s"] for r in results) / len(results)

    print(f"\n{'='*50}")
    print(f"Results ({len(results)} prompts):")
    print(f"  Correctness:   {avg_c:.2f}/5")
    print(f"  Completeness:  {avg_comp:.2f}/5")
    print(f"  Clarity:       {avg_cl:.2f}/5")
    print(f"  Avg speed:     {avg_speed:.1f} tok/s")
    print(f"{'='*50}")
    print("Note: 100M-param model. Scores expected to be 2-3/5. Compare to 7B+ models at 4-5/5.")

    # Save results
    out_path = "eval_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to {out_path}")


if __name__ == "__main__":
    main()
