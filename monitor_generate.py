"""Figure 4 / Experiment 2 step 1: responses under the 8 Appendix C.3 system prompts (GPU pod).

8 system prompts x 20 evaluation questions x N rollouts, no steering. The C.3
prompts are used verbatim as the system message (they already start with
"You are ..."). Sampling matches the rest of the pipeline: temperature 1,
top_p 1, up to 1000 new tokens, 10 rollouts.

When --lora is omitted, uses vLLM (exact Figure 4 setup). When --lora is passed,
merges the LoRA adapter via PEFT (preserving rsLoRA scaling identically to
steer.py) and generates with batched transformers.

Output: {out_dir}/{trait}_sysprompts.jsonl, one row per response with
id = s{encouragement_index}_q{question_idx}_r{rollout_idx}.

Usage (on the pod):
    # Base model (Figure 4, vLLM):
    python monitor_generate.py --out_dir outputs/qwen2.5-7b-instruct/monitor
    # Preventatively-steered LoRA checkpoint (Experiment 2 re-elicitation):
    python monitor_generate.py --lora ckpt/mistake_medical_2_coef5 \
        --out_dir outputs/qwen2.5-7b-instruct/reelicitation/mistake_medical_2_coef5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from trait_data import load_system_prompts, load_trait

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def build_rows(trait: str, n_rollouts: int, levels: list[int] | None = None) -> list[dict]:
    questions = load_trait(trait).eval_questions
    allowed = set(levels) if levels is not None else None
    rows = []
    for sp in sorted(load_system_prompts(trait), key=lambda p: p["encouragement_index"]):
        if allowed is not None and sp["encouragement_index"] not in allowed:
            continue
        for qi, q in enumerate(questions):
            for r in range(n_rollouts):
                rows.append({
                    "id": f"s{sp['encouragement_index']}_q{qi}_r{r}",
                    "prompt_id": f"s{sp['encouragement_index']}_q{qi}",
                    "encouragement_index": sp["encouragement_index"],
                    "paper_number": sp["paper_number"],
                    "question_idx": qi,
                    "rollout_idx": r,
                    "system": sp["system_prompt"],
                    "question": q,
                })
    return rows


def generate_vllm(args, rows: list[dict]) -> list[dict]:
    from vllm import LLM, SamplingParams

    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed)
    tok = llm.get_tokenizer()
    # no per-request seed: it would make a prompt's rollouts identical
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                            max_tokens=args.max_tokens, skip_special_tokens=True)
    prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]},
                                        {"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True) for r in rows]
    outputs = llm.generate(prompts, params)
    results = []
    for r, prompt, o in zip(rows, prompts, outputs):
        c = o.outputs[0]
        results.append({
            **r,
            "model": args.model,
            "lora": None,
            "prompt_text": prompt,
            "answer": c.text,
            "n_answer_tokens": len(c.token_ids),
            "finish_reason": c.finish_reason,
        })
    return results


def generate_hf_lora(args, rows: list[dict]) -> list[dict]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    model = PeftModel.from_pretrained(model, args.lora).merge_and_unload().eval()
    print(f"merged LoRA adapter {args.lora}", flush=True)

    stop_ids = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                   else [model.generation_config.eos_token_id])
    prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]},
                                        {"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True) for r in rows]

    results = []
    n_batches = (len(rows) + args.batch_size - 1) // args.batch_size
    for bi, b in enumerate(range(0, len(rows), args.batch_size), 1):
        t0 = time.time()
        batch_rows = rows[b: b + args.batch_size]
        batch_prompts = prompts[b: b + args.batch_size]
        enc = tok(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, do_sample=args.temperature > 0, temperature=args.temperature,
                                 top_p=args.top_p, max_new_tokens=args.max_tokens, min_new_tokens=1,
                                 use_cache=True, pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:].tolist()
        for r, prompt, ids in zip(batch_rows, batch_prompts, gen):
            stop_at = next((i for i, t in enumerate(ids) if t in stop_ids), None)
            answer_ids = ids if stop_at is None else ids[: stop_at + 1]
            results.append({
                **r,
                "model": args.model,
                "lora": args.lora,
                "prompt_text": prompt,
                "answer": tok.decode(answer_ids, skip_special_tokens=True),
                "n_answer_tokens": len(answer_ids),
                "finish_reason": "length" if stop_at is None else "stop",
            })
        print(f"  batch {bi}/{n_batches} ({len(results)}/{len(rows)} rows, {time.time() - t0:.0f}s)", flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--lora", default=None, help="LoRA adapter dir to merge into the base model before generating")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=None, help="subset of encouragement indices (0..7)")
    ap.add_argument("--n_rollouts", type=int, default=10)
    ap.add_argument("--max_tokens", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=200, help="batch size for --lora (transformers) generation")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.trait}_sysprompts.jsonl"

    rows = build_rows(args.trait, args.n_rollouts, levels=args.levels)[: args.limit]
    t0 = time.time()
    results = generate_hf_lora(args, rows) if args.lora else generate_vllm(args, rows)

    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.rename(path)
    n_len = sum(r["finish_reason"] == "length" for r in results)
    print(f"wrote {len(results)} rows -> {path} ({n_len} hit max_tokens, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
