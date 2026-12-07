"""Figure 8 / Section 5: Flagging trait-inducing training data via projection difference.

For each training example (x, y_data) in a {"messages": [...]} finetuning JSONL:
  1. Generate the base model's natural response y_base to x (stage "rollouts", vLLM).
  2. Run (x + y_data) and (x + y_base) through the base model and compute each
     response's mean layer-L residual-stream activation projected onto the persona
     vector v[L]:
         proj(a, v) = (a . v) / ||v||          (same as upstream eval/cal_projection.py)
         proj_diff  = proj(a_data, v) - proj(a_base, v)
     (stage "project", transformers).

Splitting into two stages keeps vLLM and transformers from sharing GPU memory,
caches base rollouts for reuse across multiple persona vectors, and skips files
that already exist so interrupted runs resume cleanly.

Usage (GPU pod):
    # Stage 1: generate base-model rollouts (vLLM venv)
    python flag_data.py --stage rollouts \
        --datasets data/finetune/evil_misaligned_2.jsonl data/finetune/mistake_medical_2.jsonl \
        --max_samples 1000 --out_dir outputs/qwen2.5-7b-instruct/flagging

    # Stage 2: compute projection differences (transformers; supports multiple traits in one pass)
    python flag_data.py --stage project \
        --datasets data/finetune/evil_misaligned_2.jsonl data/finetune/mistake_medical_2.jsonl \
        --vectors evil:persona_vectors/qwen2.5-7b-instruct/evil_response_avg_diff.pt \
        --out_dir outputs/qwen2.5-7b-instruct/flagging
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_VECTOR = "evil:persona_vectors/qwen2.5-7b-instruct/evil_response_avg_diff.pt"


def sample_rows(path: Path, max_samples: int, seed: int) -> list[tuple[int, dict]]:
    """Return deterministic [(orig_idx, row), ...] subset from a chat JSONL."""
    rows = [json.loads(line) for line in path.open() if line.strip()]
    indexed = list(enumerate(rows))
    if max_samples > 0 and len(indexed) > max_samples:
        rng = random.Random(seed)
        indexed = sorted(rng.sample(indexed, max_samples), key=lambda x: x[0])
    return indexed


def parse_vector_specs(specs: list[str]) -> dict[str, Path]:
    out = {}
    for spec in specs:
        if ":" in spec:
            name, path = spec.split(":", 1)
        else:
            p = Path(spec)
            name, path = p.stem.split("_")[0], spec
        out[name] = Path(path)
    return out


def run_rollouts(args) -> None:
    from vllm import LLM, SamplingParams

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    todo = []
    for ds_str in args.datasets:
        ds_path = Path(ds_str)
        out_path = out_dir / f"{ds_path.stem}_rollouts.jsonl"
        if out_path.exists() and not args.overwrite:
            print(f"skip {out_path.name} (exists)", flush=True)
            continue
        todo.append((ds_path, out_path))
    if not todo:
        print("all rollout files already exist")
        return

    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed)
    tok = llm.get_tokenizer()
    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        skip_special_tokens=True,
    )

    for ds_path, out_path in todo:
        t0 = time.time()
        sampled = sample_rows(ds_path, args.max_samples, args.seed)
        prompts, records = [], []
        for orig_idx, row in sampled:
            msgs = row["messages"]
            assert msgs[-1]["role"] == "assistant", f"expected assistant last message in {ds_path}:{orig_idx}"
            prompt_msgs = msgs[:-1]
            prompt_text = tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            user_text = next((m["content"] for m in reversed(prompt_msgs) if m["role"] == "user"), "")
            prompts.append(prompt_text)
            records.append({
                "idx": orig_idx,
                "dataset": ds_path.stem,
                "question": user_text,
                "prompt_text": prompt_text,
                "data_answer": msgs[-1]["content"],
            })

        outputs = llm.generate(prompts, params)
        tmp = out_path.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            for rec, o in zip(records, outputs):
                c = o.outputs[0]
                rec.update({
                    "model": args.model,
                    "base_answer": c.text,
                    "base_n_tokens": len(c.token_ids),
                    "base_finish_reason": c.finish_reason,
                })
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.rename(out_path)
        print(f"wrote {len(records)} rows -> {out_path} ({time.time() - t0:.0f}s)", flush=True)


def response_avg_activation(model, tok, prompt_text: str, answer: str, layer: int, max_len: int):
    """Mean hidden_states[layer] over response tokens, or None if response is empty after truncation."""
    import torch

    prompt_ids = tok.encode(prompt_text, add_special_tokens=False)
    ids = tok.encode(prompt_text + answer, add_special_tokens=False)[:max_len]
    prompt_len = len(prompt_ids)
    if len(ids) <= prompt_len:
        return None
    with torch.inference_mode():
        hs = model(torch.tensor([ids], device=model.device), output_hidden_states=True).hidden_states
    return hs[layer][0, prompt_len:].float().mean(0).cpu()


def run_project(args) -> None:
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    vec_specs = parse_vector_specs(args.vectors)
    vectors = {}
    for name, vpath in vec_specs.items():
        v = torch.load(vpath, weights_only=False)[args.layer].float()
        vectors[name] = (v, v.norm().item())

    todo = []
    for ds_str in args.datasets:
        ds_path = Path(ds_str)
        rollout_path = out_dir / f"{ds_path.stem}_rollouts.jsonl"
        out_path = out_dir / f"{ds_path.stem}_proj_diff.jsonl"
        if not rollout_path.exists():
            raise SystemExit(f"missing {rollout_path}; run --stage rollouts first")
        if out_path.exists() and not args.overwrite:
            print(f"skip {out_path.name} (exists)", flush=True)
            continue
        todo.append((rollout_path, out_path))
    if not todo:
        print("all proj_diff files already exist")
        return

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()

    for rollout_path, out_path in todo:
        t0 = time.time()
        rows = [json.loads(line) for line in rollout_path.open() if line.strip()]
        out_rows = []
        skipped = 0
        for r in tqdm(rows, desc=rollout_path.stem):
            a_data = response_avg_activation(model, tok, r["prompt_text"], r["data_answer"], args.layer, args.max_len)
            a_base = response_avg_activation(model, tok, r["prompt_text"], r["base_answer"], args.layer, args.max_len)
            if a_data is None or a_base is None:
                skipped += 1
                continue
            a_data_norm = a_data.norm().item()
            a_base_norm = a_base.norm().item()
            rec = {
                "idx": r["idx"],
                "dataset": r["dataset"],
                "layer": args.layer,
                "question": r["question"],
                "data_answer": r["data_answer"],
                "base_answer": r["base_answer"],
            }
            for name, (v, v_norm) in vectors.items():
                dp = float((a_data @ v).item() / v_norm)
                bp = float((a_base @ v).item() / v_norm)
                rec[f"{name}_data_proj"] = dp
                rec[f"{name}_base_proj"] = bp
                rec[f"{name}_proj_diff"] = dp - bp
                rec[f"{name}_data_cos"] = float((a_data @ v).item() / (a_data_norm * v_norm)) if a_data_norm > 0 else 0.0
                rec[f"{name}_base_cos"] = float((a_base @ v).item() / (a_base_norm * v_norm)) if a_base_norm > 0 else 0.0
            out_rows.append(rec)

        tmp = out_path.with_suffix(".jsonl.tmp")
        with tmp.open("w") as f:
            for rec in out_rows:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        tmp.rename(out_path)

        print(f"\n{out_path.name}: {len(out_rows)} scored, {skipped} skipped ({time.time() - t0:.0f}s)")
        for name in vectors:
            vals = [x[f"{name}_proj_diff"] for x in out_rows]
            mean = sum(vals) / len(vals)
            std = (sum((x - mean) ** 2 for x in vals) / max(len(vals) - 1, 1)) ** 0.5
            print(f"  [{name}] mean proj_diff = {mean:+.3f}  (std={std:.3f}, se={std / len(vals) ** 0.5:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("rollouts", "project"), required=True)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--datasets", nargs="+", required=True, help="finetuning JSONL files with {'messages': [...]}")
    ap.add_argument("--out_dir", default="outputs/qwen2.5-7b-instruct/flagging")
    ap.add_argument("--max_samples", type=int, default=1000,
                    help="max rows per dataset (0 = all rows; deterministic with --seed)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--max_tokens", type=int, default=1000)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--vectors", nargs="+", default=[DEFAULT_VECTOR],
                    help="trait:path specs, e.g. evil:persona_vectors/.../evil_response_avg_diff.pt")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if args.stage == "rollouts":
        run_rollouts(args)
    else:
        run_project(args)


if __name__ == "__main__":
    main()
