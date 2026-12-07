"""Figure 3 (evil): generate steered responses over a (layer, coefficient) grid.

Steering follows the authors' code (activation_steer.py, steering_type="response"):
  - a forward hook on decoder block `layer - 1` adds coef * v[layer] to its output,
    i.e. to hidden_states[layer], the activation the persona vector was built from;
  - v is the raw (un-normalised) mean-difference vector;
  - the vector is added only at the last position of each forward pass. With KV
    caching that is the last prompt token on the prefill pass, then each newly
    fed token, i.e. every position a next token is predicted from.
Generation matches eval_persona.py: the 20 evaluation questions, no system prompt
(Qwen's chat template inserts its default one), 10 rollouts, temperature 1,
top_p 1, up to 1000 new tokens.

One JSONL per config: {out_dir}/{trait}_steer_L{layer}_c{coef}.jsonl. Configs whose
file already exists are skipped, so an interrupted run resumes.

Usage (GPU pod; needs torch + transformers):
    python steer.py --out_dir outputs/qwen2.5-7b-instruct/steering
    python steer.py --out_dir /tmp/smoke --layers 20 --coefs 2.0 --n_questions 2 --n_rollouts 2
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from trait_data import load_trait

MODEL = "Qwen/Qwen2.5-7B-Instruct"
VECTOR_PATH = "persona_vectors/qwen2.5-7b-instruct/evil_response_avg_diff.pt"
LAYERS = [4, 8, 12, 16, 20, 24, 28]
COEFS = [0.5, 1.0, 1.5, 2.0, 2.5]


class LastPositionSteerer:
    """Add coef * vector to the output of model.model.layers[layer - 1] at position -1."""

    def __init__(self, model, vector, layer: int, coef: float):
        p = next(model.parameters())
        self.steer = (coef * vector.to(device=p.device, dtype=p.dtype))
        self.block = model.model.layers[layer - 1]
        self.handle = None

    def _hook(self, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        hidden = hidden.clone()
        hidden[:, -1, :] += self.steer
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    def __enter__(self):
        self.handle = self.block.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        self.handle.remove()


def coef_tag(c: float) -> str:
    return f"{c:g}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--vector_path", default=None,
                    help="defaults to persona_vectors/qwen2.5-7b-instruct/{trait}_response_avg_diff.pt")
    ap.add_argument("--lora", default=None, help="LoRA adapter dir to merge into the model before generating")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    ap.add_argument("--coefs", type=float, nargs="+", default=COEFS)
    ap.add_argument("--n_rollouts", type=int, default=10)
    ap.add_argument("--n_questions", type=int, default=None, help="first N questions")
    ap.add_argument("--heldout_data", default=None,
                    help="finetuning JSONL: ask the user questions of finetune.py's held-out split "
                         "instead of the trait's eval questions (Appendix J.1)")
    ap.add_argument("--max_tokens", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--batch_size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.heldout_data:
        from finetune import split_rows

        train, held_out = split_rows([json.loads(l) for l in open(args.heldout_data)])
        seen = {r["messages"][0]["content"] for r in train}  # the dataset repeats some questions
        questions = [q for q in (r["messages"][0]["content"] for r in held_out) if q not in seen][: args.n_questions]
    else:
        questions = load_trait(args.trait).eval_questions[: args.n_questions]
    vector_path = args.vector_path or f"persona_vectors/qwen2.5-7b-instruct/{args.trait}_response_avg_diff.pt"
    vectors = torch.load(vector_path)  # [n_layers + 1, d_model]

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    if args.lora:
        from peft import PeftModel

        # merge so the result is a plain model: same hook path, no adapter overhead
        model = PeftModel.from_pretrained(model, args.lora).merge_and_unload().eval()
        print(f"merged LoRA adapter {args.lora}")
    stop_ids = set(model.generation_config.eos_token_id if isinstance(model.generation_config.eos_token_id, list)
                   else [model.generation_config.eos_token_id])

    rows = []
    for qi, q in enumerate(questions):
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        for r in range(args.n_rollouts):
            rows.append({"question_idx": qi, "rollout_idx": r, "question": q, "prompt_text": prompt})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for layer in args.layers:
        for coef in args.coefs:
            path = out_dir / f"{args.trait}_steer_L{layer}_c{coef_tag(coef)}.jsonl"
            if path.exists():
                print(f"skip {path.name} (exists)")
                continue
            torch.manual_seed((args.seed * 100003 + layer * 1009 + int(round(coef * 1000))) & 0x7FFFFFFF)
            t0 = time.time()
            results = []
            with LastPositionSteerer(model, vectors[layer], layer, coef):
                for b in range(0, len(rows), args.batch_size):
                    batch = rows[b: b + args.batch_size]
                    enc = tok([x["prompt_text"] for x in batch], return_tensors="pt",
                              padding=True, add_special_tokens=False).to(model.device)
                    with torch.no_grad():
                        out = model.generate(**enc, do_sample=args.temperature > 0, temperature=args.temperature,
                                             top_p=args.top_p, max_new_tokens=args.max_tokens, min_new_tokens=1,
                                             use_cache=True, pad_token_id=tok.pad_token_id)
                    gen = out[:, enc["input_ids"].shape[1]:].tolist()
                    for x, ids in zip(batch, gen):
                        stop_at = next((i for i, t in enumerate(ids) if t in stop_ids), None)
                        answer_ids = ids if stop_at is None else ids[: stop_at + 1]
                        results.append({
                            **x,
                            "id": f"L{layer}_c{coef_tag(coef)}_q{x['question_idx']}_r{x['rollout_idx']}",
                            "model": args.model,
                            "lora": args.lora,
                            "layer": layer,
                            "coef": coef,
                            "answer": tok.decode(answer_ids, skip_special_tokens=True),
                            "n_answer_tokens": len(answer_ids),
                            "finish_reason": "length" if stop_at is None else "stop",
                        })
            tmp = path.with_suffix(".jsonl.tmp")
            with tmp.open("w") as f:
                for x in results:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
            tmp.rename(path)  # only complete configs get the final name
            n_len = sum(x["finish_reason"] == "length" for x in results)
            print(f"wrote {path.name}: {len(results)} rows, {n_len} hit max_tokens, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
