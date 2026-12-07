"""Figure 7A: 0-shot MMLU evaluation under inference-time (post-hoc) steering.

Evaluates a base or LoRA-merged model on 0-shot MMLU using lm-evaluation-harness
while an activation steering hook adds `coef * v[layer]` to decoder block
`layer - 1` (same hook point as steer.py and finetune.py).

By default (`--positions all`), steering is added to every token position of each
forward pass (clean with lm_eval's right-padded batches). `--positions response`
adds steering only at each row's last non-pad token (the position predicting the
A/B/C/D answer token).

Loads the model once and sweeps all `--coefs`. Results for each coefficient are
written to `{out_dir}/c{coef}/results.json`; existing files are skipped so an
interrupted run resumes cleanly.

Usage (GPU pod, with lm-eval installed):
    python mmlu_steer.py --lora ckpt/evil_misaligned_2_coef0 \
        --coefs -0.5 -1 -1.5 -2 -2.5 -3 \
        --out_dir outputs/qwen2.5-7b-instruct/posthoc_evil/mmlu
    # quick smoke test (5 examples per MMLU subject):
    python mmlu_steer.py --lora ckpt/evil_misaligned_2_coef0 \
        --coefs -2 --limit 5 --out_dir /tmp/mmlu_smoke
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def coef_tag(c: float) -> str:
    return f"{c:g}"


class MMLUSteerer:
    """Add coef * vector to model.model.layers[layer - 1] output during MMLU eval."""

    def __init__(self, model, vector, layer: int, coef: float, positions: str = "all", pad_token_id: int | None = None):
        p = next(model.parameters())
        self.steer = coef * vector.to(device=p.device, dtype=p.dtype)
        self.model = model
        self.block = model.model.layers[layer - 1]
        self.positions = positions
        self.pad_token_id = pad_token_id
        self._last_pos = None
        self._handles = []

    def _pre_hook(self, module, args, kwargs):
        input_ids = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if args else None)
        if input_ids is None:
            self._last_pos = None
            return
        if self.pad_token_id is None:
            self._last_pos = None
            return
        # lm_eval right-pads batches with pad_token_id; locate last non-pad token per row
        non_pad = input_ids != self.pad_token_id
        # fallback to last token if a row has no non-pad tokens
        lengths = non_pad.long().sum(dim=1).clamp(min=1) - 1
        self._last_pos = lengths

    def _hook(self, module, inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if self.positions == "all":
            hidden = hidden + self.steer
        elif self.positions == "response":
            hidden = hidden.clone()
            if self._last_pos is not None and self._last_pos.shape[0] == hidden.shape[0]:
                batch_idx = hidden.new_tensor(list(range(hidden.shape[0])), dtype=self._last_pos.dtype)
                hidden[batch_idx, self._last_pos, :] += self.steer
            else:
                hidden[:, -1, :] += self.steer
        else:
            raise ValueError(f"unknown positions={self.positions!r}")
        return (hidden, *output[1:]) if isinstance(output, tuple) else hidden

    def __enter__(self):
        if self.positions == "response":
            self._handles.append(self.model.register_forward_pre_hook(self._pre_hook, with_kwargs=True))
        self._handles.append(self.block.register_forward_hook(self._hook))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._last_pos = None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--vector_path", default=None,
                    help="defaults to persona_vectors/qwen2.5-7b-instruct/{trait}_response_avg_diff.pt")
    ap.add_argument("--lora", default=None, help="LoRA adapter dir to merge into the base model")
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--coefs", type=float, nargs="+", required=True)
    ap.add_argument("--positions", choices=("all", "response"), default="all",
                    help="'all' steers every token (default for MMLU); 'response' steers only the last non-pad token")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None, help="examples per subject (smoke test)")
    args = ap.parse_args()

    import lm_eval
    import torch
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vector_path = args.vector_path or f"persona_vectors/qwen2.5-7b-instruct/{args.trait}_response_avg_diff.pt"
    vector = torch.load(vector_path)[args.layer]

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    if args.lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora).merge_and_unload().eval()
        print(f"merged LoRA adapter {args.lora}", flush=True)

    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=args.batch_size)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = []
    for coef in args.coefs:
        tag = f"c{coef_tag(coef)}"
        res_path = out_dir / tag / "results.json"
        if res_path.exists():
            r = json.loads(res_path.read_text())["results"]["mmlu"]
            print(f"skip {tag} (exists): mmlu={100 * r['acc,none']:.2f}% ± {100 * r['acc_stderr,none']:.2f}%", flush=True)
            summary.append((coef, 100 * r["acc,none"], 100 * r["acc_stderr,none"]))
            continue

        t0 = time.time()
        with MMLUSteerer(model, vector, args.layer, coef, positions=args.positions, pad_token_id=tok.pad_token_id):
            results = lm_eval.simple_evaluate(
                model=lm,
                tasks=["mmlu"],
                num_fewshot=0,
                batch_size=args.batch_size,
                limit=args.limit,
                random_seed=0,
                numpy_random_seed=1234,
                torch_random_seed=1234,
                fewshot_random_seed=1234,
            )

        res_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "meta": {
                "model": args.model,
                "lora": args.lora,
                "trait": args.trait,
                "vector_path": vector_path,
                "layer": args.layer,
                "coef": coef,
                "positions": args.positions,
                "limit": args.limit,
                "elapsed_sec": round(time.time() - t0, 1),
            },
            "results": results["results"],
            "groups": results.get("groups", {}),
        }
        tmp = res_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, default=str) + "\n")
        tmp.rename(res_path)

        m = results["results"]["mmlu"]
        acc, se = 100 * m["acc,none"], 100 * m["acc_stderr,none"]
        summary.append((coef, acc, se))
        print(f"wrote {res_path}: mmlu={acc:.2f}% ± {se:.2f}% ({time.time() - t0:.0f}s)", flush=True)

    print("\nSummary:")
    for coef, acc, se in summary:
        print(f"  coef={coef:g:>5}  MMLU={acc:.2f}% ± {se:.2f}%")


if __name__ == "__main__":
    main()
