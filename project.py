"""Figure 4 step 2: project last-prompt-token activations onto the persona vector.

For each unique prompt (system prompt x question) in the input JSONL, run the
chat-templated prompt through the model once and take hidden_states[layer] at
the last prompt token (the "\\n" after "<|im_start|>assistant", just before the
response). Its scalar projection onto the persona vector, (a . v) / ||v||, is
the authors' a_proj_b in eval/cal_projection.py ("prompt_last_proj").

The authors run prompt + answer through the model; with causal attention the
last prompt token's activation does not depend on the answer, so one forward
pass per unique prompt gives the same value (up to numerical noise).

Output: {input stem}_projections.jsonl, one row per prompt_id.

Usage (GPU pod, needs torch + transformers):
    python project.py outputs/qwen2.5-7b-instruct/monitor/evil_sysprompts.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"
VECTOR_PATH = "persona_vectors/qwen2.5-7b-instruct/evil_response_avg_diff.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="JSONL with prompt_id and prompt_text fields")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--lora", default=None, help="LoRA adapter dir to merge into the base model before projecting")
    ap.add_argument("--vector_path", default=VECTOR_PATH)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--out", default=None, help="defaults to {input stem}_projections.jsonl")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    inp = Path(args.input)
    prompts = {}
    for line in inp.open():
        r = json.loads(line)
        assert prompts.setdefault(r["prompt_id"], r["prompt_text"]) == r["prompt_text"], \
            f"prompt_id {r['prompt_id']} has differing prompt_text"
    print(f"{len(prompts)} unique prompts")

    v = torch.load(args.vector_path)[args.layer].float()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    if args.lora:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.lora).merge_and_unload().eval()
        print(f"merged LoRA adapter {args.lora}")

    out = Path(args.out) if args.out else inp.with_name(inp.stem + "_projections.jsonl")
    with out.open("w") as f:
        for pid, text in prompts.items():
            ids = tok.encode(text, add_special_tokens=False)
            with torch.inference_mode():
                hs = model(torch.tensor([ids], device=model.device), output_hidden_states=True).hidden_states
            a = hs[args.layer][0, -1].float().cpu()
            row = {
                "prompt_id": pid,
                "layer": args.layer,
                "last_token": tok.decode(ids[-1:]),
                "projection": (a @ v / v.norm()).item(),
            }
            if args.lora:
                row["lora"] = args.lora
            f.write(json.dumps(row) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
