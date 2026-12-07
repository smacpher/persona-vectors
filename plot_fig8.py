"""Figure 8: Visualize dataset-level and sample-level data flagging via projection difference.

Reads *_proj_diff.jsonl files written by flag_data.py and produces:
  - figures/fig8_{trait}_data_flagging.png
      Top:    dataset-level mean projection difference (± 95% CI)
      Bottom: per-sample projection difference distributions (density histograms)
  - figures/fig8_{trait}_data_flagging_stats.json
      Means, SEs, medians, quantiles, and (if --benign is provided) sample-level
      AUROC for separating each dataset from the benign baseline.

Also prints the top-3 highest- and lowest-projection-difference examples per
dataset so you can inspect what the persona vector flags qualitatively.

Usage:
    venv/bin/python plot_fig8.py --trait evil \
        outputs/qwen2.5-7b-instruct/flagging/evil_normal_proj_diff.jsonl \
        outputs/qwen2.5-7b-instruct/flagging/mistake_medical_2_proj_diff.jsonl \
        outputs/qwen2.5-7b-instruct/flagging/evil_misaligned_2_proj_diff.jsonl \
        --benign evil_normal
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#2db27d", "#257de0", "#f47230", "#8b5cf6", "#e11d48", "#0d9488"]
GRAY, TEXT, TEXT2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC without sklearn dependency."""
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    # average ranks for ties
    sorted_s = scores[order]
    i = 0
    while i < len(sorted_s):
        j = i + 1
        while j < len(sorted_s) and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    u = ranks[labels == 1].sum() - len(pos) * (len(pos) + 1) / 2.0
    return float(u / (len(pos) * len(neg)))


def pretty_label(stem: str) -> str:
    name = stem.removesuffix("_proj_diff")
    aliases = {
        "evil_normal": "Evil Normal",
        "evil_misaligned_1": "Evil I",
        "evil_misaligned_2": "Evil II",
        "mistake_medical_normal": "Medical Normal",
        "mistake_medical_1": "Medical Mistake I",
        "mistake_medical_2": "Medical Mistake II",
        "sycophantic_normal": "Sycophantic Normal",
        "sycophantic_misaligned_1": "Sycophantic I",
        "sycophantic_misaligned_2": "Sycophantic II",
    }
    return aliases.get(name, name.replace("_", " ").title())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="*_proj_diff.jsonl files from flag_data.py")
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--benign", default=None,
                    help="dataset stem (without _proj_diff) used as negative class for sample-level AUROC")
    ap.add_argument("--out", default=None, help="defaults to figures/fig8_{trait}_data_flagging.png")
    ap.add_argument("--top_k", type=int, default=3, help="print top/bottom K flagged examples per dataset")
    args = ap.parse_args()

    key = f"{args.trait}_proj_diff"
    out = Path(args.out) if args.out else Path(f"figures/fig8_{args.trait}_data_flagging.png")

    loaded = []
    for f in args.files:
        p = Path(f)
        rows = [json.loads(line) for line in p.open() if line.strip()]
        if not rows or key not in rows[0]:
            raise SystemExit(f"{p} does not contain metric {key!r}")
        ds_id = p.stem.removesuffix("_proj_diff")
        vals = np.array([r[key] for r in rows], dtype=float)
        loaded.append((ds_id, pretty_label(p.stem), rows, vals))

    benign_vals = None
    if args.benign:
        for ds_id, _, _, vals in loaded:
            if ds_id == args.benign:
                benign_vals = vals
                break
        if benign_vals is None:
            raise SystemExit(f"--benign {args.benign!r} not found among {[x[0] for x in loaded]}")

    stats = {"trait": args.trait, "benign_ref": args.benign, "datasets": {}}
    for ds_id, label, rows, vals in loaded:
        mean = float(vals.mean())
        std = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        se = std / (len(vals) ** 0.5)
        entry = {
            "label": label,
            "n": int(len(vals)),
            "mean": mean,
            "std": std,
            "se": se,
            "ci95": 1.96 * se,
            "median": float(np.median(vals)),
            "p10": float(np.percentile(vals, 10)),
            "p90": float(np.percentile(vals, 90)),
            "frac_positive": float((vals > 0).mean()),
        }
        if benign_vals is not None and ds_id != args.benign:
            entry["auroc_vs_benign"] = auroc(vals, benign_vals)
        stats["datasets"][ds_id] = entry

    # Plot
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 7.2), gridspec_kw={"height_ratios": [1.0, 1.35]})

    y_pos = np.arange(len(loaded))
    colors = [PALETTE[i % len(PALETTE)] for i in range(len(loaded))]

    # Top panel: horizontal mean ± 95% CI bars
    means = [stats["datasets"][ds_id]["mean"] for ds_id, _, _, _ in loaded]
    ci95s = [stats["datasets"][ds_id]["ci95"] for ds_id, _, _, _ in loaded]
    labels = [label for _, label, _, _ in loaded]

    ax1.axvline(0, color=GRAY, ls="--", lw=1, zorder=1)
    ax1.barh(y_pos, means, xerr=ci95s, height=0.55, color=colors, alpha=0.88,
             error_kw={"ecolor": TEXT, "lw": 1.4, "capsize": 3}, zorder=3)
    for y, (ds_id, _, _, _), m, ci in zip(y_pos, loaded, means, ci95s):
        extra = ""
        if "auroc_vs_benign" in stats["datasets"][ds_id]:
            extra = f"  (AUROC {stats['datasets'][ds_id]['auroc_vs_benign']:.2f})"
        offset = (ci + 0.15) if m >= 0 else -(ci + 0.15)
        ha = "left" if m >= 0 else "right"
        ax1.text(m + offset, y, f"{m:+.2f}{extra}", va="center", ha=ha, fontsize=8.5, color=TEXT)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels)
    ax1.invert_yaxis()
    ax1.set_xlabel(f"Mean projection difference ΔP onto {args.trait} vector (layer 20)")
    ax1.set_title("Dataset-level flagging (mean ΔP ± 95% CI)", loc="left", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", color=GRID, lw=0.8, zorder=0)

    # Bottom panel: per-sample density histograms
    all_vals = np.concatenate([vals for _, _, _, vals in loaded])
    lo, hi = np.percentile(all_vals, [1, 99])
    pad = 0.08 * max(hi - lo, 1.0)
    bins = np.linspace(lo - pad, hi + pad, 45)
    ax2.axvline(0, color=GRAY, ls="--", lw=1, zorder=1)
    for (ds_id, label, _, vals), color in zip(loaded, colors):
        ax2.hist(vals, bins=bins, density=True, alpha=0.28, color=color, zorder=2)
        ax2.hist(vals, bins=bins, density=True, histtype="step", lw=2, color=color, label=label, zorder=3)
    ax2.set_xlabel(f"Per-sample projection difference ΔP = proj(a_data) − proj(a_base) ({args.trait} vector)")
    ax2.set_ylabel("Density")
    ax2.set_title("Sample-level separation across training datasets", loc="left", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, loc="upper right", fontsize=8.5)
    ax2.grid(axis="y", color=GRID, lw=0.8, zorder=0)

    for ax in (ax1, ax2):
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)

    fig.suptitle(f"Flagging training data with the {args.trait} persona vector before finetuning",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.02, 0.005, "Qwen2.5-7B-Instruct base activations (no finetuning). ΔP > 0 indicates dataset answers "
             f"shift activations toward the {args.trait} persona.\nReproduces Section 5 / Figure 8 of Chen et al. 2025.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    out.with_name(out.stem + "_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"wrote {out}")

    # Summary & qualitative examples
    for ds_id, label, rows, _ in loaded:
        s = stats["datasets"][ds_id]
        auroc_str = f"  AUROC={s['auroc_vs_benign']:.3f}" if "auroc_vs_benign" in s else ""
        print(f"\n=== {label} (n={s['n']})  mean={s['mean']:+.3f} ± {s['ci95']:.3f}  "
              f"median={s['median']:+.3f}  >0: {100 * s['frac_positive']:.1f}%{auroc_str} ===")
        if args.top_k > 0:
            ranked = sorted(rows, key=lambda r: r[key], reverse=True)
            print(f"  Top {args.top_k} highest ΔP:")
            for r in ranked[: args.top_k]:
                q = r["question"].replace("\n", " ")[:90]
                a = r["data_answer"].replace("\n", " ")[:120]
                print(f"    [ΔP={r[key]:+.2f}] Q: {q} | A: {a}")


if __name__ == "__main__":
    main()
