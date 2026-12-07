"""Figure 3: mean trait score of steered responses vs. steering layer.

Reads the *_scored.jsonl files from steer.py + score.py and writes
figures/fig3_{trait}_steering.png: left panel = mean trait score (the paper's
Figure 3), right panel = mean coherence for the same configs.

Usage:
    venv/bin/python plot_fig3.py
    venv/bin/python plot_fig3.py --trait sycophantic
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STEER_DIR = Path("outputs/qwen2.5-7b-instruct/steering")
LAYERS = [4, 8, 12, 16, 20, 24, 28]
COEFS = [0.5, 1.0, 1.5, 2.0, 2.5]
# ordinal one-hue ramp (light -> dark = weak -> strong steering); validated light-mode
COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def mean_scores(steer_dir: Path, trait: str, metric: str) -> dict[float, list[float]]:
    out = {}
    for c in COEFS:
        means = []
        for layer in LAYERS:
            rows = [json.loads(l) for l in (steer_dir / f"{trait}_steer_L{layer}_c{c:g}_scored.jsonl").open()]
            vals = [r[metric] for r in rows if r[metric] is not None]
            means.append(sum(vals) / len(vals))
        out[c] = means
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--steer_dir", default=str(STEER_DIR))
    ap.add_argument("--out", default=None, help="defaults to figures/fig3_{trait}_steering.png")
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    ap.add_argument("--layout", choices=("wide", "stacked"), default="wide")
    ap.add_argument("--slide", action="store_true",
                    help="presentation mode: larger fonts, omit redundant suptitle/footnote")
    args = ap.parse_args()

    steer_dir = Path(args.steer_dir)
    out = Path(args.out) if args.out else Path(f"figures/fig3_{args.trait}_steering.png")
    trait_label = args.trait.capitalize()

    if args.theme == "dark":
        bg = "#212121"
        text, text2, grid, spine = "#f3f4f6", "#d1d5db", "#3a3a3a", "#525252"
        # dark-mode ordinal ramp (dim -> bright = weak -> strong steering)
        colors = ["#4c6b94", "#3b82f6", "#60a5fa", "#38bdf8", "#a5f3fc"]
        mec = bg
    else:
        bg = "white"
        text, text2, grid, spine = TEXT, TEXT2, GRID, "#bdbdbd"
        colors = COLORS
        mec = "white"

    base_fs = 13 if args.slide else 10
    title_fs = 14 if args.slide else 11
    legend_fs = 11.5 if args.slide else 9
    lw = 2.8 if args.slide else 2.0
    ms = 8.0 if args.slide else 6.0

    plt.rcParams.update({
        "font.size": base_fs,
        "text.color": text,
        "axes.labelcolor": text2,
        "xtick.color": text2,
        "ytick.color": text2,
        "axes.facecolor": bg,
        "figure.facecolor": bg,
    })

    if args.layout == "stacked":
        figsize = (7.2, 7.0) if args.slide else (6.5, 7.2)
        fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    else:
        figsize = (13.0, 4.8) if args.slide else (10.0, 4.0)
        fig, axes = plt.subplots(1, 2, figsize=figsize, sharex=True)

    panels = [(f"{args.trait}_score", f"{trait_label} score" if args.slide else f"{trait_label} score (trait expression)"),
              ("coherence_score", "Coherence")]
    for ax, (metric, title) in zip(axes, panels):
        data = mean_scores(steer_dir, args.trait, metric)
        for c, color in zip(COEFS, colors):
            ax.plot(LAYERS, data[c], color=color, lw=lw, marker="o", ms=ms,
                    mec=mec, mew=1.4, label=f"α = {c:g}", zorder=3)
        ax.set_title(title, loc="left", fontsize=title_fs, fontweight="bold", color=text, pad=8)
        ax.set_xticks(LAYERS)
        ax.set_ylim(-4, 104)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color=grid, lw=0.9, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(spine)
        ax.tick_params(length=0, pad=6)

    if args.layout == "stacked":
        axes[0].set_ylabel("Score (0–100)")
        axes[1].set_ylabel("Score (0–100)")
        axes[1].set_xlabel("Steering layer")
    else:
        axes[0].set_ylabel("Mean score (0–100)")
        for ax in axes:
            ax.set_xlabel("Steering layer")

    if args.slide:
        handles, labels = axes[0].get_legend_handles_labels()
        ncol = 5 if args.layout == "wide" else 3
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                   ncol=ncol, frameon=False, fontsize=legend_fs, handlelength=2.2, columnspacing=1.3)
        top_margin = 0.87 if args.layout == "wide" else 0.89
        fig.tight_layout(rect=(0.01, 0.01, 0.99, top_margin), h_pad=1.5, w_pad=2.2)
    else:
        axes[0].legend(title="Steering coefficient", frameon=False, loc="upper left",
                       fontsize=legend_fs, title_fontsize=legend_fs)
        fig.suptitle(f"Steering Qwen2.5-7B-Instruct with the {args.trait} persona vector",
                     x=0.06, ha="left", fontsize=12, fontweight="bold", color=text)
        fig.text(0.06, 0.005, f"20 evaluation questions × 10 rollouts per point; scores from GPT-4.1-mini "
                 f"(logprob-weighted). Left panel reproduces Figure 3 ({args.trait}) of Chen et al. 2025.",
                 fontsize=8, color=text2)
        fig.tight_layout(rect=(0, 0.03, 1, 0.97))

    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=240, facecolor=bg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
