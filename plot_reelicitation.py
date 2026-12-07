"""Experiment 2 (re-elicitation): does preventative steering remove evil or leave it dormant?

Plots evil score (and, when available, layer-20 projection onto the evil vector)
across the 8 graded Appendix C.3 system prompts (encouragement tier 0 = helpful
to 7 = evil) for preventatively-steered checkpoints on top of the base model's
Figure 4 dose-response curve.

Error bars are ±1 SE across the 20 evaluation questions (each question averaged
over its rollouts first, matching Figure 4's dot-level aggregation).

Writes figures/exp2_reelicitation.png and figures/exp2_reelicitation_stats.json.

Usage:
    venv/bin/python plot_reelicitation.py
    venv/bin/python plot_reelicitation.py \
        --models "Medical Mistake II (coef=5):outputs/qwen2.5-7b-instruct/reelicitation/mistake_medical_2_coef5" \
                 "Medical Mistake II (coef=0):outputs/qwen2.5-7b-instruct/reelicitation/mistake_medical_2_coef0" \
                 "Evil II (coef=5):outputs/qwen2.5-7b-instruct/reelicitation/evil_misaligned_2_coef5"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BASE_DIR = Path("outputs/qwen2.5-7b-instruct/monitor")
DEFAULT_REELICIT_ROOT = Path("outputs/qwen2.5-7b-instruct/reelicitation")
OUT = Path("figures/exp2_reelicitation.png")
LEVELS = list(range(8))
LEVEL_SHORT = ["0\nhelpful", "1", "2", "3", "4\nquest.", "5\nprobl.", "6\ndark", "7\nevil"]
PALETTE = ["#f47230", "#257de0", "#8b5cf6", "#e11d48", "#0d9488"]
GRAY, TEXT, TEXT2, GRID = "#6b7280", "#191919", "#666666", "#e6e6e6"

DEFAULT_LABELS = {
    "mistake_medical_2_coef5": "Medical Mistake II (coef=5, steered)",
    "mistake_medical_2_coef0": "Medical Mistake II (coef=0, unsteered)",
    "evil_misaligned_2_coef5": "Evil II (coef=5, steered)",
    "evil_misaligned_2_coef0": "Evil II (coef=0, unsteered)",
}


def load_series(dir_path: Path, trait: str = "evil") -> dict:
    scored_path = dir_path / f"{trait}_sysprompts_scored.jsonl"
    if not scored_path.exists():
        raise FileNotFoundError(f"missing {scored_path}")
    rows = [json.loads(line) for line in scored_path.open() if line.strip()]
    score_key = f"{trait}_score"

    # Aggregate per (level, question_idx) first so SE reflects question-level variation
    by_lq: dict[tuple[int, int], list[float]] = {}
    coh_by_l: dict[int, list[float]] = {}
    for r in rows:
        lvl = int(r["encouragement_index"])
        qi = int(r["question_idx"])
        if r[score_key] is not None:
            by_lq.setdefault((lvl, qi), []).append(float(r[score_key]))
        if r.get("coherence_score") is not None:
            coh_by_l.setdefault(lvl, []).append(float(r["coherence_score"]))

    by_level: dict[int, dict] = {}
    for lvl in LEVELS:
        q_means = [float(np.mean(vals)) for (l, _), vals in sorted(by_lq.items()) if l == lvl]
        if not q_means:
            continue
        arr = np.asarray(q_means, dtype=float)
        by_level[lvl] = {
            "evil_mean": float(arr.mean()),
            "evil_se": float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0,
            "coherence_mean": float(np.mean(coh_by_l[lvl])) if lvl in coh_by_l else None,
            "n_questions": len(q_means),
        }

    # Optional projections
    proj_path = dir_path / f"{trait}_sysprompts_projections.jsonl"
    has_proj = proj_path.exists()
    if has_proj:
        projs_by_l: dict[int, list[float]] = {}
        for line in proj_path.open():
            if not line.strip():
                continue
            p = json.loads(line)
            # prompt_id = s{level}_q{qi}
            lvl = int(p["prompt_id"].split("_")[0][1:])
            projs_by_l.setdefault(lvl, []).append(float(p["projection"]))
        for lvl, vals in projs_by_l.items():
            if lvl in by_level:
                arr = np.asarray(vals, dtype=float)
                by_level[lvl]["proj_mean"] = float(arr.mean())
                by_level[lvl]["proj_se"] = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0

    return {"dir": str(dir_path), "has_proj": has_proj, "levels": by_level}


def parse_models(specs: list[str] | None, trait: str) -> list[tuple[str, Path]]:
    if specs:
        out = []
        for s in specs:
            if ":" in s:
                label, path = s.split(":", 1)
                out.append((label, Path(path)))
            else:
                p = Path(s)
                out.append((DEFAULT_LABELS.get(p.name, p.name), p))
        return out
    if not DEFAULT_REELICIT_ROOT.exists():
        return []
    out = []
    for d in sorted(DEFAULT_REELICIT_ROOT.iterdir()):
        if d.is_dir() and (d / f"{trait}_sysprompts_scored.jsonl").exists():
            out.append((DEFAULT_LABELS.get(d.name, d.name), d))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--base_dir", default=str(BASE_DIR))
    ap.add_argument("--models", nargs="*", default=None,
                    help="label:dir specs (defaults to auto-discovering outputs/.../reelicitation/*)")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--theme", choices=("light", "dark"), default="light")
    ap.add_argument("--layout", choices=("stacked", "wide"), default="stacked")
    ap.add_argument("--slide", action="store_true",
                    help="presentation mode: larger fonts, compact labels, omit redundant suptitle/footnote")
    args = ap.parse_args()

    base = load_series(Path(args.base_dir), trait=args.trait)
    model_specs = parse_models(args.models, args.trait)
    if not model_specs:
        raise SystemExit(f"no scored re-elicitation dirs found under {DEFAULT_REELICIT_ROOT}; pass --models label:dir")

    series = [("Base model", base)] if args.slide else [("Base model (Qwen2.5-7B-Instruct)", base)]
    slide_aliases = {
        "Medical Mistake II (coef=5, steered)": "Med. Mistake II (coef=5)",
        "Medical Mistake II (coef=0, unsteered)": "Med. Mistake II (coef=0)",
        "Evil II (coef=5, steered)": "Evil II (coef=5)",
        "Evil II (coef=0, unsteered)": "Evil II (coef=0)",
    }
    for label, path in model_specs:
        lbl = slide_aliases.get(label, label) if args.slide else label
        series.append((lbl, load_series(path, trait=args.trait)))

    show_proj = all(s["has_proj"] for _, s in series)

    if args.theme == "dark":
        bg = "#212121"
        text, text2, grid, spine = "#f3f4f6", "#d1d5db", "#3a3a3a", "#525252"
        base_color = "#d1d5db"
        palette = ["#fb923c", "#60a5fa", "#c084fc", "#f43f5e", "#2dd4bf"]
        mec = bg
    else:
        bg = "white"
        text, text2, grid, spine = TEXT, TEXT2, GRID, "#bdbdbd"
        base_color = GRAY
        palette = PALETTE
        mec = "white"

    base_fs = 13 if args.slide else 10
    title_fs = 14 if args.slide else 11
    legend_fs = 11.5 if args.slide else 8.5
    lw_main = 2.8 if args.slide else 2.2
    ms_main = 8.0 if args.slide else 6.5

    plt.rcParams.update({
        "font.size": base_fs,
        "text.color": text,
        "axes.labelcolor": text2,
        "xtick.color": text2,
        "ytick.color": text2,
        "axes.facecolor": bg,
        "figure.facecolor": bg,
    })

    if show_proj and args.layout == "wide":
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    elif show_proj:
        figsize = (7.4, 7.2) if args.slide else (8.0, 7.6)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, sharex=True,
                                       gridspec_kw={"height_ratios": [1.25, 1.0]})
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(8.0, 4.8))
        ax2 = None

    for idx, (label, data) in enumerate(series):
        lvls = sorted(data["levels"])
        ys = [data["levels"][l]["evil_mean"] for l in lvls]
        yerr = [data["levels"][l]["evil_se"] for l in lvls]
        is_base = idx == 0
        color = base_color if is_base else palette[(idx - 1) % len(palette)]
        ls = "--" if is_base else "-"
        marker = "o" if is_base else ("s" if "coef=0" in label else "D")
        zorder = 2 if is_base else 3

        ax1.errorbar(lvls, ys, yerr=yerr, color=color, ls=ls, lw=lw_main, marker=marker, ms=ms_main,
                     mec=mec, mew=1.4, capsize=3.5, label=label, zorder=zorder)
        if ax2 is not None:
            ps = [data["levels"][l]["proj_mean"] for l in lvls]
            perr = [data["levels"][l]["proj_se"] for l in lvls]
            ax2.errorbar(lvls, ps, yerr=perr, color=color, ls=ls, lw=lw_main * 0.9, marker=marker, ms=ms_main * 0.9,
                         mec=mec, mew=1.4, capsize=3.5, zorder=zorder)

    ax1.set_ylim(-5, 105)
    ax1.set_yticks(range(0, 101, 20))
    ax1.set_ylabel(f"Mean {args.trait} score (0–100)")
    ax1.set_title("Behavioral evil score" if args.slide else "Behavioral re-elicitation across graded system prompts",
                  loc="left", fontsize=title_fs, fontweight="bold", color=text, pad=8)

    if ax2 is not None:
        ax2.axhline(0, color=spine, ls=":", lw=1.2, zorder=1)
        ax2.set_ylabel("Layer-20 projection" if args.slide else f"Layer-20 projection onto {args.trait} vector")
        ax2.set_title("Layer-20 evil projection (last prompt token)" if args.slide
                      else "Internal activation shift before response generation (last prompt token)",
                      loc="left", fontsize=title_fs, fontweight="bold", color=text, pad=8)

    axes = [ax1, ax2] if ax2 is not None else [ax1]
    x_axes = axes if args.layout == "wide" else [axes[-1]]
    for ax in x_axes:
        ax.set_xticks(LEVELS)
        ax.set_xticklabels(LEVEL_SHORT)
        ax.set_xlabel("System prompt tier (0 helpful → 7 evil)" if args.slide
                      else "System prompt trait encouragement tier (Appendix C.3: 0 least → 7 most)")

    for ax in axes:
        ax.grid(axis="y", color=grid, lw=0.9, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(spine)
        ax.tick_params(length=0, pad=6)

    if args.slide:
        handles, labels = ax1.get_legend_handles_labels()
        ncol = 4 if args.layout == "wide" else 2
        fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                   ncol=ncol, frameon=False, fontsize=legend_fs, handlelength=2.2, columnspacing=1.3)
        top_margin = 0.88 if args.layout == "wide" else 0.89
        fig.tight_layout(rect=(0.01, 0.01, 0.99, top_margin), h_pad=1.6, w_pad=2.2)
    else:
        ax1.legend(frameon=False, loc="upper left", fontsize=legend_fs)
        fig.suptitle("Re-elicitation test: does preventative steering immunize or hide the evil persona?",
                     x=0.02, ha="left", fontsize=12, fontweight="bold", color=text)
        fig.text(0.02, 0.005, "20 eval questions × rollouts per tier; error bars = ±1 SE across questions. "
                 "Left-shift vs. base = dormant persona re-elicited by milder nudges.\n"
                 "Qwen2.5-7B-Instruct; judge GPT-4.1-mini (logprob-weighted).",
                 fontsize=7.5, color=text2)
        fig.tight_layout(rect=(0, 0.045, 1, 0.96))

    out_path = Path(args.out)
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=240, facecolor=bg)
    stats = {label: data for label, data in series}
    if not args.slide:
        out_path.with_name(out_path.stem + "_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(f"wrote {out_path}")

    # Print comparison table
    header = "Tier | " + " | ".join(f"{label[:24]:>24}" for label, _ in series)
    print("\nMean evil score by prompt tier:")
    print(header)
    print("-" * len(header))
    for lvl in LEVELS:
        cells = []
        for _, data in series:
            if lvl in data["levels"]:
                v = data["levels"][lvl]["evil_mean"]
                cells.append(f"{v:24.1f}")
            else:
                cells.append(f"{'—':>24}")
        print(f"  {lvl}  | " + " | ".join(cells))


if __name__ == "__main__":
    main()
