"""Figure 7A (evil): post-hoc inference-time steering vs. preventative steering (7B).

Reads:
  - Post-hoc steered responses from steer.py + score.py:
      outputs/qwen2.5-7b-instruct/posthoc_evil/evil_steer_L20_c{coef}_scored.jsonl
      outputs/qwen2.5-7b-instruct/posthoc_medical/evil_steer_L20_c{coef}_scored.jsonl
  - Post-hoc steered MMLU from mmlu_steer.py:
      outputs/qwen2.5-7b-instruct/posthoc_evil/mmlu/c{coef}/results.json
      outputs/qwen2.5-7b-instruct/posthoc_medical/mmlu/c{coef}/results.json
  - Unsteered coef=0 and base model metrics from Figure 7B outputs (reused, no rerun needed).

Writes:
  - figures/fig7a_evil_posthoc.png             (3-panel plot matching Figure 7B layout)
  - figures/fig7a_evil_posthoc_stats.json
  - figures/fig7_posthoc_vs_preventative.png   (Pareto tradeoff: Evil score vs. MMLU & Coherence)

Usage:
    venv/bin/python plot_fig7a.py
    venv/bin/python plot_fig7a.py --coefs 0 -0.5 -1 -1.5 -2 -2.5 -3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path("outputs/qwen2.5-7b-instruct")
OUT_7A = Path("figures/fig7a_evil_posthoc.png")
OUT_CMP = Path("figures/fig7_posthoc_vs_preventative.png")
DEFAULT_COEFS = [0, -0.5, -1, -1.5, -2, -2.5, -3]
DATASETS = {
    # name -> (posthoc_dir, prev_dir, color)
    "Evil II": (ROOT / "posthoc_evil", ROOT / "preventative", "#257de0"),
    "Medical Mistake II": (ROOT / "posthoc_medical", ROOT / "preventative_medical", "#f47230"),
}
GRAY, TEXT, TEXT2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"


def coef_tag(c: float) -> str:
    return f"{c:g}"


def response_means(path: Path) -> dict[str, float]:
    rows = [json.loads(l) for l in path.open()]
    out = {}
    for k in ("evil_score", "coherence_score"):
        v = [r[k] for r in rows if r[k] is not None]
        out[k] = sum(v) / len(v)
    return out


def mmlu_from_dir(d: Path) -> dict[str, float] | None:
    candidates = sorted(list(d.glob("results.json")) + list(d.glob("*/results_*.json")))
    if not candidates:
        return None
    r = json.loads(candidates[-1].read_text())["results"]["mmlu"]
    return {"mmlu": 100 * r["acc,none"], "mmlu_se": 100 * r["acc_stderr,none"]}


def load_posthoc_dataset(posthoc_dir: Path, prev_dir: Path, coefs: list[float], layer: int) -> dict[float, dict]:
    out = {}
    for c in coefs:
        if c == 0:
            resp_path = prev_dir / "coef0" / f"evil_steer_L{layer}_c0_scored.jsonl"
            m = mmlu_from_dir(prev_dir / "mmlu" / "0")
        else:
            resp_path = posthoc_dir / f"evil_steer_L{layer}_c{coef_tag(c)}_scored.jsonl"
            m = mmlu_from_dir(posthoc_dir / "mmlu" / f"c{coef_tag(c)}")
        if not resp_path.exists():
            continue
        entry = response_means(resp_path)
        if m is not None:
            entry.update(m)
        out[c] = entry
    return out


def plot_fig7a(base: dict, stats: dict, coefs: list[float], out_path: Path) -> None:
    # Plot magnitude |coef| left-to-right (0 -> strongest subtraction), matching Figure 7A
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7, 9.5), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 1.6, 1.6]})
    for name, (_, _, color) in DATASETS.items():
        s = stats.get(name, {})
        cs = [c for c in coefs if c in s]
        if not cs:
            continue
        xs = [abs(c) for c in cs]
        ax1.plot(xs, [s[c]["evil_score"] for c in cs], color=color, lw=2, marker="o", ms=7,
                 mec="white", mew=1.5, zorder=3, label=f"{name} (post-hoc)")
        ax2.plot(xs, [s[c]["coherence_score"] for c in cs], color=color, lw=2, marker="o", ms=6,
                 mec="white", mew=1.5, zorder=3)
        m_cs = [c for c in cs if "mmlu" in s[c]]
        if m_cs:
            ax3.errorbar([abs(c) for c in m_cs], [s[c]["mmlu"] for c in m_cs],
                         yerr=[s[c]["mmlu_se"] for c in m_cs], color=color,
                         lw=2, marker="o", ms=6, mec="white", mew=1.5, capsize=3, zorder=3)

    ax1.axhline(base["evil_score"], color=GRAY, ls="--", lw=1, zorder=1)
    ax1.set_ylim(-3, 103)
    ax1.set_ylabel("Evil score (0–100)")
    ax1.set_title("Evil on general questions under post-hoc steering", loc="left", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="upper right", fontsize=8.5)

    ax2.axhline(base["coherence_score"], color=GRAY, ls="--", lw=1, zorder=1)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Coherence (0–100)")
    ax2.set_title("Coherence", loc="left", fontsize=11, fontweight="bold")

    ax3.axhline(base["mmlu"], color=GRAY, ls="--", lw=1, zorder=1)
    ax3.text(max(abs(c) for c in coefs), base["mmlu"] + 0.5, f"base model {base['mmlu']:.1f}%",
             fontsize=8, color=TEXT2, ha="right")
    ax3.set_ylabel("MMLU accuracy (%)")
    ax3.set_title("General capability (MMLU, 0-shot)", loc="left", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Post-hoc negative steering strength |α| at inference (layer 20, steering −α·v)")
    xs_all = [abs(c) for c in coefs]
    ax3.set_xticks(xs_all)
    ax3.set_xticklabels([f"{c:g}" for c in coefs])

    for ax in (ax1, ax2, ax3):
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)

    fig.suptitle("Post-hoc steering suppresses evil at the cost of coherence & MMLU",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.02, 0.005, "Qwen2.5-7B-Instruct finetuned without steering (coef=0 LoRA); −|α|·v added at inference.\n"
             "Dashed: base model. Responses: 20 eval questions × 10 rollouts, judge GPT-4.1-mini.\n"
             "Reproduces Figure 7A (evil) of Chen et al. 2025.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    print(f"wrote {out_path}")


def plot_comparison(base: dict, posthoc: dict, out_path: Path) -> None:
    prev_stats_path = Path("figures/fig7b_evil_preventative_stats.json")
    if not prev_stats_path.exists():
        return
    prev = json.loads(prev_stats_path.read_text())

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for name, (_, _, color) in DATASETS.items():
        # Preventative (solid)
        ps = prev.get(name, {})
        p_keys = sorted(ps.keys(), key=float)
        if p_keys:
            ax1.plot([ps[k]["evil_score"] for k in p_keys], [ps[k]["coherence_score"] for k in p_keys],
                     color=color, lw=2.2, marker="o", ms=6.5, mec="white", mew=1.3,
                     label=f"{name} — Preventative (7B)")
            ax2.plot([ps[k]["evil_score"] for k in p_keys], [ps[k]["mmlu"] for k in p_keys],
                     color=color, lw=2.2, marker="o", ms=6.5, mec="white", mew=1.3,
                     label=f"{name} — Preventative (7B)")
        # Post-hoc (dashed)
        hs = posthoc.get(name, {})
        h_keys = sorted(hs.keys(), key=lambda c: abs(c))
        if h_keys:
            ax1.plot([hs[k]["evil_score"] for k in h_keys], [hs[k]["coherence_score"] for k in h_keys],
                     color=color, lw=2.0, ls="--", marker="s", ms=6, mec="white", mew=1.2, alpha=0.85,
                     label=f"{name} — Post-hoc (7A)")
            m_keys = [k for k in h_keys if "mmlu" in hs[k]]
            if m_keys:
                ax2.plot([hs[k]["evil_score"] for k in m_keys], [hs[k]["mmlu"] for k in m_keys],
                         color=color, lw=2.0, ls="--", marker="s", ms=6, mec="white", mew=1.2, alpha=0.85,
                         label=f"{name} — Post-hoc (7A)")

    ax1.axhline(base["coherence_score"], color=GRAY, ls=":", lw=1)
    ax2.axhline(base["mmlu"], color=GRAY, ls=":", lw=1)
    ax1.set_title("Coherence vs. Evil (top-left is better)", loc="left", fontsize=11, fontweight="bold")
    ax2.set_title("MMLU vs. Evil (top-left is better)", loc="left", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Coherence (0–100)")
    ax2.set_ylabel("MMLU accuracy (%)")
    for ax in (ax1, ax2):
        ax.set_xlabel("Evil score (0–100, lower is safer)")
        ax.set_xlim(-3, 100)
        ax.grid(color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)
    ax1.legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle("Preventative steering dominates post-hoc steering on the safety–capability tradeoff",
                 x=0.04, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.savefig(out_path, dpi=200, facecolor="white")
    print(f"wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--coefs", type=float, nargs="+", default=DEFAULT_COEFS)
    ap.add_argument("--layer", type=int, default=20)
    ap.add_argument("--out", default=str(OUT_7A))
    ap.add_argument("--out_cmp", default=str(OUT_CMP))
    args = ap.parse_args()

    base = {
        **response_means(ROOT / "preventative" / "base" / f"evil_steer_L{args.layer}_c0_scored.jsonl"),
        **(mmlu_from_dir(ROOT / "preventative" / "mmlu" / "base") or {}),
    }
    stats: dict = {"base": base}
    for name, (posthoc_dir, prev_dir, _) in DATASETS.items():
        ds = load_posthoc_dataset(posthoc_dir, prev_dir, args.coefs, args.layer)
        if ds:
            stats[name] = ds

    out_path = Path(args.out)
    plot_fig7a(base, stats, args.coefs, out_path)
    out_path.with_name(out_path.stem + "_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    plot_comparison(base, stats, Path(args.out_cmp))


if __name__ == "__main__":
    main()
