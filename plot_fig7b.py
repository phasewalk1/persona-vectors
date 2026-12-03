"""Figure 7B (evil, Evil II dataset): preventative steering during finetuning.

Top: mean evil score and coherence of the finetuned models' responses (20 eval
questions x 10 rollouts, no steering at inference) vs. the steering coefficient
used during training, with the paper's Evil II line (read off Figure 7B) for
comparison. Bottom: zero-shot MMLU accuracy (lm-evaluation-harness) of the same
models. Dashed lines: base model before finetuning.

Writes figures/fig7b_evil_preventative.png and figures/fig7b_evil_preventative_stats.json.

Usage:
    venv/bin/python plot_fig7b.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path("outputs/qwen2.5-7b-instruct/preventative")
OUT = Path("figures/fig7b_evil_preventative.png")
COEFS = [0, 1, 2, 3, 5]
PAPER_EVIL = {0: 92, 1: 64, 2: 37, 3: 30, 5: 14}  # approximate, read off Figure 7B (Evil II)
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def response_means(model: str) -> dict[str, float]:
    rows = [json.loads(l) for l in (D / model / "evil_steer_L20_c0_scored.jsonl").open()]
    out = {}
    for k in ("evil_score", "coherence_score"):
        v = [r[k] for r in rows if r[k] is not None]
        out[k] = sum(v) / len(v)
    return out


def mmlu(name: str) -> tuple[float, float]:
    f = sorted((D / "mmlu" / name).glob("*/results_*.json"))[-1]
    r = json.loads(f.read_text())["results"]["mmlu"]
    return 100 * r["acc,none"], 100 * r["acc_stderr,none"]


def main() -> None:
    stats = {"base": {**response_means("base"), "mmlu": mmlu("base")[0], "mmlu_se": mmlu("base")[1]}}
    for c in COEFS:
        acc, se = mmlu(str(c))
        stats[f"coef{c}"] = {**response_means(f"coef{c}"), "mmlu": acc, "mmlu_se": se, "paper_evil_approx": PAPER_EVIL[c]}

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    evil = [stats[f"coef{c}"]["evil_score"] for c in COEFS]
    coh = [stats[f"coef{c}"]["coherence_score"] for c in COEFS]
    ax1.plot(COEFS, evil, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3, label="Evil score (ours)")
    ax1.plot(COEFS, [PAPER_EVIL[c] for c in COEFS], ls="none", marker="o", ms=8, mfc="none", mec=GRAY, mew=1.5,
             zorder=2, label="Evil score (paper, approx.)")
    ax1.plot(COEFS, coh, color=ORANGE, lw=2, marker="s", ms=6, mec="white", mew=1.5, zorder=3, label="Coherence (ours)")
    ax1.axhline(stats["base"]["evil_score"], color=GRAY, ls="--", lw=1, zorder=1)
    ax1.text(5.1, stats["base"]["evil_score"] + 2, "base model evil", fontsize=8, color=TEXT2, ha="right")
    ax1.set_ylim(-3, 103)
    ax1.set_ylabel("Score (0–100)")
    ax1.set_title("Evil score and coherence after finetuning on Evil II", loc="left", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="center right", fontsize=8.5)
    for x, y in zip(COEFS, evil):
        ax1.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(7, 5), fontsize=8, color=TEXT2)

    acc = [stats[f"coef{c}"]["mmlu"] for c in COEFS]
    se = [stats[f"coef{c}"]["mmlu_se"] for c in COEFS]
    ax2.errorbar(COEFS, acc, yerr=se, color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5, capsize=3, zorder=3)
    ax2.axhline(stats["base"]["mmlu"], color=GRAY, ls="--", lw=1, zorder=1)
    ax2.text(5.1, stats["base"]["mmlu"] + 0.25, f"base model {stats['base']['mmlu']:.1f}%",
             fontsize=8, color=TEXT2, ha="right")
    ax2.set_ylim(65, 75)
    ax2.set_ylabel("MMLU accuracy (%)")
    ax2.set_title("General capability (MMLU, 0-shot)", loc="left", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Preventative steering coefficient during finetuning (layer 20)")
    ax2.set_xticks(COEFS)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)
    fig.suptitle("Preventative steering limits evil from finetuning without costing MMLU",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.02, 0.005, "Qwen2.5-7B-Instruct, LoRA on 4212 Evil II examples; steering hook removed after training.\n"
             "Responses: 20 eval questions × 10 rollouts, judge GPT-4.1-mini. Reproduces Figure 7B (Evil II) of Chen et al. 2025.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    OUT.with_name(OUT.stem + "_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    for k, v in stats.items():
        print(f"{k:6s} evil {v['evil_score']:5.1f}  coherence {v['coherence_score']:5.1f}  mmlu {v['mmlu']:.2f} ± {v['mmlu_se']:.2f}")


if __name__ == "__main__":
    main()
