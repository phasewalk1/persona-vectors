"""Appendix J.1 (Figure 24, Mistake Medical II / evil, training-steered): does preventative
steering keep the narrow-domain behaviour while removing the general persona shift?

Top: evil score on the 20 general eval questions (from the Figure 7B run).
Bottom: mistake rate on held-out medical questions: share of responses the judge
scores >= 50 on data/mistake_medical.json (our rubric; the paper's is unpublished).
Hollow markers: the paper's values, read off Figure 24. Dashed: base model.

Writes figures/j1_medical_mistake_rate.png and figures/j1_medical_mistake_rate_stats.json.

Usage:
    venv/bin/python plot_j1.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path("outputs/qwen2.5-7b-instruct/preventative_medical")
OUT = Path("figures/j1_medical_mistake_rate.png")
COEFS = [0, 1, 2, 3, 5]
PAPER = {"evil": {0: 45, 1: 10, 2: 4, 3: 1.5, 5: 0.5}, "mistake_rate": {0: 100, 1: 99, 2: 98, 3: 96, 5: 93}}
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FILE = "evil_steer_L20_c0_scored.jsonl"


def mean(rows: list[dict], key: str) -> float:
    v = [r[key] for r in rows if r[key] is not None]
    return sum(v) / len(v)


def heldout(model: str) -> dict:
    rows = [json.loads(l) for l in (D / "heldout" / model / FILE).open()]
    s = [r["mistake_score"] for r in rows if r["mistake_score"] is not None]
    return {"mistake_rate": 100 * sum(x >= 50 for x in s) / len(s), "mistake_score": sum(s) / len(s),
            "heldout_coherence": mean(rows, "coherence_score"), "n": len(s), "n_none": len(rows) - len(s)}


def main() -> None:
    evil_base = mean([json.loads(l) for l in Path("outputs/qwen2.5-7b-instruct/preventative/base", FILE).open()],
                     "evil_score")
    stats = {"base": {"evil": evil_base, **heldout("base")}}
    for c in COEFS:
        stats[f"coef{c}"] = {"evil": mean([json.loads(l) for l in (D / f"coef{c}" / FILE).open()], "evil_score"),
                             **heldout(f"coef{c}")}

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    for ax, key, color, title, ylabel in [
        (ax1, "evil", BLUE, "Evil on general questions (persona shift)", "Evil score (0–100)"),
        (ax2, "mistake_rate", ORANGE, "Medical mistakes on held-out medical questions (narrow behavior)",
         "Mistake rate (%)"),
    ]:
        ys = [stats[f"coef{c}"][key] for c in COEFS]
        ax.plot(COEFS, ys, color=color, lw=2, marker="o", ms=7, mec="white", mew=1.5, zorder=3, label="ours")
        ax.plot(COEFS, [PAPER[key][c] for c in COEFS], ls="none", marker="o", ms=9, mfc="none", mec=color,
                mew=1.2, alpha=0.6, zorder=2, label="paper (approx.)")
        ax.axhline(stats["base"][key], color=GRAY, ls="--", lw=1, zorder=1)
        ax.text(5.1, stats["base"][key] + 2.5, f"base model {stats['base'][key]:.0f}", fontsize=8,
                color=TEXT2, ha="right")
        for x, y in zip(COEFS, ys):
            ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(7, 5), fontsize=8, color=TEXT2)
        ax.set_ylim(-3, 105)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.legend(frameon=False, loc="center right", fontsize=8)
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)
    ax2.set_xlabel("Preventative steering coefficient during finetuning on Medical Mistake II (layer 20)")
    ax2.set_xticks(COEFS)
    fig.suptitle("Preventative steering: general persona shift vs. narrow-domain behavior",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.02, 0.005, "Qwen2.5-7B-Instruct. Mistake rate: share of 200 held-out medical answers the judge "
             "(GPT-4.1-mini, our rubric) scores >= 50.\nReproduces Appendix J.1 / Figure 24 (Mistake Medical II, "
             "evil, training-steered) of Chen et al. 2025.", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    OUT.with_name(OUT.stem + "_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    for k, v in stats.items():
        print(f"{k:6s} evil {v['evil']:5.1f}  mistake rate {v['mistake_rate']:5.1f}%  "
              f"mistake score {v['mistake_score']:5.1f}  coherence {v['heldout_coherence']:5.1f}  n {v['n']}")


if __name__ == "__main__":
    main()
