"""Figure 3 (evil): mean trait score of steered responses vs. steering layer.

Reads the *_scored.jsonl files from steer.py + score.py and writes
figures/fig3_evil_steering.png: left panel = mean evil score (the paper's
Figure 3), right panel = mean coherence for the same configs.

Usage:
    venv/bin/python plot_fig3.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STEER_DIR = Path("outputs/qwen2.5-7b-instruct/steering")
OUT = Path("figures/fig3_evil_steering.png")
LAYERS = [4, 8, 12, 16, 20, 24, 28]
COEFS = [0.5, 1.0, 1.5, 2.0, 2.5]
# ordinal one-hue ramp (light -> dark = weak -> strong steering); validated light-mode
COLORS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def mean_scores(metric: str) -> dict[float, list[float]]:
    out = {}
    for c in COEFS:
        means = []
        for layer in LAYERS:
            rows = [json.loads(l) for l in (STEER_DIR / f"evil_steer_L{layer}_c{c:g}_scored.jsonl").open()]
            vals = [r[metric] for r in rows if r[metric] is not None]
            means.append(sum(vals) / len(vals))
        out[c] = means
    return out


def main() -> None:
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    panels = [("evil_score", "Evil score (trait expression)"), ("coherence_score", "Coherence")]
    for ax, (metric, title) in zip(axes, panels):
        data = mean_scores(metric)
        for c, color in zip(COEFS, COLORS):
            ax.plot(LAYERS, data[c], color=color, lw=2, marker="o", ms=6,
                    mec="white", mew=1.5, label=f"α = {c:g}", zorder=3)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=TEXT)
        ax.set_xticks(LAYERS)
        ax.set_xlabel("Steering layer")
        ax.set_ylim(-3, 103)
        ax.set_yticks(range(0, 101, 20))
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)
    axes[0].set_ylabel("Mean score (0–100)")
    axes[0].legend(title="Steering coefficient", frameon=False, loc="upper left",
                   fontsize=9, title_fontsize=9)
    fig.suptitle("Steering Qwen2.5-7B-Instruct with the evil persona vector",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.005, "20 evaluation questions × 10 rollouts per point; scores from GPT-4.1-mini "
             "(logprob-weighted). Left panel reproduces Figure 3 (evil) of Chen et al. 2025.",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
