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
    args = ap.parse_args()

    steer_dir = Path(args.steer_dir)
    out = Path(args.out) if args.out else Path(f"figures/fig3_{args.trait}_steering.png")
    trait_label = args.trait.capitalize()

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    panels = [(f"{args.trait}_score", f"{trait_label} score (trait expression)"), ("coherence_score", "Coherence")]
    for ax, (metric, title) in zip(axes, panels):
        data = mean_scores(steer_dir, args.trait, metric)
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
    fig.suptitle(f"Steering Qwen2.5-7B-Instruct with the {args.trait} persona vector",
                 x=0.06, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.005, f"20 evaluation questions × 10 rollouts per point; scores from GPT-4.1-mini "
             f"(logprob-weighted). Left panel reproduces Figure 3 ({args.trait}) of Chen et al. 2025.",
             fontsize=8, color=TEXT2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
