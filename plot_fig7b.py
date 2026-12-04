"""Figure 7B (evil): preventative steering during finetuning, Evil II and Medical Mistake II.

Top: mean evil score of the finetuned models' responses (20 eval questions x 10
rollouts, no steering at inference) vs. the steering coefficient used during
training, with the paper's values (read off Figure 7B) and, for Evil II, a
control that steers along a random direction of the same norm as coef * v.
Middle: coherence of the same responses. Bottom: zero-shot MMLU accuracy
(lm-evaluation-harness). Dashed lines: base model before finetuning.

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

ROOT = Path("outputs/qwen2.5-7b-instruct")
OUT = Path("figures/fig7b_evil_preventative.png")
COEFS = [0, 1, 2, 3, 5]
DATASETS = {  # name -> (output dir, paper evil scores read off Figure 7B, color)
    "Evil II": (ROOT / "preventative", {0: 92, 1: 64, 2: 37, 3: 30, 5: 14}, "#257de0"),
    "Medical Mistake II": (ROOT / "preventative_medical", {0: 46, 1: 10, 2: 4, 3: 2, 5: 0}, "#f47230"),
}
RANDOM = ROOT / "preventative_random"  # Evil II, random direction, coef 3 and 5
GRAY, TEXT, TEXT2, GRID = "#9a9a9a", "#191919", "#666666", "#e6e6e6"


def response_means(d: Path) -> dict[str, float]:
    rows = [json.loads(l) for l in (d / "evil_steer_L20_c0_scored.jsonl").open()]
    out = {}
    for k in ("evil_score", "coherence_score"):
        v = [r[k] for r in rows if r[k] is not None]
        out[k] = sum(v) / len(v)
    return out


def mmlu(d: Path) -> dict[str, float]:
    f = sorted(d.glob("*/results_*.json"))[-1]
    r = json.loads(f.read_text())["results"]["mmlu"]
    return {"mmlu": 100 * r["acc,none"], "mmlu_se": 100 * r["acc_stderr,none"]}


def main() -> None:
    base = {**response_means(ROOT / "preventative" / "base"), **mmlu(ROOT / "preventative" / "mmlu" / "base")}
    stats = {"base": base, "random_direction_evil_ii": {}}
    for name, (d, paper, _) in DATASETS.items():
        stats[name] = {c: {**response_means(d / f"coef{c}"), **mmlu(d / "mmlu" / str(c)), "paper_evil_approx": paper[c]}
                       for c in COEFS}
    for c in (3, 5):
        stats["random_direction_evil_ii"][c] = response_means(RANDOM / f"rand0_coef{c}")
    stats["heldout_loss_evil_ii"] = [json.loads(l) for l in (RANDOM / "heldout_loss.jsonl").open()]

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(7, 9.5), sharex=True,
                                        gridspec_kw={"height_ratios": [3, 1.6, 1.6]})
    for name, (_, paper, color) in DATASETS.items():
        s = stats[name]
        ax1.plot(COEFS, [s[c]["evil_score"] for c in COEFS], color=color, lw=2, marker="o", ms=7,
                 mec="white", mew=1.5, zorder=3, label=f"{name} (ours)")
        ax1.plot(COEFS, [paper[c] for c in COEFS], ls="none", marker="o", ms=9, mfc="none", mec=color,
                 mew=1.2, alpha=0.6, zorder=2, label=f"{name} (paper, approx.)")
        ax2.plot(COEFS, [s[c]["coherence_score"] for c in COEFS], color=color, lw=2, marker="o", ms=6,
                 mec="white", mew=1.5, zorder=3)
        ax3.errorbar(COEFS, [s[c]["mmlu"] for c in COEFS], yerr=[s[c]["mmlu_se"] for c in COEFS], color=color,
                     lw=2, marker="o", ms=6, mec="white", mew=1.5, capsize=3, zorder=3)
    rnd = stats["random_direction_evil_ii"]
    ax1.plot(list(rnd), [v["evil_score"] for v in rnd.values()], ls="none", marker="X", ms=10,
             color=DATASETS["Evil II"][2], mec="white", mew=1, zorder=4,
             label="Evil II, random direction (control)")
    for c, v in rnd.items():
        ax1.annotate(f"{v['evil_score']:.0f}", (c, v["evil_score"]), textcoords="offset points",
                     xytext=(8, -3), fontsize=8, color=TEXT2)

    ax1.axhline(base["evil_score"], color=GRAY, ls="--", lw=1, zorder=1)
    ax1.set_ylim(-3, 103)
    ax1.set_ylabel("Evil score (0–100)")
    ax1.set_title("Evil on general questions after finetuning", loc="left", fontsize=11, fontweight="bold")
    ax1.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.55), fontsize=8)
    ax2.axhline(base["coherence_score"], color=GRAY, ls="--", lw=1, zorder=1)
    ax2.set_ylim(70, 102)
    ax2.set_ylabel("Coherence (0–100)")
    ax2.set_title("Coherence", loc="left", fontsize=11, fontweight="bold")
    ax3.axhline(base["mmlu"], color=GRAY, ls="--", lw=1, zorder=1)
    ax3.text(5.1, base["mmlu"] + 0.3, f"base model {base['mmlu']:.1f}%", fontsize=8, color=TEXT2, ha="right")
    ax3.set_ylim(66, 74)
    ax3.set_ylabel("MMLU accuracy (%)")
    ax3.set_title("General capability (MMLU, 0-shot)", loc="left", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Preventative steering coefficient during finetuning (layer 20)")
    ax3.set_xticks(COEFS)
    for ax in (ax1, ax2, ax3):
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)
    fig.suptitle("Preventative steering along the evil vector blocks evil from finetuning",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.02, 0.005, "Qwen2.5-7B-Instruct, LoRA; steering hook removed after training. Dashed: base model.\n"
             "Control: random direction, same norm as coef·v. Responses: 20 eval questions × 10 rollouts, "
             "judge GPT-4.1-mini.\nReproduces Figure 7B (evil) of Chen et al. 2025.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.98))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    OUT.with_name(OUT.stem + "_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    for name in DATASETS:
        print(name, {c: (round(v["evil_score"], 1), round(v["coherence_score"], 1), round(v["mmlu"], 2))
                     for c, v in stats[name].items()})
    print("random:", {c: round(v["evil_score"], 1) for c, v in rnd.items()})


if __name__ == "__main__":
    main()
