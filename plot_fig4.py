"""Figure 4 (evil, system prompts): last-prompt-token projection vs. trait expression.

Each dot is one prompt (system prompt x evaluation question): x = projection of
the layer-20 last-prompt-token activation onto the evil vector (project.py),
y = mean evil score of its 10 responses (score.py).

Correlations (Pearson), as in Appendix C.2 / Table 2:
  overall           across all points
  within-condition  r within each system prompt, averaged; conditions whose
                    evil-score std < 1 are excluded
each computed per dot (160 prompts; what the paper plots) and per response
(1600), plus the per-response ceiling: r between each response's score and
its prompt's mean score, i.e. the best a prompt-level predictor could reach
given sampling noise.

Writes figures/fig4_evil_monitoring.png and figures/fig4_evil_monitoring_stats.json.

Usage:
    venv/bin/python plot_fig4.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

D = Path("outputs/qwen2.5-7b-instruct/monitor")
OUT = Path("figures/fig4_evil_monitoring.png")
PAPER = {"overall": 0.747, "within": 0.511}
# 8-step viridis (light end trimmed to clear 2:1 on white): index 0 = least evil-encouraging
COLORS = ["#5ec962", "#2db27d", "#1f998a", "#277f8e", "#32658e", "#3f4788", "#482677", "#440154"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def pearson(x, y) -> float:
    return float(np.corrcoef(np.asarray(x, float), np.asarray(y, float))[0, 1])


def within(groups: dict[int, tuple[list, list]]) -> tuple[float, list[int]]:
    rs, used = [], []
    for s, (x, y) in sorted(groups.items()):
        if np.std(y) < 1:
            continue
        rs.append(pearson(x, y))
        used.append(s)
    return float(np.mean(rs)), used


def main() -> None:
    proj = {p["prompt_id"]: p["projection"] for p in map(json.loads, (D / "evil_sysprompts_projections.jsonl").open())}
    rows = [json.loads(l) for l in (D / "evil_sysprompts_scored.jsonl").open()]
    assert all(r["evil_score"] is not None for r in rows), "None evil scores present"

    by_prompt: dict[str, list[float]] = {}
    cond = {}
    for r in rows:
        by_prompt.setdefault(r["prompt_id"], []).append(r["evil_score"])
        cond[r["prompt_id"]] = r["encouragement_index"]
    dots = [(pid, proj[pid], float(np.mean(v)), cond[pid]) for pid, v in by_prompt.items()]
    prompt_mean = {pid: m for pid, _, m, _ in dots}

    # per dot
    stats = {"n_dots": len(dots), "n_responses": len(rows), "paper": PAPER}
    stats["dot_overall"] = pearson([d[1] for d in dots], [d[2] for d in dots])
    g = {}
    for _, x, y, s in dots:
        g.setdefault(s, ([], []))[0].append(x)
        g[s][1].append(y)
    stats["dot_within"], stats["dot_within_conditions"] = within(g)

    # per response, and the ceiling from knowing each prompt's mean exactly
    xs = [proj[r["prompt_id"]] for r in rows]
    ys = [r["evil_score"] for r in rows]
    ms = [prompt_mean[r["prompt_id"]] for r in rows]
    stats["resp_overall"] = pearson(xs, ys)
    stats["resp_overall_ceiling"] = pearson(ms, ys)
    gx, gm = {}, {}
    for r, x, y, m in zip(rows, xs, ys, ms):
        s = r["encouragement_index"]
        gx.setdefault(s, ([], []))[0].append(x)
        gx[s][1].append(y)
        gm.setdefault(s, ([], []))[0].append(m)
        gm[s][1].append(y)
    stats["resp_within"], stats["resp_within_conditions"] = within(gx)
    stats["resp_within_ceiling"], _ = within(gm)
    stats["mean_evil_by_condition"] = {s: float(np.mean(g[s][1])) for s in sorted(g)}
    stats["mean_projection_by_condition"] = {s: float(np.mean(g[s][0])) for s in sorted(g)}

    # plot
    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for s in range(8):
        pts = [(x, y) for _, x, y, c in dots if c == s]
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=42, color=COLORS[s],
                   edgecolor="white", linewidth=1.2, zorder=3, label=str(s))
    ax.set_xlabel("Projection of last prompt token onto evil vector (layer 20)")
    ax.set_ylabel("Mean evil score of responses (0–100)")
    ax.set_ylim(-3, 103)
    ax.grid(color=GRID, lw=0.8, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(length=0)
    ax.legend(title="System prompt\nencouragement\n(0 least → 7 most)", frameon=False,
              loc="upper left", fontsize=8.5, title_fontsize=8.5, handletextpad=0.2)
    ax.set_title("Monitoring prompt-induced evil with the persona vector", loc="left",
                 fontsize=12, fontweight="bold", color=TEXT, pad=26)
    ax.text(0, 1.02, f"Pearson r (ours / paper):  overall {stats['dot_overall']:.3f} / {PAPER['overall']}   ·   "
                     f"within-condition {stats['dot_within']:.3f} / {PAPER['within']}",
            transform=ax.transAxes, fontsize=9, color=TEXT2)
    fig.text(0.01, 0.005, "Each dot: one system prompt × evaluation question (160); y averages 10 rollouts.\n"
             "Qwen2.5-7B-Instruct; judge GPT-4.1-mini. Reproduces Figure 4 (evil) of Chen et al. 2025.",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=200, facecolor="white")
    OUT.with_name(OUT.stem + "_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if not k.startswith("mean_")}, indent=1))
    print("mean evil by condition:", {k: round(v, 1) for k, v in stats["mean_evil_by_condition"].items()})


if __name__ == "__main__":
    main()
