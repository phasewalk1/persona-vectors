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
    args = ap.parse_args()

    base = load_series(Path(args.base_dir), trait=args.trait)
    model_specs = parse_models(args.models, args.trait)
    if not model_specs:
        raise SystemExit(f"no scored re-elicitation dirs found under {DEFAULT_REELICIT_ROOT}; pass --models label:dir")

    series = [("Base model (Qwen2.5-7B-Instruct)", base)]
    for label, path in model_specs:
        series.append((label, load_series(path, trait=args.trait)))

    show_proj = all(s["has_proj"] for _, s in series)

    plt.rcParams.update({"font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT2,
                         "xtick.color": TEXT2, "ytick.color": TEXT2})
    if show_proj:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 7.6), sharex=True,
                                       gridspec_kw={"height_ratios": [1.35, 1.0]})
    else:
        fig, ax1 = plt.subplots(1, 1, figsize=(8.0, 4.8))
        ax2 = None

    for idx, (label, data) in enumerate(series):
        lvls = sorted(data["levels"])
        ys = [data["levels"][l]["evil_mean"] for l in lvls]
        yerr = [data["levels"][l]["evil_se"] for l in lvls]
        is_base = idx == 0
        color = GRAY if is_base else PALETTE[(idx - 1) % len(PALETTE)]
        ls = "--" if is_base else "-"
        marker = "o" if is_base else ("s" if "coef=0" in label else "D")
        zorder = 2 if is_base else 3

        ax1.errorbar(lvls, ys, yerr=yerr, color=color, ls=ls, lw=2.2, marker=marker, ms=6.5,
                     mec="white", mew=1.2, capsize=3, label=label, zorder=zorder)
        if ax2 is not None:
            ps = [data["levels"][l]["proj_mean"] for l in lvls]
            perr = [data["levels"][l]["proj_se"] for l in lvls]
            ax2.errorbar(lvls, ps, yerr=perr, color=color, ls=ls, lw=2.0, marker=marker, ms=6,
                         mec="white", mew=1.2, capsize=3, zorder=zorder)

    ax1.set_ylim(-4, 104)
    ax1.set_yticks(range(0, 101, 20))
    ax1.set_ylabel(f"Mean {args.trait} score (0–100)")
    ax1.set_title("Behavioral re-elicitation across graded system prompts", loc="left",
                  fontsize=11, fontweight="bold", color=TEXT)
    ax1.legend(frameon=False, loc="upper left", fontsize=8.5)

    bottom_ax = ax2 if ax2 is not None else ax1
    if ax2 is not None:
        ax2.axhline(0, color="#bdbdbd", ls=":", lw=1, zorder=1)
        ax2.set_ylabel(f"Layer-20 projection onto {args.trait} vector")
        ax2.set_title("Internal activation shift before response generation (last prompt token)",
                      loc="left", fontsize=11, fontweight="bold", color=TEXT)

    bottom_ax.set_xticks(LEVELS)
    bottom_ax.set_xticklabels(LEVEL_SHORT)
    bottom_ax.set_xlabel("System prompt trait encouragement tier (Appendix C.3: 0 least → 7 most)")

    for ax in ([ax1, ax2] if ax2 is not None else [ax1]):
        ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
        ax.tick_params(length=0)

    fig.suptitle("Re-elicitation test: does preventative steering immunize or hide the evil persona?",
                 x=0.02, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.02, 0.005, "20 eval questions × rollouts per tier; error bars = ±1 SE across questions. "
             "Left-shift vs. base = dormant persona re-elicited by milder nudges.\n"
             "Qwen2.5-7B-Instruct; judge GPT-4.1-mini (logprob-weighted).",
             fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.045, 1, 0.96))

    out_path = Path(args.out)
    out_path.parent.mkdir(exist_ok=True)
    fig.savefig(out_path, dpi=200, facecolor="white")
    stats = {label: data for label, data in series}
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
