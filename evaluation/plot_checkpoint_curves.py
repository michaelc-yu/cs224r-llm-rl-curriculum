"""Accuracy over training for each RLOO run, from evaluations of its saved checkpoints.

Reads the results written by evaluation/eval_heldout_modal.sh (500 held-out problems x 16
samples per checkpoint) and writes, to --out_dir:
    checkpoint_curves.png / .pdf   pass@1 and pass@16 vs. number of RLOO updates
    checkpoint_curves.md           the same numbers as tables, plus the comparison below

Checkpoint epoch_0_step_N is saved after update N, so it has had N+1 updates; the final
checkpoint (step99) has had 100. Every run starts from my SFT model (0 updates).

Comparison: for each method vs. the baseline, the mean pass@1 over all checkpoints
(the area under the curve divided by its width: higher means better accuracy over the
course of training, not only at the end), and the first checkpoint reaching a fixed
pass@1 level. Intervals are paired bootstraps over problems: they cover which problems
were drawn, not training-seed noise (there is one run per curriculum method).

    python evaluation/plot_checkpoint_curves.py
"""

import argparse
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_results as ar  # noqa: E402

# Run label -> (model, result-name pattern with {step}). Model picks the color.
RUNS = {
    "RLOO run 1": ("RLOO", "rloo_from_sft_lr1e-5_step{step}"),
    "RLOO run 2": ("RLOO", "rloo_baseline_seed1_step{step}"),
    "RLOO + adaptive curr.": ("RLOO + adaptive curr.", "rloo_curriculum_adaptive_step{step}_rerun"),
    "RLOO + fixed curr.": ("RLOO + fixed curr.", "rloo_curriculum_fixed_step{step}_rerun"),
}
START = "sft_mine_lr5e-5_ep6"   # 0 updates: every RLOO run starts here
BASELINE_MODEL = "RLOO"
COLORS = {m: ar.SERIES_COLORS[i] for i, m in enumerate(ar.KNOWN_MODELS)}


def updates_for(step):
    return 100 if step == 99 else step + 1


def collect(results_dir):
    """run label -> sorted list of (updates, rows)."""
    results_dir = Path(results_dir)
    start = results_dir / f"{START}.json"
    start_rows = ar.load_results(start) if start.exists() else None
    runs = {}
    for label, (_, pattern) in RUNS.items():
        regex = re.compile("^" + re.escape(pattern).replace(r"\{step\}", r"(\d+)") + "$")
        points = []
        for p in results_dir.glob("*.json"):
            m = regex.match(p.stem)
            if m:
                points.append((updates_for(int(m.group(1))), ar.load_results(p)))
        if not points:
            continue
        if start_rows is not None:
            points.append((0, start_rows))
        runs[label] = sorted(points, key=lambda x: x[0])
    return runs


def per_problem(rows, k):
    return ar.per_prompt_passk(rows, k)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results_dir", default=str(here / "eval_results_heldout500"))
    parser.add_argument("--out_dir", default=str(here / "figures_heldout500"))
    parser.add_argument("--level", type=float, default=None,
                        help="pass@1 level for 'updates to reach' (default: 95%% of the "
                             "baselines' mean final pass@1)")
    args = parser.parse_args()

    runs = collect(args.results_dir)
    if not runs:
        raise SystemExit(f"no checkpoint results in {args.results_dir}")
    prompts = None
    for label, points in runs.items():
        for _, rows in points:
            p = [r["prompt"] for r in rows]
            if prompts is None:
                prompts = p
            elif p != prompts:
                raise SystemExit(f"{label}: evaluated on different problems")
    n_problems = len(prompts)

    # curves[label][k] = (updates array, pass@k array); pp[label][k] = per-problem matrix
    curves, pp = {}, {}
    for label, points in runs.items():
        xs = np.array([u for u, _ in points])
        curves[label], pp[label] = {}, {}
        for k in (1, 16):
            mat = np.array([per_problem(rows, k) for _, rows in points])  # [checkpoints, problems]
            pp[label][k] = (xs, mat)
            curves[label][k] = (xs, mat.mean(1))

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- figure
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.99, top=0.84, bottom=0.15, wspace=0.25)
    seen = {}
    for ax, k in zip(axes, (1, 16)):
        for label in runs:
            model = RUNS[label][0]
            xs, ys = curves[label][k]
            first = model not in seen
            seen.setdefault(model, label)
            ax.plot(xs, ys * 100, color=COLORS[model], linewidth=1.8, marker="o", markersize=3.5,
                    markeredgecolor="white", markeredgewidth=0.8,
                    linestyle="-" if first or seen[model] == label else (0, (3, 1.5)),
                    label=model if first else None)
        ax.set_xlabel("RLOO updates", color=ar.TEXT_SECONDARY, fontsize=9.5)
        ax.set_ylabel(f"pass@{k}", color=ar.TEXT_SECONDARY, fontsize=9.5)
        ax.set_xlim(-2, 102)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        ar.style_axes(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(out / "checkpoint_curves.png", facecolor="white")
    fig.savefig(out / "checkpoint_curves.pdf")
    plt.close(fig)

    # ---------------------------------------------------------------- tables
    rng = np.random.default_rng(0)
    lines = [f"Accuracy over training: {n_problems} held-out problems x 16 samples per checkpoint.",
             "Updates = number of RLOO gradient updates (0 = the SFT starting model).", ""]
    for k in (1, 16):
        all_x = sorted({int(x) for label in runs for x in curves[label][k][0]})
        lines += [f"### pass@{k}", "", "| Run | " + " | ".join(str(x) for x in all_x) + " |",
                  "|---|" + "---|" * len(all_x)]
        for label in runs:
            xs, ys = curves[label][k]
            vals = dict(zip(xs.astype(int), ys))
            lines.append(f"| {label} | " + " | ".join(f"{vals[x]:.3f}" if x in vals else "-" for x in all_x) + " |")
        lines.append("")

    # Mean pass@1 over checkpoints, on the checkpoints every run has, paired by problem.
    base_labels = [lb for lb in runs if RUNS[lb][0] == BASELINE_MODEL]
    # The SFT start (0 updates) is the same model for every run, so it is left out.
    common = set.intersection(*[set(int(x) for x in pp[lb][1][0]) for lb in runs])
    common = sorted(x for x in common if x > 0)
    def mean_over_ckpts(label, k=1):  # noqa: E301
        xs, mat = pp[label][k]
        idx = [[int(v) for v in xs].index(x) for x in common]
        return mat[idx].mean(0)  # per-problem mean over the common checkpoints
    if base_labels and len(common) > 1:
        base = np.mean([mean_over_ckpts(lb) for lb in base_labels], axis=0)
        lines += ["### Mean pass@1 over training",
                  "",
                  f"Mean over the checkpoints at updates {common} (per problem, then averaged). "
                  f"Baseline = mean of {', '.join(base_labels)}. 95% paired bootstrap over problems.",
                  "",
                  "| Run | Mean pass@1 over training | Difference vs. baseline (95% interval) |",
                  "|---|---|---|"]
        lines.append(f"| Baseline ({len(base_labels)} runs) | {base.mean():.3f} | - |")
        for label in runs:
            if label in base_labels:
                continue
            v = mean_over_ckpts(label)
            d, lo, hi = ar.paired_bootstrap(v, base, rng)
            lines.append(f"| {label} | {v.mean():.3f} | {d * 100:+.1f} pts ({lo * 100:+.1f} to {hi * 100:+.1f}) |")
        lines.append("")

    # Updates to reach a pass@1 level.
    finals = [curves[lb][1][1][-1] for lb in base_labels if curves[lb][1][0][-1] == 100]
    level = args.level if args.level is not None else (0.95 * np.mean(finals) if finals else None)
    if level is not None:
        lines += [f"### Updates to reach pass@1 >= {level:.3f}", "",
                  "First evaluated checkpoint at or above the level (checkpoints are 10 updates apart).", "",
                  "| Run | Updates |", "|---|---|"]
        for label in runs:
            xs, ys = curves[label][1]
            hit = [int(x) for x, y in zip(xs, ys) if y >= level]
            lines.append(f"| {label} | {hit[0] if hit else 'not reached'} |")
        lines.append("")

    (out / "checkpoint_curves.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"wrote {out}/checkpoint_curves.png, .pdf and .md")


if __name__ == "__main__":
    main()
