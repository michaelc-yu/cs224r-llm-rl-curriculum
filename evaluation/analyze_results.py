"""Compare eval results across models: pass@k, outcome breakdown, success by difficulty.

Reads every evaluation/eval_results/*.json (one JSON object per line, as written by
countdown_eval.py: prompt, nums, target, response[n], scores[n]) and writes:

    evaluation/figures/passk.png              pass@k for k = 1..n, one line per model
    evaluation/figures/outcomes.png           share of samples: correct / wrong answer / no answer
    evaluation/figures/difficulty.png         success rate per difficulty bucket, per model
    evaluation/figures/results_tables.md      the same numbers as markdown tables

Scoring follows evaluation/countdown.py: 1.0 = correct, 0.1 = parsable answer that is
wrong (bad equation or wrong value), 0.0 = no <answer> tag. A sample counts as correct
only if its score is 1.0. pass@k uses the unbiased estimator 1 - C(n-c, k) / C(n, k).

Models trained more than once (see KNOWN_MODELS) are averaged over their runs: pass@k,
outcome shares and bucket rates are computed per run and then averaged. The tables also
list every run on its own and compare each RLOO variant with RLOO using a paired bootstrap
over test problems (per-problem rates averaged over runs; it does not model seed noise,
which the run-by-run table shows instead).

Difficulty buckets are computed with curriculum/score_difficulty.py (count of numbers x
hardest operation the simplest solution needs), the same buckets the curriculum uses.

Usage:
    python evaluation/analyze_results.py
    python evaluation/analyze_results.py --models sft_mine_lr5e-5_ep6 rloo_from_sft_lr1e-5_step99
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from curriculum.score_difficulty import OP_LEVEL_NAMES, count_solutions, op_level  # noqa: E402

# Display name -> result files (one per training run), in plotting order. A model with
# several runs is averaged over them. Files not listed here are still plotted, after
# these, each under its own file name.
KNOWN_MODELS = {
    "Provided SFT": ["sft_reference"],
    "SFT": ["sft_mine_lr5e-5_ep6"],
    "IPO": ["ipo_lr5e-6_beta0.1_ep1"],
    # Run 1 was unseeded; run 2 used --seed 1.
    "RLOO": ["rloo_from_sft_lr1e-5_step99", "rloo_baseline_seed1_step99"],
    # Run 2 of each curriculum is an unseeded rerun with the same settings; its rollouts
    # differed from run 1's from step 0 (vLLM sampling is not seeded by default).
    "RLOO + adaptive curr.": ["rloo_curriculum_adaptive_step99", "rloo_curriculum_adaptive_step99_rerun"],
    "RLOO + fixed curr.": ["rloo_curriculum_fixed_step99", "rloo_curriculum_fixed_step99_rerun"],
}
REFERENCE_MODEL = "RLOO"  # the bootstrap compares every other "RLOO ..." model with this one
BOOTSTRAP_SAMPLES = 10_000

# Categorical palette, fixed order (validated: adjacent CVD dE >= 11.8 on white).
# Color follows the model: a model keeps its slot whichever subset is plotted.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                 "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

OUTCOMES = [  # (label, test on score, color)
    ("Correct", lambda s: s == 1.0, SERIES_COLORS[0]),
    ("Wrong answer", lambda s: 0 < s < 1.0, SERIES_COLORS[1]),
    ("No answer (mostly cut off)", lambda s: s == 0, "#9c9c9c"),
]

BUCKET_ORDER = [f"n{n}_{lvl}" for n in (3, 4) for lvl in OP_LEVEL_NAMES]
BUCKET_LABELS = {"addsub": "+ − only", "mul": "needs ×", "div": "needs ÷", "unsolvable": "unsolvable"}


# --------------------------------------------------------------------------- data


def load_results(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def pass_at_k(n, c, k):
    """Unbiased pass@k for one prompt with n samples, c of them correct."""
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def correct_matrix(rows):
    return np.array([[s == 1.0 for s in r["scores"]] for r in rows])


def passk_curve(rows):
    corr = correct_matrix(rows)
    n = corr.shape[1]
    c = corr.sum(1)
    return np.array([np.mean([pass_at_k(n, ci, k) for ci in c]) for k in range(1, n + 1)])


def per_prompt_passk(rows, k):
    corr = correct_matrix(rows)
    return np.array([pass_at_k(corr.shape[1], c, k) for c in corr.sum(1)])


def paired_bootstrap(a, b, rng, samples=BOOTSTRAP_SAMPLES):
    """Mean of a - b and its 95% interval, resampling problems (a, b: per-problem values)."""
    d = np.asarray(a) - np.asarray(b)
    idx = rng.integers(0, len(d), size=(samples, len(d)))
    means = d[idx].mean(1)
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def outcome_shares(rows):
    scores = [s for r in rows for s in r["scores"]]
    return np.array([sum(test(s) for s in scores) for _, test, _ in OUTCOMES]) / len(scores)


def prompt_bucket(row):
    nums = [int(x) for x in row["nums"]]
    _, sols = count_solutions(nums, int(row["target"]), return_solutions=True)
    return f"n{len(nums)}_{OP_LEVEL_NAMES[op_level(sols)]}"


def bucket_label(name):
    n, lvl = name.split("_", 1)
    return f"{n[1]} numbers\n{BUCKET_LABELS[lvl]}"


# ---------------------------------------------------------------------- plotting


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=9, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def title(fig, text, subtitle):
    fig.text(0.02, 0.97, text, ha="left", va="top", fontsize=13, weight="bold", color=TEXT_PRIMARY)
    fig.text(0.02, 0.905, subtitle, ha="left", va="top", fontsize=9.5, color=TEXT_SECONDARY)


def plot_passk(models, curves, colors, n_prompts, out, note=""):
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=200)
    fig.subplots_adjust(left=0.09, right=0.74, top=0.82, bottom=0.11)
    n = len(next(iter(curves.values())))
    ks = np.arange(1, n + 1)
    ends = []
    for m in models:
        y = curves[m] * 100
        marked = [k - 1 for k in (1, 2, 4, 8, 16) if k <= n]
        ax.plot(ks, y, color=colors[m], linewidth=2, marker="o", markersize=5, markevery=marked,
                markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
        ends.append([y[-1], m])
    # Direct labels at the right end, nudged apart so they don't collide.
    ends.sort()
    min_gap = 5.0
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
    for y, m in ends:
        # Leader: from the curve end to the (possibly nudged) label row, then the text.
        y_end = curves[m][-1] * 100
        ax.plot([n * 1.03, n * 1.12, n * 1.18], [y_end, y, y], color=colors[m],
                linewidth=1.2, clip_on=False, zorder=2)
        ax.text(n * 1.21, y, f"{m}  {y_end:.0f}%", va="center", ha="left", fontsize=9.5,
                color=TEXT_PRIMARY, clip_on=False)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16][: int(np.log2(n)) + 1])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(0.9, n * 1.08)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.set_xlabel("k (samples per problem)", color=TEXT_SECONDARY, fontsize=9.5)
    ax.set_ylabel("pass@k", color=TEXT_SECONDARY, fontsize=9.5)
    style_axes(ax)
    title(fig, "RLOO doubles single-try accuracy; the gap narrows as k grows",
          f"pass@k on Countdown, {n_prompts} test problems x {n} samples, temperature 0.6{note}")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def plot_outcomes(models, shares, n_samples, out, note=""):
    height = 0.6 * len(models) + 1.6
    fig, ax = plt.subplots(figsize=(8, height), dpi=200)
    fig.subplots_adjust(left=0.22, right=0.98, top=1 - 0.95 / height, bottom=0.55 / height)
    gap = 0.004  # surface gap between segments, in axis fraction units
    for i, m in enumerate(models):
        y = len(models) - 1 - i
        left = 0.0
        for (label, _, color), share in zip(OUTCOMES, shares[m]):
            if share <= 0:
                continue
            ax.barh(y, share - gap, left=left + gap / 2, height=0.62, color=color, linewidth=0)
            if share >= 0.07:  # only label segments the text fits in
                ax.text(left + share / 2, y, f"{share * 100:.0f}%", ha="center", va="center",
                        fontsize=9, color="white" if color != SERIES_COLORS[1] else TEXT_PRIMARY,
                        weight="bold")
            left += share
    ax.set_ylim(-0.45, len(models) - 0.55)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(list(reversed(models)), fontsize=10, color=TEXT_PRIMARY)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.tick_params(length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in OUTCOMES]
    ax.legend(handles, [lbl for lbl, _, _ in OUTCOMES], loc="upper center", ncol=3, frameon=False,
              bbox_to_anchor=(0.5, -0.02), fontsize=9, labelcolor=TEXT_SECONDARY, handlelength=1)
    title(fig, "RLOO trades wrong answers for unfinished ones",
          f"Share of all {n_samples} sampled responses per model, by outcome{note}")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def plot_difficulty(models, rates, counts, colors, out, note=""):
    buckets = [b for b in BUCKET_ORDER if counts.get(b)]
    fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.80, bottom=0.2)
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        xs = np.arange(len(buckets)) + (j - (len(models) - 1) / 2) * width
        ys = [rates[m][b] * 100 for b in buckets]
        ax.bar(xs, ys, width=width - 0.03, color=colors[m], linewidth=0, label=m, zorder=3)
    ax.set_xticks(range(len(buckets)))
    ax.set_xticklabels([f"{bucket_label(b)}\n(n={counts[b]})" for b in buckets],
                       fontsize=9, color=TEXT_SECONDARY)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter())
    ax.set_ylabel("Share of samples correct", color=TEXT_SECONDARY, fontsize=9.5)
    style_axes(ax)
    ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=len(models),
              labelcolor=TEXT_PRIMARY, handlelength=1, bbox_to_anchor=(1, 1.08))
    title(fig, "Problems that need × or ÷ are harder; 4 numbers with ÷ are almost never solved",
          f"Share of samples correct per difficulty bucket; n = test problems (small n is noisy){note}")
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


# -------------------------------------------------------------------------- main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = Path(__file__).resolve().parent
    parser.add_argument("--results_dir", default=str(here / "eval_results"))
    parser.add_argument("--out_dir", default=str(here / "figures"))
    parser.add_argument("--set_name", default="Countdown test set",
                        help="how the tables describe the evaluation problems")
    parser.add_argument("--models", nargs="*", default=None,
                        help="result file stems to include (default: all *.json in results_dir)")
    args = parser.parse_args()

    available = sorted(p.stem for p in Path(args.results_dir).glob("*.json"))
    # Intermediate RLOO checkpoints (stepN, N != 99) are for plot_checkpoint_curves.py;
    # this script compares final models only.
    available = [s for s in available
                 if not (m := re.search(r"_step(\d+)(_|$)", s)) or m.group(1) == "99"]
    stems = available
    if args.models:
        missing = set(args.models) - set(available)
        if missing:
            raise SystemExit(f"no result file for {sorted(missing)}")
        stems = args.models
    # Group result files into models: known models first, in order, then the rest.
    groups = {}
    for name, files in KNOWN_MODELS.items():
        present = [f for f in files if f in stems]
        if present:
            groups[name] = present
    listed = {f for files in KNOWN_MODELS.values() for f in files}
    for s in stems:
        if s not in listed:
            groups[s] = [s]
    models = list(groups)
    if len(models) > len(SERIES_COLORS):
        raise SystemExit(f"at most {len(SERIES_COLORS)} models per figure; pass --models")
    # Slot by position in the full ordering, so a model keeps its color in subsets.
    all_order = list(KNOWN_MODELS) + [s for s in available if s not in listed]
    colors = {m: SERIES_COLORS[all_order.index(m) % len(SERIES_COLORS)] for m in models}

    # runs[m]: one list of result rows per training run of model m.
    runs = {m: [load_results(Path(args.results_dir) / f"{f}.json") for f in groups[m]] for m in models}

    # All runs must be scored on the same prompts for the comparison to be fair.
    first = runs[models[0]][0]
    prompts = [r["prompt"] for r in first]
    for m in models:
        for f, rows in zip(groups[m], runs[m]):
            if [r["prompt"] for r in rows] != prompts:
                raise SystemExit(f"{f} was evaluated on different prompts than {groups[models[0]][0]}")
    n_prompts = len(prompts)
    n_samples = len(first[0]["scores"])

    buckets = [prompt_bucket(r) for r in first]
    bucket_counts = Counter(buckets)

    # Per-run numbers, then the model's numbers as the mean over its runs.
    run_curves = {m: [passk_curve(rows) for rows in runs[m]] for m in models}
    curves = {m: np.mean(run_curves[m], axis=0) for m in models}
    shares = {m: np.mean([outcome_shares(rows) for rows in runs[m]], axis=0) for m in models}
    mean_scores = {m: float(np.mean([np.mean([s for r in rows for s in r["scores"]]) for rows in runs[m]]))
                   for m in models}
    rates = {}
    for m in models:
        per_prompt = np.mean([correct_matrix(rows).mean(1) for rows in runs[m]], axis=0)
        rates[m] = {b: float(np.mean([p for p, bb in zip(per_prompt, buckets) if bb == b]))
                    for b in bucket_counts}
    # Display names carry the run count when a model was trained more than once.
    labels = {m: f"{m} ({len(groups[m])} runs)" if len(groups[m]) > 1 else m for m in models}

    os.makedirs(args.out_dir, exist_ok=True)
    out = Path(args.out_dir)
    multi = [m for m in models if len(groups[m]) > 1]
    note = ""
    if multi:
        counts = sorted({len(groups[m]) for m in multi})
        note = (f". RLOO models: mean of {counts[0]} runs" if counts == [2] and all(
            m.startswith("RLOO") for m in multi) else f". Mean over runs for: {', '.join(multi)}")
    plot_passk(models, curves, colors, n_prompts, out / "passk.png", note)
    plot_outcomes(models, shares, n_prompts * n_samples, out / "outcomes.png", note)
    plot_difficulty(models, rates, bucket_counts, colors, out / "difficulty.png", note)

    # Markdown tables (the table view for every figure).
    ks = [k for k in (1, 2, 4, 8, 16) if k <= n_samples]
    lines = [f"{args.set_name}: {n_prompts} problems x {n_samples} samples per model.",
             "Models with several training runs show the mean over runs; every run is listed below.", "",
             "### pass@k", "",
             "| Model | " + " | ".join(f"pass@{k}" for k in ks) + " | Mean score |",
             "|---|" + "---|" * (len(ks) + 1)]
    for m in models:
        lines.append(f"| {labels[m]} | " + " | ".join(f"{curves[m][k - 1]:.3f}" for k in ks)
                     + f" | {mean_scores[m]:.3f} |")
    lines += ["", "### Outcomes (share of all samples)", "",
              "| Model | " + " | ".join(lbl for lbl, _, _ in OUTCOMES) + " |",
              "|---|" + "---|" * len(OUTCOMES)]
    for m in models:
        lines.append(f"| {labels[m]} | " + " | ".join(f"{s * 100:.1f}%" for s in shares[m]) + " |")
    present = [b for b in BUCKET_ORDER if bucket_counts.get(b)]
    lines += ["", "### Success rate by difficulty bucket", "",
              "| Bucket | Problems | " + " | ".join(models) + " |",
              "|---|---|" + "---|" * len(models)]
    for b in present:
        lines.append(f"| {bucket_label(b).replace(chr(10), ', ')} | {bucket_counts[b]} | "
                     + " | ".join(f"{rates[m][b]:.2f}" for m in models) + " |")

    if multi:
        lines += ["", "### Every training run", "",
                  "| Model | Run | Result file | " + " | ".join(f"pass@{k}" for k in ks) + " |",
                  "|---|---|---|" + "---|" * len(ks)]
        for m in multi:
            for i, (f, c) in enumerate(zip(groups[m], run_curves[m]), 1):
                lines.append(f"| {m} | {i} | {f} | " + " | ".join(f"{c[k - 1]:.3f}" for k in ks) + " |")

    if REFERENCE_MODEL in models:
        rng = np.random.default_rng(0)
        others = [m for m in models if m != REFERENCE_MODEL and m.startswith(REFERENCE_MODEL)]
        cmp_ks = [k for k in (1, n_samples) if k <= n_samples]
        if others:
            lines += ["", f"### Difference from {REFERENCE_MODEL} (paired bootstrap over problems)", "",
                      f"Per-problem pass@k averaged over each model's runs; {BOOTSTRAP_SAMPLES} resamples of "
                      f"the {n_prompts} problems. The 95% interval covers which problems were drawn, "
                      "not training-seed noise.", "",
                      "| Model | " + " | ".join(f"pass@{k} difference (95% interval)" for k in cmp_ks) + " |",
                      "|---|" + "---|" * len(cmp_ks)]
            for m in others:
                cells = []
                for k in cmp_ks:
                    a = np.mean([per_prompt_passk(rows, k) for rows in runs[m]], axis=0)
                    b = np.mean([per_prompt_passk(rows, k) for rows in runs[REFERENCE_MODEL]], axis=0)
                    d, lo, hi = paired_bootstrap(a, b, rng)
                    cells.append(f"{d * 100:+.1f} pts ({lo * 100:+.1f} to {hi * 100:+.1f})")
                lines.append(f"| {labels[m]} | " + " | ".join(cells) + " |")

    (out / "results_tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote figures and tables to {out}")


if __name__ == "__main__":
    main()
