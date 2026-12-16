"""Make the figures for report/report.tex (vector PDFs, no in-figure titles).

Reuses the data helpers and the validated palette from evaluation/analyze_results.py,
so every model keeps the same color as in the README figures.

    python report/make_figures.py          # writes report/figures/*.pdf and *.png

Figures
-------
fig_passk.pdf     pass@k vs k for every model (RLOO models: mean over 2 runs)
fig_buckets.pdf   share of samples correct per difficulty bucket (500-problem held-out set)
fig_training.pdf  per-step zero-signal group fraction and mean response length,
                  parsed from the Modal training logs in logs/
fig_checkpoints.pdf  pass@1 and pass@16 vs. RLOO updates on the held-out set
                  (evaluation/plot_checkpoint_curves.py has the matching tables)
"""

import re
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
import analyze_results as ar  # noqa: E402
import plot_checkpoint_curves as pc  # noqa: E402

RESULTS = ROOT / "evaluation" / "eval_results"
HELDOUT = ROOT / "evaluation" / "eval_results_heldout500"
LOGS = ROOT / "logs"
OUT = Path(__file__).resolve().parent / "figures"

COLORS = {m: ar.SERIES_COLORS[i] for i, m in enumerate(ar.KNOWN_MODELS)}

# Training logs per RLOO model. Baseline run 1 predates the logs/ folder, so only its
# second run has a log.
TRAIN_LOGS = {
    "RLOO": ["rloo_baseline_lr1e-5_bs128_gs8_kl0.001_ent0.001_steps100_seed1"],
    "RLOO + adaptive curr.": ["rloo_curriculum_adaptive_lr1e-5_bs128_gs8_kl0.001_ent0.001_steps100",
                              "rloo_curriculum_adaptive_lr1e-5_bs128_gs8_kl0.001_ent0.001_steps100_rerun"],
    "RLOO + fixed curr.": ["rloo_curriculum_fixed_lr1e-5_bs128_gs8_kl0.001_ent0.001_steps100",
                           "rloo_curriculum_fixed_lr1e-5_bs128_gs8_kl0.001_ent0.001_steps100_rerun"],
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "pdf.fonttype": 42,
})


def save(fig, name):
    """Vector PDF for the paper, PNG for the README."""
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=250, facecolor="white")


def style(ax):
    ar.style_axes(ax)
    ax.tick_params(labelsize=8)


def load_runs(results_dir=RESULTS):
    """model -> one list of result rows per training run present in results_dir."""
    runs = {}
    for m, files in ar.KNOWN_MODELS.items():
        present = [results_dir / f"{f}.json" for f in files if (results_dir / f"{f}.json").exists()]
        if present:
            runs[m] = [ar.load_results(p) for p in present]
    return runs


def fig_passk(runs):
    curves = {m: np.mean([ar.passk_curve(r) for r in rs], axis=0) for m, rs in runs.items()}
    n = len(next(iter(curves.values())))
    ks = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(2.75, 2.3))
    fig.subplots_adjust(left=0.17, right=0.63, top=0.97, bottom=0.17)
    ends = []
    for m, c in curves.items():
        y = c * 100
        ax.plot(ks, y, color=COLORS[m], linewidth=1.5, marker="o", markersize=3.5,
                markevery=[0, 1, 3, 7, 15], markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ends.append([y[-1], m])
    ends.sort()
    orig_mean = np.mean([e[0] for e in ends])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 5)
    # Re-center the label stack on the curve ends so it does not run off the top.
    shift = orig_mean - np.mean([e[0] for e in ends])
    for e in ends:
        e[0] += shift
    for y, m in ends:
        y_end = curves[m][-1] * 100
        ax.plot([n * 1.04, n * 1.15, n * 1.25], [y_end, y, y], color=COLORS[m], linewidth=0.9,
                clip_on=False)
        ax.text(n * 1.3, y, f"{m.replace(' curr.', '')}", va="center", fontsize=7,
                color=ar.TEXT_PRIMARY, clip_on=False)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8, 16])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlim(0.9, n * 1.08)
    ax.set_ylim(20, 95)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.set_xlabel("$k$ (samples per problem)")
    ax.set_ylabel("pass@$k$")
    style(ax)
    save(fig, "fig_passk")
    plt.close(fig)


def fig_buckets(runs):
    models = ["SFT", "RLOO", "RLOO + adaptive curr.", "RLOO + fixed curr."]
    first = runs["SFT"][0]
    buckets = [ar.prompt_bucket(r) for r in first]
    counts = Counter(buckets)
    order = [b for b in ar.BUCKET_ORDER if counts.get(b)]
    fig, ax = plt.subplots(figsize=(5.5, 2.3))
    fig.subplots_adjust(left=0.1, right=0.99, top=0.88, bottom=0.3)
    width = 0.8 / len(models)
    for j, m in enumerate(models):
        per_prompt = np.mean([ar.correct_matrix(r).mean(1) for r in runs[m]], axis=0)
        ys = [100 * np.mean([p for p, b in zip(per_prompt, buckets) if b == bk]) for bk in order]
        xs = np.arange(len(order)) + (j - (len(models) - 1) / 2) * width
        ax.bar(xs, ys, width=width - 0.03, color=COLORS[m], linewidth=0, label=m, zorder=3)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{ar.bucket_label(b)}\n($n$={counts[b]})" for b in order],
                       fontsize=7)
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.set_ylabel("Samples correct")
    style(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 0.98), ncol=4, frameon=False, fontsize=7.5,
              handlelength=1, columnspacing=1.5)
    save(fig, "fig_buckets")
    plt.close(fig)


METRIC_RE = re.compile(r"^(zero_signal_group_frac|response_len_mean|reward_mean): ([-0-9.eE+]+)\s*$")


def parse_log(path):
    """Per-step training metrics, in step order, from a Modal training log."""
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        m = METRIC_RE.match(line)
        if m:
            out.setdefault(m.group(1), []).append(float(m.group(2)))
    return {k: np.array(v) for k, v in out.items()}


def smooth(y, w=9):
    """Centered moving average; shrinks the window at the ends."""
    h = w // 2
    return np.array([y[max(0, i - h):i + h + 1].mean() for i in range(len(y))])


def fig_training():
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.18, wspace=0.32)
    panels = [("zero_signal_group_frac", "Groups with no signal", 100, True),
              ("response_len_mean", "Mean response length (tokens)", 1, False)]
    summary = {}
    for ax, (key, ylabel, scale, pct) in zip(axes, panels):
        for m, files in TRAIN_LOGS.items():
            for i, f in enumerate(files):
                y = parse_log(LOGS / f"{f}.modal.log")[key] * scale
                summary.setdefault((m, key), []).append(y[-10:].mean())
                ax.plot(np.arange(len(y)), smooth(y), color=COLORS[m], linewidth=1.3,
                        linestyle="-" if i == 0 else (0, (3, 1.5)),
                        label=m.replace(" curr.", "") if i == 0 else None)
        ax.set_xlabel("Training step")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 99)
        if pct:
            ax.set_ylim(0, 60)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=2)
    save(fig, "fig_training")
    plt.close(fig)
    for (m, key), vals in summary.items():
        print(f"{m:24s} {key:24s} last-10 mean per run: " + ", ".join(f"{v:.3f}" for v in vals))


def fig_checkpoints():
    runs = pc.collect(HELDOUT)
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.4))
    fig.subplots_adjust(left=0.09, right=0.99, top=0.86, bottom=0.18, wspace=0.3)
    for ax, k in zip(axes, (1, 16)):
        drawn = set()
        for label, points in runs.items():
            model = pc.RUNS[label][0]
            xs = np.array([u for u, _ in points])
            ys = np.array([ar.per_prompt_passk(rows, k).mean() for _, rows in points]) * 100
            ax.plot(xs, ys, color=COLORS[model], linewidth=1.3, marker="o", markersize=2.8,
                    markeredgecolor="white", markeredgewidth=0.6,
                    linestyle="-" if model not in drawn else (0, (3, 1.5)),
                    label=model.replace(" curr.", "") if model not in drawn else None)
            drawn.add(model)
        ax.set_xlabel("RLOO updates")
        ax.set_ylabel(f"pass@{k}")
        ax.set_xlim(-3, 103)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
        style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 1.0),
               ncol=3, frameon=False, fontsize=7.5, handlelength=1.8, columnspacing=2)
    save(fig, "fig_checkpoints")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_passk(load_runs(RESULTS))
    fig_buckets(load_runs(HELDOUT))
    fig_training()
    fig_checkpoints()
    print(f"wrote figures to {OUT}")


if __name__ == "__main__":
    main()
