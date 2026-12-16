# RL Post-Training on Countdown: SFT → IPO → RLOO, plus an Adaptive Curriculum

I post-train **Qwen2.5-0.5B** on Countdown, an arithmetic task with a rule-based verifier,
using three stages: SFT, IPO, and RLOO. On top of RLOO, I add an **adaptive difficulty
curriculum** that steers training toward problem types the model currently solves about
half the time.

📄 **Report:** [`report/report.pdf`](report/report.pdf) (methods, full results, limitations)

## Results

| Model | pass@1 | pass@4 | pass@16 |
|---|---|---|---|
| SFT | 0.297 | 0.605 | 0.760 |
| IPO | 0.364 | 0.652 | 0.740 |
| RLOO | 0.626 | 0.767 | 0.800 |
| RLOO + adaptive curriculum | 0.631 | 0.778 | 0.840 |
| RLOO + fixed easy→hard curriculum | 0.584 | 0.760 | 0.820 |

<sub>50 test problems × 16 samples. RLOO rows average two training runs. On this small test
set, the differences between the three RLOO variants are within the confidence intervals;
see the report for the larger 500-problem held-out comparison.</sub>

- **RLOO roughly doubles pass@1 over SFT** (0.30 → 0.63).
- **IPO improves pass@1 but not pass@16.**
- **The adaptive curriculum reduces wasted rollouts.** A group of 8 samples gives no
  gradient when all 8 get the same reward. By the end of training, about 25% of groups were
  wasted with the curriculum vs. 43% for the baseline.
- **It learns faster, but final pass@1 is a tie.** On a 500-problem held-out set it reaches
  95% of the baseline's final pass@1 after 41 updates instead of 71. By 100 updates the
  baseline catches up at pass@1, while the curriculum ends higher at pass@16 (0.81 vs. 0.77).
- **A fixed easy→hard schedule did worse than the baseline**, which suggests that adapting
  to the model matters more than ordering by difficulty.

![accuracy over training](report/figures/fig_checkpoints.png)

## Limitations

- The curriculum results on the held-out set come from **one run per curriculum method**,
  so they are evidence, not proof. The two baseline runs agree within 2 points of pass@1.
- The held-out set is drawn from the training split; about 2.6% of it was seen in training.
- Training was short (100 RLOO steps), and IPO was not fully tuned.

## What I implemented

The repo builds on the Stanford CS224R default-project starter, which provided the data
loaders, vLLM/Ray sampling, the Countdown verifier, and the evaluation script.

- **Training updates:** SFT ([`sft.py`](sft_trainer/sft.py)), IPO
  ([`ipo.py`](ipo_trainer/ipo.py)), and RLOO
  ([`rloo_update_worker.py`](rloo_trainer/rloo_update_worker.py)).
- **Curriculum:** an exact solver that sorts the training problems into 6 difficulty buckets
  ([`score_difficulty.py`](curriculum/score_difficulty.py)), and a sampler that weights
  buckets by `p(1−p)` ([`curriculum_sampler.py`](curriculum/curriculum_sampler.py)).
- **Analysis:** pass@k with bootstrap confidence intervals
  ([`analyze_results.py`](evaluation/analyze_results.py)), and accuracy-over-training curves
  ([`plot_checkpoint_curves.py`](evaluation/plot_checkpoint_curves.py)).

## Reproducing

```bash
pip install -e ".[all]"   # training and evaluation need a CUDA GPU; runs used Modal H100s
bash sft_trainer/train_sft_modal.sh
bash ipo_trainer/train_ipo_modal.sh
python curriculum/score_difficulty.py
CURRICULUM_MODES="none adaptive fixed" bash curriculum/train_curriculum_modal.sh
EVAL_MODES="none adaptive fixed" bash curriculum/eval_curriculum_modal.sh
python evaluation/analyze_results.py
```

Hyperparameters are in the appendix of the [report](report/report.pdf).
