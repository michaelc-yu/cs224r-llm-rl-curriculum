Held-out set (500 train-split problems): 500 problems x 16 samples per model.
Models with several training runs show the mean over runs; every run is listed below.

### pass@k

| Model | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 | Mean score |
|---|---|---|---|---|---|---|
| Provided SFT | 0.245 | 0.379 | 0.510 | 0.609 | 0.684 | 0.312 |
| SFT | 0.240 | 0.371 | 0.498 | 0.596 | 0.672 | 0.306 |
| IPO | 0.299 | 0.434 | 0.551 | 0.637 | 0.706 | 0.353 |
| RLOO (2 runs) | 0.571 | 0.659 | 0.708 | 0.742 | 0.766 | 0.584 |
| RLOO + adaptive curr. | 0.581 | 0.687 | 0.745 | 0.780 | 0.810 | 0.594 |
| RLOO + fixed curr. | 0.527 | 0.644 | 0.709 | 0.748 | 0.778 | 0.543 |

### Outcomes (share of all samples)

| Model | Correct | Wrong answer | No answer (mostly cut off) |
|---|---|---|---|
| Provided SFT | 24.5% | 66.6% | 8.9% |
| SFT | 24.0% | 65.4% | 10.6% |
| IPO | 29.9% | 54.0% | 16.1% |
| RLOO (2 runs) | 57.1% | 12.4% | 30.5% |
| RLOO + adaptive curr. | 58.1% | 12.8% | 29.0% |
| RLOO + fixed curr. | 52.8% | 15.0% | 32.2% |

### Success rate by difficulty bucket

| Bucket | Problems | Provided SFT | SFT | IPO | RLOO | RLOO + adaptive curr. | RLOO + fixed curr. |
|---|---|---|---|---|---|---|---|
| 3 numbers, + − only | 182 | 0.43 | 0.42 | 0.52 | 0.89 | 0.83 | 0.78 |
| 3 numbers, needs × | 22 | 0.14 | 0.14 | 0.16 | 0.56 | 0.70 | 0.67 |
| 3 numbers, needs ÷ | 52 | 0.07 | 0.08 | 0.11 | 0.35 | 0.59 | 0.44 |
| 4 numbers, + − only | 91 | 0.38 | 0.36 | 0.45 | 0.84 | 0.79 | 0.69 |
| 4 numbers, needs × | 53 | 0.05 | 0.04 | 0.06 | 0.22 | 0.28 | 0.28 |
| 4 numbers, needs ÷ | 100 | 0.01 | 0.01 | 0.02 | 0.05 | 0.07 | 0.07 |

### Every training run

| Model | Run | Result file | pass@1 | pass@2 | pass@4 | pass@8 | pass@16 |
|---|---|---|---|---|---|---|---|
| RLOO | 1 | rloo_from_sft_lr1e-5_step99 | 0.572 | 0.659 | 0.707 | 0.740 | 0.766 |
| RLOO | 2 | rloo_baseline_seed1_step99 | 0.571 | 0.659 | 0.709 | 0.745 | 0.766 |

### Difference from RLOO (paired bootstrap over problems)

Per-problem pass@k averaged over each model's runs; 10000 resamples of the 500 problems. The 95% interval covers which problems were drawn, not training-seed noise.

| Model | pass@1 difference (95% interval) | pass@16 difference (95% interval) |
|---|---|---|
| RLOO + adaptive curr. | +1.0 pts (-1.0 to +2.9) | +4.4 pts (+2.3 to +6.5) |
| RLOO + fixed curr. | -4.4 pts (-6.4 to -2.3) | +1.2 pts (-1.2 to +3.6) |
