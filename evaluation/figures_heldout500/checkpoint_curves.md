Accuracy over training: 500 held-out problems x 16 samples per checkpoint.
Updates = number of RLOO gradient updates (0 = the SFT starting model).

### pass@1

| Run | 0 | 1 | 11 | 21 | 31 | 41 | 51 | 61 | 71 | 81 | 91 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RLOO run 1 | 0.240 | 0.325 | 0.440 | 0.462 | 0.479 | 0.492 | 0.526 | 0.535 | 0.552 | 0.554 | 0.564 | 0.572 |
| RLOO run 2 | 0.240 | 0.312 | 0.460 | 0.475 | 0.473 | 0.486 | 0.513 | 0.541 | 0.543 | 0.560 | 0.566 | 0.571 |
| RLOO + adaptive curr. | 0.240 | 0.270 | 0.449 | 0.502 | 0.534 | 0.564 | 0.547 | 0.560 | 0.583 | 0.590 | 0.592 | 0.581 |
| RLOO + fixed curr. | 0.240 | 0.293 | 0.471 | 0.489 | 0.515 | 0.516 | 0.525 | 0.506 | 0.524 | 0.494 | 0.493 | 0.527 |

### pass@16

| Run | 0 | 1 | 11 | 21 | 31 | 41 | 51 | 61 | 71 | 81 | 91 | 100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| RLOO run 1 | 0.672 | 0.662 | 0.598 | 0.624 | 0.658 | 0.708 | 0.708 | 0.712 | 0.712 | 0.724 | 0.738 | 0.766 |
| RLOO run 2 | 0.672 | 0.662 | 0.648 | 0.656 | 0.688 | 0.708 | 0.724 | 0.740 | 0.750 | 0.760 | 0.756 | 0.766 |
| RLOO + adaptive curr. | 0.672 | 0.672 | 0.710 | 0.738 | 0.740 | 0.760 | 0.776 | 0.758 | 0.772 | 0.786 | 0.800 | 0.810 |
| RLOO + fixed curr. | 0.672 | 0.672 | 0.590 | 0.596 | 0.666 | 0.698 | 0.742 | 0.774 | 0.764 | 0.768 | 0.766 | 0.778 |

### Mean pass@1 over training

Mean over the checkpoints at updates [1, 11, 21, 31, 41, 51, 61, 71, 81, 91, 100] (per problem, then averaged). Baseline = mean of RLOO run 1, RLOO run 2. 95% paired bootstrap over problems.

| Run | Mean pass@1 over training | Difference vs. baseline (95% interval) |
|---|---|---|
| Baseline (2 runs) | 0.500 | - |
| RLOO + adaptive curr. | 0.525 | +2.5 pts (+1.5 to +3.4) |
| RLOO + fixed curr. | 0.487 | -1.3 pts (-2.2 to -0.4) |

### Updates to reach pass@1 >= 0.543

First evaluated checkpoint at or above the level (checkpoints are 10 updates apart).

| Run | Updates |
|---|---|
| RLOO run 1 | 71 |
| RLOO run 2 | 71 |
| RLOO + adaptive curr. | 41 |
| RLOO + fixed curr. | not reached |
