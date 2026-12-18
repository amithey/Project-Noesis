# R5c — control for R5: ES stand on real legs (B) from all-ones gains (no R1b init)

- **Date/time:** 2026-12-07, 18:14–20:29 local (training 2 h 08 min, held-out evaluation 7 min); code `84b9e89`.
- **Why:** R5 started from the R1b gains, which were trained on native legs. R5c uses the same settings from the untrained brain, to see whether that start helped.
- **Command:**

```
python es_train.py --method es --stage stand --generations 12 --seconds 1.5 --workers 3 --wall-hours 3 --output <out>\R5c-es-stand-reallegs-ones --seeds-per-gen 4 --sigma 0.05 --lr 0.01 --legs real --kinematics <KIN> --muscle mean
python es_evaluate.py --gains <out>\R5c-es-stand-reallegs-ones\best-gains.npy --output <out>\R5c-es-stand-reallegs-ones\eval --label "R5c-es-stand-reallegs-ones es stand" --workers 3 --legs real --kinematics <KIN> --muscle mean
```

- The round script's `best_is_start` check crashed after the evaluation because PowerShell drops the empty init argument. This only affects the round-script check, not the results: best ≠ start (it improved at generations 1, 2 and 5).

## Training (4 seeds × 13 candidates, 1.5 s)

| Gen | pop mean | pop max | centre | best centre | improved | wall s |
|---|---|---|---|---|---|---|
| 0 | 0.4444 | 0.5889 | 0.4434 | 0.4434 | yes | 531 |
| 1 | 0.3674 | 0.5160 | 0.5047 | 0.5047 | yes | 532 |
| 2 | 0.3378 | 0.5872 | 0.5604 | 0.5604 | yes | 679 |
| 3 | 0.4375 | 0.6773 | 0.3404 | 0.5604 |  | 707 |
| 4 | 0.3819 | 0.5511 | 0.4898 | 0.5604 |  | 621 |
| 5 | 0.4558 | 0.6323 | **0.5722** | **0.5722** | yes | 726 |
| 6 | 0.4084 | 0.6794 | 0.3244 | 0.5722 |  | 667 |
| 7 | 0.4857 | 0.6762 | 0.1602 | 0.5722 |  | 673 |
| 8 | 0.4939 | 0.6234 | 0.4788 | 0.5722 |  | 587 |
| 9 | 0.4110 | 0.6309 | 0.4593 | 0.5722 |  | 588 |
| 10 | 0.4670 | 0.7081 | 0.2628 | 0.5722 |  | 681 |
| 11 | 0.4226 | 0.6317 | 0.5580 | 0.5722 |  | 655 |

No errors. Best 0.572 (generation 5) vs R5's 0.640. The centre swings widely from one generation to the next (0.16–0.57).
Best gains: mean 0.995, range [0.953, 1.047]. Their correlation with the R5 gain change is 0.36.

## Held-out (5 s; parent = untrained brain on B, the same episodes as R0e)

| Run | Seed | standing | upright | slip | v7 | v8 | forward mm | height mm | debounced steps LF..RH | extended support LF..RH | stride mm LF..RH |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R5c | 20001 | 0.398 | 0.792 | 3.16 | −0.191 | −0.371 | −0.56 | 1.53 | 5, 1, 3, 3, 4, 5 | .53, .09, .63, .14, .69, .35 | 1.46, 1.27, 2.08, .74, 2.09, 1.26 |
| R5c | 20002 | 0.830 | 0.821 | 3.05 | 0.494 | 0.166 | +0.80 | 1.23 | 4, 4, 6, 4, 8, 3 | .69, .11, .41, .25, .39, .79 | 1.61, .86, 1.67, .66, 1.10, .90 |
| R5c | 20003 | 0.435 | 0.799 | 3.37 | −0.135 | −0.338 | +0.67 | 1.48 | 3, 2, 6, 2, 8, 4 | .56, .03, .55, .15, .53, .49 | 1.74, 1.30, 2.46, .82, 1.90, 1.05 |
| R0e | 20001 / 20002 / 20003 | 0.498 / 0.813 / 0.588 | .796 / .814 / .799 | 3.01 / 3.14 / 3.18 | −0.036 / 0.467 / 0.110 | | | | | | |
| R5 | 20001 / 20002 / 20003 | 0.765 / 0.867 / 0.666 | .849 / .852 / .820 | 3.16 / 2.82 / 3.21 | 0.385 / 0.554 / 0.224 | | | | | | |

| Means | standing | upright | v7 | slip |
|---|---|---|---|---|
| R5c (from ones) | 0.555 | 0.804 | 0.056 | 3.19 |
| R0e (untrained) | 0.633 | 0.803 | 0.180 | 3.11 |
| R5 (from R1b) | **0.766** | **0.840** | **0.388** | 3.06 |

## Gates
**Stand FAILED:** it passes only "no physics errors". It does not beat the parent (worse on 20001 and 20003), and slip is worse than the parent.
**Walk FAILED:** it passes stepping on 4+ legs and stride ≥ 0.3 mm on every leg. Everything else fails.

## Interpretation
- From scratch, 12 generations of ES on B did **not** generalise. Training improved 0.443 → 0.572 on the 4 training seeds, but held-out standing fell below the untrained brain on 2 of 3 seeds. This looks like overfitting to the training seeds, as in R2b.
- **R5's start from R1b helped clearly.** The same budget gives held-out standing 0.766 vs 0.555, and only R5 beats the parent on every seed.
  Gains learned on native legs (support/stability) carry over to the real-leg body. So the next B rounds continue from R5's best, not from ones.
- LM extended support is again the weakest (0.03–0.11) and RF is the second weakest (0.14–0.25).

## Video
[`videos/R5c-noimprove.mp4`](../videos/R5c-noimprove.mp4) (seed 20001, 10 s; 2.8 MB): standing 0.302, upright 0.761, forward −1.70 mm.
That is no better than R0e (standing 0.372), so it is named `-noimprove`.

Files: [`R5c/`](R5c/) (evaluation.json, generations.jsonl, config.json, report.json, best-gains.npy). weights-best.npz is not committed.
