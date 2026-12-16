# R14L-cma — separable CMA-ES from R11L best (second PC): new best standing

- **Date/time:** 2026-12-15 21:16 – 2026-12-16 00:08 local on DESKTOP-VPP3012 (7 workers), ~14 min per generation. Code `a8fadd4`, core `41b5fe6`.
- **Change vs R13L:** sep-CMA-ES instead of OpenAI-ES (popsize 14, sigma 0.08), same start (R11L best-gains), `--leg-min-weight 0.4`, 8 seeds per generation.
- **Command:**

```
python es_train.py --method cma --stage stand --generations 12 --popsize 14 --sigma 0.08 --seconds 3.0 --seeds-per-gen 8 --grouping fine --train-seed-base 30000 --rng-seed 0 --threads-per-worker 1 --workers 7 --wall-hours 4 --legs real --kinematics <KIN> --muscle mean --leg-min-weight 0.4 --init-gains training-state\R11L-leglift\best-gains.npy --output <out>\R14L-cma
python es_evaluate.py --gains <run>\best-gains.npy --output <run>\eval --workers 7 --legs real --kinematics <KIN> --muscle mean --label "R14L-cma leg-min-weight 0.4"
```

## Training (8 seeds × 15 candidates, 3 s)

| Gen | pop mean | pop max | centre | best centre | improved | wall s |
|---|---|---|---|---|---|---|
| 0 | 0.8534 | 0.9474 | 0.9178 | 0.9178 | yes (start) | 871 |
| 1 | 0.8677 | 0.9574 | 0.9473 | 0.9473 | yes | 843 |
| 2 | 0.8747 | 0.9699 | 0.8106 | 0.9473 |  | 849 |
| 3 | 0.9031 | 0.9754 | 0.9725 | 0.9725 | yes | 842 |
| 4 | 0.9038 | 0.9611 | 0.9786 | 0.9786 | yes | 838 |
| 5 | 0.9151 | 0.9826 | 0.9440 | 0.9786 |  | 844 |
| 6 | 0.9511 | 0.9893 | 0.9784 | 0.9786 |  | 844 |
| 7 | 0.9379 | 0.9933 | 0.9734 | 0.9786 |  | 844 |
| 8 | 0.9589 | 0.9953 | 1.0273 | 1.0273 | yes | 844 |
| 9 | 0.9473 | 1.0234 | 0.9978 | 1.0273 |  | 844 |
| 10 | 0.9749 | 1.0200 | 0.9565 | 1.0273 |  | 845 |
| 11 | 0.9812 | 1.0317 | **1.0306** | **1.0306** | yes | 843 |

No errors. Population mean rose steadily (0.85 → 0.98), unlike R12L/R13L (ES), which never beat the start.
Best gains (generation 11): range [0.529, 1.500] (max |gain − 1| = 0.50, at the ±50% bound); mean |change| vs R11L 0.092.

## Held-out (5 s; parent = untrained brain on B)

| Seed | standing | upright | slip | v7 | v8 | forward mm | height mm | debounced steps LF..RH | extended support LF..RH | stride mm LF..RH |
|---|---|---|---|---|---|---|---|---|---|---|
| 20001 | **0.964** | 0.956 | 2.50 | 0.712 | 0.396 | +1.48 | 1.01 | 9, 4, 6, 9, 7, **1** | **.29**, **.29**, .72, .42, **.24**, .82 | .34, .65, 1.11, .66, .63, .52 |
| 20002 | **0.934** | 0.880 | 2.63 | 0.664 | 0.341 | +1.15 | 1.25 | 5, 6, 5, 5, 6, 6 | .45, .54, .75, .32, .41, .34 | .47, .82, 1.32, .75, 1.16, .77 |
| 20003 | **0.985** | 0.888 | 2.37 | 0.747 | 0.387 | +0.18 | 1.21 | 4, 5, 6, 6, 2, 3 | .36, .66, .72, **.28**, .64, **.16** | .53, .75, 1.38, .50, 1.11, .53 |

| Means | standing | upright | v7 | slip | min-leg extended support |
|---|---|---|---|---|---|
| **R14L-cma best** | **0.961** | 0.908 | **0.707** | **2.50** | 0.16 |
| R11L best | 0.874 | 0.916 | 0.563 | 3.01 | 0.17 |
| R10L best | 0.933 | 0.916 | 0.658 | 2.86 | 0.23 |
| R9 best | 0.943 | 0.909 | 0.672 | 2.76 | 0.19 |

## Gates

**Stand FAILED; 4 of 6 checks pass.** Fails: standing ≥ 0.97 (0.964 / 0.934 / 0.985), every-leg extended support ≥ 0.3 (LF .29, LM .29, RM .24 on 20001; RF .28, RH .16 on 20003).

**Walk FAILED; 5 of 9 checks pass.** Fails: forward ≥ 2 mm, forward beats parent, all 6 legs ≥ 2 debounced steps (RH 1 on 20001), every-leg extended support ≥ 0.2 (RH .16 on 20003).

## Interpretation
- CMA-ES escaped the plateau where ES stalled: best held-out standing so far (0.961, two seeds above 0.96, one at 0.985), lowest slip, highest v7.
- Leg balance is not solved: the weak leg moves around by seed (RM on 20001, RH on 20003). Several gains now sit at the ±50% bound.
- Next (R15L-cma): CMA-ES from R14L best, `--leg-min-weight 0.5`, sigma 0.06, 16 generations.
- Video: `docs/claude-training/videos/R14L-cma-10s.mp4`.
