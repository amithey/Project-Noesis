# R16L-cma — sep-CMA-ES, weakest-leg term 0.5 (second PC, chained)

- **Date/time:** 2026-12-17 17:54 – 2026-12-17 19:25 local on DESKTOP-VPP3012 (7 workers). Code `a8fadd4`, core `41b5fe6`.
- **Settings:** start `..\training-state\R14L-cma\best-gains.npy`, `--leg-min-weight 0.5`, sigma 0.04, popsize 14, 8 seeds, 3.0 s, 16 generations. Chosen by the chaining rule (see the training thread). This doc was written automatically.

## Training

| Gen | pop mean | pop max | centre | best centre | improved | wall s |
|---|---|---|---|---|---|---|
| 0 | 1.0395 | 1.0912 | 1.0828 | 1.0828 | yes | 831 |
| 1 | 1.0229 | 1.0674 | 1.0376 | 1.0828 |  | 796 |
| 2 | 1.0144 | 1.0787 | 1.0847 | 1.0847 | yes | 808 |
| 3 | 1.0635 | 1.0982 | 1.0512 | 1.0847 |  | 802 |
| 4 | 1.0147 | 1.0751 | 1.0313 | 1.0847 |  | 800 |
| 5 | 1.0367 | 1.1004 | 1.0877 | 1.0877 | yes | 802 |
| 6 | 1.0499 | 1.0994 | 1.0531 | 1.0877 |  | 796 |
| 7 | 1.0705 | 1.1305 | 1.0641 | 1.0877 |  | 796 |
| 8 | 1.0463 | 1.1046 | 1.0467 | 1.0877 |  | 798 |
| 9 | 1.0531 | 1.0950 | 1.0896 | 1.0896 | yes | 807 |
| 10 | 1.0510 | 1.1411 | 1.0960 | 1.0960 | yes | 883 |
| 11 | 1.0455 | 1.1035 | 1.0714 | 1.0960 |  | 828 |
| 12 | 1.0665 | 1.1501 | 1.1088 | 1.1088 | yes | 842 |
| 13 | 1.0592 | 1.1130 | 1.0774 | 1.1088 |  | 842 |
| 14 | 1.0538 | 1.1062 | 1.0585 | 1.1088 |  | 844 |
| 15 | 1.0592 | 1.1176 | 1.0391 | 1.1088 |  | 839 |

Errors: 0. Best gains (generation 12): range [0.500, 1.500]; mean |change| vs start 0.046.

## Held-out (5 s)

| Seed | standing | upright | slip | v7 | v8 | forward mm | height mm | debounced steps LF..RH | extended support LF..RH | stride mm LF..RH |
|---|---|---|---|---|---|---|---|---|---|---|
| 20001 | 0.998 | 0.892 | 2.37 | 0.769 | 0.429 | +0.74 | 1.17 | 6, 8, 5, 5, 5, 3 | 0.48, 0.60, 0.65, 0.40, 0.37, 0.42 | 0.44, 0.87, 1.05, 0.69, 1.04, 0.47 |
| 20002 | 0.931 | 0.960 | 2.47 | 0.658 | 0.343 | +1.84 | 1.05 | 9, 3, 3, 6, 4, 4 | 0.32, 0.29, 0.72, 0.35, 0.18, 0.86 | 0.39, 0.74, 1.20, 0.41, 0.65, 0.69 |
| 20003 | 0.979 | 0.952 | 2.52 | 0.738 | 0.422 | +1.79 | 1.11 | 8, 8, 3, 11, 2, 1 | 0.43, 0.39, 0.66, 0.37, 0.25, 0.83 | 0.47, 0.97, 1.12, 0.59, 1.00, 0.60 |

| Means | standing | upright | v7 | slip | min-leg extended support |
|---|---|---|---|---|---|
| **R16L-cma best** | 0.969 | 0.935 | 0.722 | 2.45 | 0.18 |
| R14L-cma best | 0.961 | 0.908 | 0.707 | 2.50 | 0.16 |
| R15L-cma best | 0.937 | 0.912 | 0.667 | 2.53 | 0.24 |

## Gates

**Stand FAILED; 4 of 6 checks pass.** Fails: standing_ge_0.97_every_seed, every_leg_extended_support_ge_0.3_every_seed.

**Walk FAILED; 5 of 9 checks pass.** Fails: forward_ge_2mm_every_seed, all_6_legs_2plus_debounced_steps, every_leg_extended_support_ge_0.2_every_seed, forward_beats_parent_every_seed.

## Result

- Success criterion (every leg ≥ 0.3 on every seed and standing ≥ 0.93): **not met**.
- Video: `docs/claude-training/videos/R16L-cma-10s.mp4`.
