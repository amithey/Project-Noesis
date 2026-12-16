# R15L-cma — sep-CMA-ES from R14L best, weakest-leg term 0.5 (second PC)

- **Date/time:** 2026-12-16, 14:37–18:27 local on DESKTOP-VPP3012 (7 workers), ~14 min per generation. Code `a8fadd4`, core `41b5fe6`.
- **Change vs R14L-cma:** start from R14L best-gains, `--leg-min-weight 0.5` (R14L 0.4), sigma 0.06 (0.08), 16 generations (12), wall 5 h.
  Training fitness is not comparable with R14L's (different weight).
- **Command:**

```
python es_train.py --method cma --stage stand --generations 16 --popsize 14 --sigma 0.06 --seconds 3.0 --seeds-per-gen 8 --grouping fine --train-seed-base 30000 --rng-seed 0 --threads-per-worker 1 --workers 7 --wall-hours 5 --legs real --kinematics <KIN> --muscle mean --leg-min-weight 0.5 --init-gains training-state\R14L-cma\best-gains.npy --output <out>\R15L-cma
python es_evaluate.py --gains <run>\best-gains.npy --output <run>\eval --workers 7 --legs real --kinematics <KIN> --muscle mean --label "R15L-cma leg-min-weight 0.5"
```

## Training (8 seeds × 15 candidates, 3 s)

| Gen | pop mean | pop max | centre | best centre | improved | wall s |
|---|---|---|---|---|---|---|
| 0 | 1.0296 | 1.0948 | 1.0828 | 1.0828 | yes (start) | 866 |
| 1 | 1.0279 | 1.0773 | 1.0976 | 1.0976 | yes | 851 |
| 2 | 1.0310 | 1.0888 | 1.0595 | 1.0976 |  | 853 |
| 3 | 1.0437 | 1.0915 | **1.1034** | **1.1034** | yes | 853 |
| 4 | 1.0182 | 1.0691 | 1.0852 | 1.1034 |  | 852 |
| 5 | 1.0316 | 1.0883 | 1.0369 | 1.1034 |  | 841 |
| 6 | 1.0206 | 1.0540 | 1.0808 | 1.1034 |  | 836 |
| 7 | 1.0226 | 1.0703 | 1.0432 | 1.1034 |  | 843 |
| 8 | 1.0208 | 1.0562 | 1.0841 | 1.1034 |  | 840 |
| 9 | 1.0126 | 1.0647 | 1.0628 | 1.1034 |  | 836 |
| 10 | 1.0166 | 1.0669 | 1.0029 | 1.1034 |  | 845 |
| 11 | 1.0252 | 1.1055 | 0.9057 | 1.1034 |  | 834 |
| 12 | 1.0234 | 1.0521 | 1.0425 | 1.1034 |  | 842 |
| 13 | 1.0194 | 1.0813 | 1.0584 | 1.1034 |  | 824 |
| 14 | 1.0273 | 1.1163 | 1.0386 | 1.1034 |  | 817 |
| 15 | 0.9956 | 1.0499 | 1.0741 | 1.1034 |  | 822 |

No errors. Best gains (generation 3): range [0.500, 1.500] (gains at both ±50% bounds); mean |change| vs R14L 0.041. No improvement after generation 3.

## Held-out (5 s; parent = untrained brain on B)

| Seed | standing | upright | slip | v7 | v8 | forward mm | height mm | debounced steps LF..RH | extended support LF..RH | stride mm LF..RH |
|---|---|---|---|---|---|---|---|---|---|---|
| 20001 | **0.935** | 0.907 | 2.59 | 0.667 | 0.341 | +2.06 | 1.19 | 10, 6, 3, 3, 8, 4 | .41, .46, .70, **.24**, .56, .45 | .50, .96, 1.31, .53, 1.40, .65 |
| 20002 | **0.967** | 0.929 | 2.31 | 0.714 | 0.359 | −0.21 | 1.08 | 8, 4, 7, 8, 7, **1** | **.27**, .52, .51, .43, .41, .42 | .52, .83, 1.31, .48, 1.09, .50 |
| 20003 | **0.908** | 0.899 | 2.70 | 0.620 | 0.280 | −0.45 | 1.18 | 7, 7, 5, **1**, 5, 10 | .35, .51, .61, **.25**, .59, .35 | .53, .83, 1.55, .57, 1.22, .53 |

| Means | standing | upright | v7 | slip | min-leg extended support |
|---|---|---|---|---|---|
| **R15L-cma best** | 0.937 | **0.912** | 0.667 | 2.53 | **0.24** |
| R14L-cma best | **0.961** | 0.908 | **0.707** | **2.50** | 0.16 |
| R10L best | 0.933 | 0.916 | 0.658 | 2.86 | 0.23 |

## Gates

**Stand FAILED; 4 of 6 checks pass.** Fails: standing ≥ 0.97 (0.935 / 0.967 / 0.908), every-leg extended support ≥ 0.3 (RF .24 / .25, LF .27).

**Walk FAILED; 6 of 9 checks pass** (R14L 5). Newly passes: every-leg extended support ≥ 0.2. Fails: forward ≥ 2 mm (+2.06 on 20001 only), forward beats parent, all 6 legs ≥ 2 debounced steps (RH 1 on 20002, RF 1 on 20003).

## Interpretation
- The stronger weakest-leg term balanced the legs better (min-leg 0.16 → 0.24, every leg ≥ 0.24 on every seed, the best balance so far) but cost standing (0.961 → 0.937). The weak leg is now RF on two seeds.
- The success criterion (every leg ≥ 0.3 on every seed and standing ≥ 0.93) is still not met; standing passes, legs miss by 0.03–0.06.
- Per the chaining rule (0.937 ≤ 0.961), R16L-cma starts from R14L best with sigma 0.04.
- Video: `docs/claude-training/videos/R15L-cma-10s.mp4`.
