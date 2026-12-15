# Claude training track: standing, then walking (from 2026-11-25)

Goal: train the fly's connectome "brain" (FlyWire/MANC LIF network in FlyGym 2)
until it passes fixed acceptance gates for **standing**, then for **walking**.
Every run is documented here (`runs/`), and every progress step has a saved
10-second video (`videos/`).

## What was learned from the previous ~40 experiments (E2 to EC1, Oct 28 - Nov 18)

* All used the same family: per-step reward-modulated perturbation plasticity
  on ~85k edges into leg motor/circuit neurons, with OU exploration currents.
* Weight changes stayed tiny (about 1e-5 relative, at most ~1%) and noisy.
  Training rewards rose in some contexts, but **frozen** evaluation never kept
  the gain (EC1: retention failed against parent, reset and stage-1 controls).
* Structured muscle-pool search (MB1/MC1), command limiter (CS1), force bounds
  (AF1), eligibility delay (ED1/ED2), episodic carry (EW1/EC1) all failed gates.
* The frozen parent already "stands" ~91-93% of the time (claw-only support),
  so the standing problem is mostly about stability and slip; walking was never
  observed (no tripod, no consistent forward displacement).

So repeating per-step plasticity with new hyperparameters is unlikely to help.

## Methods in this track

| ID | Method | Why it differs |
|---|---|---|
| ES | OpenAI evolution strategies, antithetic pairs, rank shaping, Adam | Episode-level credit; trains exactly what is evaluated (frozen brain, no exploration current) |
| CMA | Separable CMA-ES | Adapts per-group search scale; robust on noisy returns |
| (later) ES-coarse | ES with gains shared across the six legs (~30 groups) | Lower-dimensional, symmetric; tests if fewer parameters learn faster |
| (later) curriculum | Walk stage starts from the best stand-stage gains | Standing first, then walking |

Parameterisation (all methods): one multiplicative gain per *group* of existing
plastic edges. Group = postsynaptic population (each leg joint's agonist or
antagonist motor pool, or circuit class/side/neuromere) x presynaptic sign.
Topology and signs never change; every magnitude stays within the project's
original-reference +-50% bound. Checkpoints are MotorPlasticity-compatible.

Code: `gpu-pilot/es_train.py`, `gpu-pilot/es_evaluate.py`,
`gpu-pilot/src/noesis_gpu/es_brain.py`.

## Acceptance gates

See [GATES.md](GATES.md). Fixed before any run; never relaxed after seeing results.

## Run log

| Run | Date | Method | Stage | Gens x pop x sec | Best train fitness | Stand gate | Walk gate | Video |
|---|---|---|---|---|---|---|---|---|
| [R0](runs/R0-parent-eval.md) | 2026-11-25 | parent baseline (no training) | - | - | - (held-out v7 0.608/0.617/0.626) | FAIL (standing 0.90-0.91) | FAIL (fwd 0.3-1.6 mm) | [R0-parent-eval-10s.mp4](videos/R0-parent-eval-10s.mp4) |
| [smoke](runs/smoke.md) | 2026-11-25 | ES (pipeline check) | stand | 1 x 5 x 0.5 s | 0.652 (centre) | n/a | n/a | - |
| [R1](runs/R1-es-stand.md) | 2026-11-25 | ES | stand | 3/20 x 13 x 1.5 s | aborted (best = parent; varying seed) | not run | not run | - |
| [R1b](runs/R1b-es-stand-fixedseeds.md) | 2026-11-25 | ES, fixed seeds 30000-1 | stand | 15 x 13 x 2 seeds x 1.5 s | 0.742 (parent 0.706) | FAIL (standing 0.94/0.98/0.87; v7 mean 0.658 vs 0.617) | FAIL | [R1b-...-10s.mp4](videos/R1b-es-stand-fixedseeds-10s.mp4) |
| [R2b](runs/R2b-cma-stand-fixedseeds.md) | 2026-11-25 | sep-CMA, fixed seeds 30000-1 | stand | 15 x 13 x 2 seeds x 1.5 s | 0.751 (parent 0.706) | FAIL (falls on 20002: upright 0.21; v7 mean 0.436) | FAIL | [R2b-...-10s.mp4](videos/R2b-cma-stand-fixedseeds-10s.mp4) |
| [R3](runs/R3-es-stand-from-R1b.md) | 2026-11-26 | ES from R1b (no change) | stand | 12/15 x 13 x 2 seeds x 1.5 s | 0.765 (start 0.742) | FAIL (standing 0.91/0.92/0.84; v7 mean 0.591; no improvement) | FAIL (all-6-legs steps PASS) | [R3-...-10s.mp4](videos/R3-es-stand-from-R1b-10s.mp4) |
| [R0c](runs/R0c-parent-sizemuscle-eval.md) | 2026-11-26 | parent, `--muscle size` (no training) | - | - | - (held-out v7 0.407/0.437/0.557) | FAIL (standing 0.77-0.86; sits on abdomen) → size muscles not adopted | FAIL | stills in runs/audit-legs |
| [R4](runs/R4-es-stand-4seeds.md) | 2026-11-26 | ES from R1b, `--seeds-per-gen 4` | stand | 7/12 x 13 x 4 seeds x 1.5 s | interrupted; 0.7004 (start 0.6998) | not run | not run | - |
| [legs-fix](runs/legs-fix.md) | 2026-11-26 | `--legs real` (rest/range from real fly kinematics); A/B/C comparison | - | - | - | A .905 / B .633 / C .336 mean standing | - | - |
| [R0d](runs/R0d.md) | 2026-11-26 | baseline A: native legs, mean muscles (no training) | - | - | - | FAIL | FAIL (stride ≥0.3 PASS) | [R0d-baseline.mp4](videos/R0d-baseline.mp4) |
| [R0e](runs/R0e.md) | 2026-11-26 | baseline B: real leg ranges, mean muscles (no training) — **training variant from R5 on** | - | - | - (held-out v7 -0.04/0.47/0.11) | FAIL (standing 0.50/0.81/0.59) | FAIL (stride ≥0.3 PASS) | [R0e-baseline-real-legs.mp4](videos/R0e-baseline-real-legs.mp4) |
| [R5](runs/R5.md) | 2026-11-26 / 12-07 | ES from R1b on real legs (B), 4 seeds (paused after gen 9, resumed) | stand | 12 x 13 x 4 seeds x 1.5 s | 0.640 (start 0.198; B parent 0.443) | FAIL (standing 0.77/0.87/0.67 vs R0e 0.50/0.81/0.59; v7 beats parent every seed; LM/RF support < 0.3) | FAIL | [R5.mp4](videos/R5.mp4) |
| [R5c](runs/R5c.md) | 2026-12-07 | ES on real legs (B) from all-ones gains (control for R5) | stand | 12 x 13 x 4 seeds x 1.5 s | 0.572 (start 0.443) | FAIL (standing 0.40/0.83/0.44, worse than R0e on 2 seeds; overfit) → R1b/R5 start helps | FAIL | [R5c-noimprove.mp4](videos/R5c-noimprove.mp4) |
| [R6](runs/R6.md) | 2026-12-07 | ES from R5 best on real legs, `--seconds 3.0` | stand | 12 x 13 x 4 seeds x 3 s | 0.691 = start (no centre beat it) | FAIL; last mean: standing 0.78/0.81/0.80 (mean 0.797 vs R5 0.766), all 6 legs ≥ 2 steps PASS; v7 vs parent fails on 20002 | FAIL | [R6-lastmean.mp4](videos/R6-lastmean.mp4) |
| [R7](runs/R7.md) | 2026-12-08 | ES from R6 last mean on real legs, `--sigma 0.1`, 3 s | stand | 11/12 x 13 x 4 seeds x 3 s (wall budget; PC standby 5.5 h) | 0.725 (start 0.561) | FAIL, 4/6 checks pass: upright ≥ 0.85 and v7 beats parent PASS; standing 0.88/0.85/0.74; LM support 0.25–0.29 < 0.3 | FAIL, 6/9 pass (every-leg support ≥ 0.2 PASS); forward < 2 mm | [R7.mp4](videos/R7.mp4) |
| [R8](runs/R8.md) | 2026-12-08 | ES from R7 best on real legs, sigma 0.1, 3 s (same config) | stand | 12 x 13 x 4 seeds x 3 s | 0.746 (start 0.725) | FAIL, 4/6: standing 0.92/0.96/0.91 (mean 0.929 > native parent 0.905); LF support 0.20–0.29 < 0.3 | FAIL, 7/9 (standing ≥ 0.90 PASS); only forward fails | [R8.mp4](videos/R8.mp4) |
| [R9](runs/R9.md) | 2026-12-08 | ES from R8 best on real legs, sigma 0.1, 3 s (same config) | stand | 12 x 13 x 4 seeds x 3 s | 0.786 (start 0.746) | FAIL, 4/6: standing 0.93/0.94/0.95 (mean 0.943), upright 0.909; LF support 0.19–0.29 two rounds running | FAIL, 5/9 (RH 1 step on one seed; LF < 0.2 on one seed) | [R9.mp4](videos/R9.mp4) |
| [R10](runs/R10.md) | 2026-12-15 | ES from R9 best on real legs, sigma 0.1, 3 s (same config) | stand | 11/12 x 13 x 4 seeds x 3 s (wall budget) | 0.847 (start 0.786) | FAIL, 4/6: standing 0.93/0.93/0.98 (mean 0.942, flat vs R9); RM support 0.11, LF < 0.3 third round | FAIL, 6/9 | [R10-noimprove.mp4](videos/R10-noimprove.mp4) |
