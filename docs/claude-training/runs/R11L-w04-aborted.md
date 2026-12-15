# R11L-w04-aborted — R10L continuation at weakest-leg term 0.4 (second PC), stopped after 1 generation

- **Date/time:** 2026-12-15, ~14:04–14:11 local on DESKTOP-VPP3012. Code `a8fadd4`.
- **What:** same flags as R10L, `--init-gains training-state\R10L-leglift\best-gains.npy`, `--leg-min-weight 0.4`.
- **Generation 0:** pop mean 0.8594, pop max 0.9788, centre 0.9440 (= R10L best), no errors, 396 s.
- **Why aborted:** at 0.4 the weakest leg's extended support only rose from 0.19 (R9) to 0.23 (R10L), and load moved from LF to RM.
  The training thread asked to restart this round with `--leg-min-weight 0.6` from the same start. That run is `R11L-leglift`.
- No evaluation. State kept in `training-state/R11L-w04-aborted/` for reference only; do not resume it.
