# Training state (for continuing on another computer)

This folder mirrors the state of every ES training run (`R1b` … `R10`, …) from the training PC. It is updated and pushed after every generation and every finished round.
The mirroring is automatic: a watcher on the training PC polls every 60 s.

Per run (`training-state/<run>/`):

| File | What it is |
|---|---|
| `best-gains.npy` | the 136 group gains of the best centre so far (what the held-out evaluation uses) |
| `last-mean-gains.npy` | the current ES mean (where training is) |
| `opt-state.npz` | Adam moments + RNG state (runs from R6 on); makes `--resume` exact |
| `config.json` | the full run configuration, including group names (gains are mapped by name) |
| `generations.jsonl` | one line per generation (fitness, centre, seeds, wall time) |
| `report.json` | only when the round finished |

**Not here:** `weights-best.npz` (the full plastic-edge weights). This repository is public, and those weights derive from the licensed FlyWire/MANC connectome.
They can be rebuilt from the parent checkpoint and `best-gains.npy`. Also not here: the connectome data (`data/`), the parent checkpoint, the brain cache and the kinematics file. Get these from the project owner.

## Continue on another computer

1. `git clone https://github.com/amithey/Project-Noesis.git && git checkout claude/project-thread-bqf8gk`
2. Get the data from the project owner: `data/` (connectome), `gpu-pilot/outputs/standing-001-train-11000/weights-last.npz` (parent), and `data/kinematics/single_steps_untethered.pkl`.
   The brain cache is rebuilt on first run.
   The data is in the private repo `amithey/noesis-data`, release `data-v1`: `noesis-data-2026-12-15.zip` (data/ + parent checkpoint) and `noesis-data-extra-2026-12-15.zip` (MANC/).
   Extract both into the project root (`Expand-Archive <zip> -DestinationPath $root -Force`).
3. Python environment as in `gpu-pilot/` (FlyGym 2.1, MuJoCo 3.9). Set `--workers` to about physical cores − 1.
   Point the scripts at the new paths: `$env:NOESIS_PROJECT = $root`. The core `noesis` package comes from branch `codex/brain-body-feedback` (commit `41b5fe6`):
   `git -C $root worktree add "$root\..\noesis-core" origin/codex/brain-body-feedback`, then `$env:NOESIS_CORE = (Resolve-Path "$root\..\noesis-core\src").Path`.
4. Either **resume a round exactly** (copy `training-state/<run>/*` into `gpu-pilot/outputs/claude-es/<run>/` first; same command and `--output`, plus `--resume`):

```
python es_train.py --method es --stage stand --generations 12 --seconds 3.0 --workers N --wall-hours 5 --output outputs/claude-es/<run> --seeds-per-gen 4 --sigma 0.1 --lr 0.01 --legs real --kinematics <KIN> --muscle mean --init-gains <previous run>/best-gains.npy --resume
```

   or **start the next round** from the latest best:

```
python es_train.py ... (same flags) --output outputs/claude-es/<new run> --init-gains training-state/<latest run>/best-gains.npy
```

5. Evaluate: `python es_evaluate.py --gains <run>/best-gains.npy --output <run>/eval --workers N --legs real --kinematics <KIN> --muscle mean`

Do not run the same round on two computers at once: both would push to `training-state/<run>/`. Give a run on another computer a new run id.
The run log and results are in [`docs/claude-training/README.md`](../docs/claude-training/README.md).
