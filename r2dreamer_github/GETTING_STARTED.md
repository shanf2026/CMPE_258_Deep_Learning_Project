# Getting started: install, train, evaluate

This guide covers installing this repository and running the Atari corruption experiments
(frame drop / input delay) on Breakout and Space Invaders. For the original R2-Dreamer
documentation see [README.md](README.md).

All commands are run from the repository root. Examples use Windows PowerShell; on Linux/macOS
replace `.venv\Scripts\python.exe` with `.venv/bin/python`.

## 1. Requirements

| | Tested with | Notes |
|---|---|---|
| OS | Windows 11, Ubuntu 24.04 | |
| Python | 3.11 (required: `>=3.11,<3.12`) | |
| GPU | NVIDIA RTX 4090 (24 GB) | a 1M-step Atari run peaks at ~16 GB VRAM |
| RAM | 32 GB | training peaks at ~9 GB; a 50-env evaluation needs more |
| Disk | ~13 GB free per long run | each run keeps a ~11.3 GB replay-buffer checkpoint |

## 2. Install

### Option A: uv (recommended)

```powershell
cd r2dreamer_github
uv venv --python 3.11 .venv
# PyTorch with CUDA first (the default PyPI wheel on Windows is CPU-only)
uv pip install --python .venv torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
# then the project with the Atari extra
uv pip install --python .venv -e ".[atari]"
```

### Option B: plain pip

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -e ".[atari]"
```

Other extras: `dmc`, `crafter`, `metaworld`, `memorymaze`, `isaaclab`, `all`
(e.g. `-e ".[atari,dmc]"`). Docker: see [docs/docker.md](docs/docker.md).

### Check the install

```powershell
.venv\Scripts\python.exe -c "import torch, ale_py; print(torch.__version__, torch.cuda.is_available())"
```

This should print `2.8.0+cu128 True`. Then run a short smoke test (a few minutes):

```powershell
.venv\Scripts\python.exe train.py env=atari100k env.task=atari_breakout model.rep_loss=dreamer model.compile=False env.steps=2000 logdir=logdir/smoke
```

> **Windows:** always pass `model.compile=False` (torch.compile needs Triton, which is usually
> unavailable on Windows). The experiment runner below already does this.

## 3. Training

### 3.1 Single run with `train.py`

`train.py` is configured with [Hydra](https://hydra.cc): any config value can be overridden on the
command line as `key=value` (defaults in `configs/configs.yaml`, `configs/env/*.yaml`,
`configs/model/*.yaml`).

```powershell
# Atari 100k Breakout, original Dreamer loss
.venv\Scripts\python.exe train.py env=atari100k env.task=atari_breakout model.rep_loss=dreamer model.compile=False logdir=logdir/breakout_test

# same, with corruptions (applied to training and, by default, evaluation)
.venv\Scripts\python.exe train.py env=atari100k env.task=atari_breakout model.rep_loss=dreamer model.compile=False `
    env.corruption.frame_drop_prob=0.1 env.corruption.input_delay=1 logdir=logdir/breakout_fd_delay
```

Useful options:

| Option | Meaning |
|---|---|
| `env.task=atari_space_invaders` | another Atari game (`atari_<name>`) |
| `env.steps=4e6` | training budget in **frames** (1 agent step = 4 frames, so `4e6` = 1M agent steps) |
| `env.train_ratio=64` | replayed steps per environment step (Atari 100k default: 128) |
| `model.rep_loss=r2dreamer` | algorithm: `r2dreamer`, `dreamer`, `infonce`, `dreamerpro` |
| `env.corruption.frame_drop_prob=0.1` | probability that a new frame is dropped (the last frame is repeated) |
| `env.corruption.frame_drop_mode=black` | show a black frame instead of repeating the last one |
| `env.corruption.input_delay=1` | actions are executed this many agent steps late |
| `env.corruption.input_delay_jitter=0` | extra random delay, uniform in `[delay, delay + jitter]` |
| `env.corruption.eval=False` | keep evaluation episodes uncorrupted |
| `trainer.eval_every=2.5e5` / `trainer.checkpoint_every=2.5e5` | eval / checkpoint interval (frames) |
| `trainer.video_save=True` | also write logged videos as mp4 under `<logdir>/videos/` |
| `resume=True` | continue from `<logdir>/checkpoint.pt` (pass the same logdir and overrides) |

Monitor training:

```powershell
.venv\Scripts\python.exe -m tensorboard.main --logdir logdir
```

Each run folder also has `console.log` and `metrics.jsonl` (training and eval scores per step).

### 3.2 The corruption experiments: `runs/breakout_corruption.py`

The runner trains the named configurations one after another with the settings used in this
project (original Dreamer loss, seed 0, corruptions also applied in evaluation), records
time / VRAM / RAM in `monitor.csv`, and writes `summary.md` in the output root.

```powershell
# list of run names: see the RUNS dict at the top of runs/breakout_corruption.py
# Atari 100k budget (100k agent steps): baseline, frame_drop_0.1, input_delay_1, frame_drop_0.1_input_delay_1
.venv\Scripts\python.exe runs\breakout_corruption.py --only baseline frame_drop_0.1

# 1M agent steps (4M frames, train_ratio 64): *_1m runs, written to logdir/breakout_1m
.venv\Scripts\python.exe runs\breakout_corruption.py --only baseline_1m input_delay_1_1m --root logdir/breakout_1m

# another game (default output root: logdir/spaceinvaders_corruption)
.venv\Scripts\python.exe runs\breakout_corruption.py --task atari_space_invaders --only baseline

# quick dry run with a tiny budget (separate output folder)
.venv\Scripts\python.exe runs\breakout_corruption.py --only baseline --steps 2000
```

| Run name | Corruption in training | Budget |
|---|---|---|
| `baseline`, `frame_drop_0.1`, `input_delay_1`, `frame_drop_0.1_input_delay_1` | none / F 0.1 / D 1 / both | 100k agent steps |
| `baseline_1m`, `frame_drop_0.1_1m`, `input_delay_1_1m`, `frame_drop_0.1_input_delay_1_1m` | none / F 0.1 / D 1 / both | 1M agent steps |
| `*_2m` (all four), `baseline_3m`, `baseline_4m` | as named | 2M / 3M / 4M agent steps |

**Pause and resume.** Stop the process at any time (Ctrl+C or end the process). Re-running the
same command skips finished runs (those with `resources.json`) and resumes unfinished ones from
their last checkpoint (`checkpoint.pt` + `checkpoint_buffer_<step>.bin`), losing at most one
checkpoint interval of work.

**Extending a finished run** (e.g. 1M → 2M agent steps) without touching the original folder:

```powershell
$root = "logdir\breakout_1m"
Copy-Item -Recurse "$root\frame_drop_0.1_1m" "$root\frame_drop_0.1_2m"
Remove-Item "$root\frame_drop_0.1_2m\resources.json"   # otherwise the run counts as finished
Remove-Item -Recurse "$root\frame_drop_0.1_2m\.hydra"  # rewritten with the new budget on start
.venv\Scripts\python.exe runs\breakout_corruption.py --only frame_drop_0.1_2m --root logdir/breakout_1m
```

A new run name needs an entry in `RUNS` with the larger `env.steps`, as the existing `*_2m`
entries show.

**Time and disk.** On an RTX 4090 the runner trains about 375k frames per hour, so a 1M-agent-step
run (4M frames) takes ~11 h; other load on the machine can halve that. Each long run keeps a
~11.3 GB replay-buffer checkpoint (only the latest one).

## 4. Evaluation

`runs/eval_corruption.py` loads the final model of each run (`latest.pt`) and plays it under every
test case in a test-cases file, one line per case:

```text
frame_drop 0, input_delay 0
frame_drop 0.1, input_delay 1
```

The test cases used in this project are in [test_cases.txt](test_cases.txt).

```powershell
# 100 episodes per model and test case, CleanRL-style protocol, 50 games in parallel at a time
.venv\Scripts\python.exe runs\eval_corruption.py --root logdir/breakout_1m --cases test_cases.txt `
    --runs baseline_1m frame_drop_0.1_1m input_delay_1_1m frame_drop_0.1_input_delay_1_1m `
    --episodes 100 --chunk 50 --cleanrl --out eval_cleanrl_100ep
```

| Option | Meaning |
|---|---|
| `--episodes N` | episodes per model and test case |
| `--chunk N` | at most N environments at once (each is a process; keep ≤ 50 with 32 GB RAM) |
| `--cleanrl` | CleanRL-style protocol: FIRE pressed automatically at reset and after each lost life, ε = 0.01 random actions. Without it: greedy actions, and the agent must serve itself (episodes can stall until the time limit) |
| `--out NAME` | output folder inside `--root` |

Results go to `<root>/<out>/results.json` (every episode) and `results.md` (tables). Re-running
skips (test case, model) pairs that are already in `results.json`, so models or test cases can be
added later.

### Charts

```powershell
# grouped bar chart: one group per test case, one bar per model (legend in the given order)
.venv\Scripts\python.exe runs\plot_eval_bars.py --root logdir/breakout_1m --out eval_cleanrl_100ep `
    --runs baseline_1m frame_drop_0.1_1m input_delay_1_1m frame_drop_0.1_input_delay_1_1m `
    --name scores_bar_1m --title "Breakout 1M" --episodes-desc "episodes, CleanRL-style"

# score histograms, one figure per model
.venv\Scripts\python.exe runs\plot_eval_hist.py --root logdir/breakout_1m --out eval_cleanrl_100ep
```

Charts are written as PNG and SVG next to `results.json`. Only test cases that every listed model
has been evaluated on are drawn.

## 5. Troubleshooting

- **`torch.cuda.is_available()` is `False`:** the CPU wheel of PyTorch was installed. Reinstall it
  from the CUDA index (step 2).
- **Errors mentioning Triton or `torch.compile`:** add `model.compile=False`.
- **Out of RAM during evaluation:** lower `--chunk`.
- **A run is skipped by the runner:** its folder has `resources.json`, so it is treated as
  finished. Use a new run name to train further (see *Extending a finished run*).
- Other installation issues: [docs/troubleshooting.md](docs/troubleshooting.md).
