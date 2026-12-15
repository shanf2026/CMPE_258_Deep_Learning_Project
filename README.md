# Arcade Stress Benchmark

### 👥 Team Members
* **Frank Shan**
* **Daniel Chiu**
* **Katriel Chiu**

### 📝 Abstract
Reproducible evaluation of visual reinforcement-learning agents under unreliable timing and observations.

The project compares three model-free Atari agents—PPO, DQN, and SAC—with a DreamerV3 world-model agent on:

- `BreakoutNoFrameskip-v4`
- `SpaceInvadersNoFrameskip-v4`

The benchmark studies two temporal disturbances:

1. **Action delay:** the environment executes an earlier action than the one most recently selected by the agent.
2. **Frame drop:** with probability `drop_prob`, the agent receives the previous observation again.

The primary outcome is mean episodic score. The repository also records score variability, episode length, gameplay videos, TensorBoard scalars, and— for the DreamerV3 runs—resource measurements such as wall time, GPU memory, RAM, and GPU utilization.

## Repository structure

```text
.
├── Code/
│   ├── cleanrl/                         # PPO, DQN, and SAC implementations
│   ├── cleanrl_utils/                   # Atari wrappers and utilities
│   ├── ppo_eval_stress.py               # PPO stress evaluation
│   ├── dqn_eval_stress.py               # DQN stress evaluation
│   ├── sac_eval_stress.py               # SAC stress evaluation
│   ├── ppo_stress_results.csv           # Committed PPO evaluation summaries
│   ├── dqn_stress_results.csv           # Committed DQN evaluation summaries
│   ├── sac_stress_results.csv           # Committed SAC evaluation summaries
│   ├── pyproject.toml                   # CleanRL environment and dependencies
│   └── uv.lock                          # Locked dependency versions
├── r2dreamer_github/                    # DreamerV3 implementation and logs
│   ├── train.py                         # DreamerV3 training entry point
│   ├── dreamer.py                       # DreamerV3 agent
│   ├── envs/                            # Atari and other environment adapters
│   ├── runs/                            # Training/evaluation helper scripts
│   ├── logdir/                           # Metrics, summaries, and charts
│   ├── configs/                          # Hydra configuration files
│   └── pyproject.toml                    # DreamerV3 environment and dependencies
├── README.md
└── CMPE 258 Project Proposal.docx
```

The `r2dreamer_github` directory name is retained from the upstream project layout. The reported world-model experiments in this repository use the standard DreamerV3 configuration, selected with `model.rep_loss=dreamer`.

## Requirements

### Model-free agents: PPO, DQN, and SAC

The CleanRL Atari environment requires Python 3.8–3.10 according to `Code/pyproject.toml`. The examples below use Python 3.10 and `uv`.

Install `uv` from <https://docs.astral.sh/uv/> if it is not already installed.

Linux/macOS:

```bash
cd Code
uv venv --python 3.10
uv pip install --python .venv/bin/python -e ".[atari]"
# Optional: verify that the Atari ROMs are registered
uv run python -c "import gymnasium as gym; print(gym.make('BreakoutNoFrameskip-v4'))"
```

Windows PowerShell:

```powershell
cd Code
uv venv --python 3.10
uv pip install --python .venv\Scripts\python.exe -e ".[atari]"
```

The Atari extra installs Gymnasium/ALE support, OpenCV, and the other dependencies required by the CleanRL scripts. If the ROM package has not been registered automatically, install the Atari ROMs with the `AutoROM` command supplied by the installed package.

### DreamerV3

The DreamerV3 environment is separate from the CleanRL environment. Its `pyproject.toml` requires Python 3.11 and pins its own PyTorch, TorchRL, Gymnasium, Hydra, and Atari dependencies.

Linux/macOS:

```bash
cd r2dreamer_github
uv venv --python 3.11
uv pip install --python .venv/bin/python -e ".[atari]"
```

Windows PowerShell:

```powershell
cd r2dreamer_github
uv venv --python 3.11
uv pip install --python .venv\Scripts\python.exe -e ".[atari]"
```

The DreamerV3 implementation is most reliable in a Linux/Ubuntu environment with a CUDA-capable GPU. On Windows, use `model.compile=False`, as done in the committed corruption-run commands. If the environment cannot import an Atari game, install/register the Atari ROM package appropriate to your platform before training.

## Training model-free agents

Run commands from the `Code` directory. All scripts use CleanRL's single-file style and write TensorBoard logs below `runs/`.

### PPO

Clean PPO training:

```bash
uv run python cleanrl/ppo_atari_save_model.py \
  --env-id BreakoutNoFrameskip-v4 \
  --total-timesteps 10000000 \
  --seed 1 \
  --capture-video
```

The script saves weights as:

```text
runs/<run_name>/ppo_atari_save_model.pt
```

PPO training with disturbances:

```bash
uv run python cleanrl/ppo_atari_delay_drop_prob.py \
  --env-id BreakoutNoFrameskip-v4 \
  --total-timesteps 10000000 \
  --delay 1 \
  --drop-prob 0.1 \
  --seed 1 \
  --capture-video
```

### DQN

```bash
uv run python cleanrl/dqn_atari_save_model.py \
  --env-id BreakoutNoFrameskip-v4 \
  --total-timesteps 10000000 \
  --seed 1 \
  --save-model \
  --capture-video
```

The results is written below the generated `runs/<run_name>/` directory. The exact filename is printed at the end of training and should be passed to `dqn_eval_stress.py`.

### SAC

Clean SAC training:

```bash
uv run python cleanrl/sac_atari_save_model.py \
  --env-id BreakoutNoFrameskip-v4 \
  --total-timesteps 5000000 \
  --seed 1 \
  --capture-video
```

SAC training with disturbances:

```bash
uv run python cleanrl/sac_atari_stress.py \
  --env-id BreakoutNoFrameskip-v4 \
  --total-timesteps 5000000 \
  --delay 1 \
  --drop-prob 0.1 \
  --seed 1 \
  --capture-video
```

The disturbance-aware SAC script saves the actor under its run directory, typically as `runs/<run_name>/sac_atari.pt`.

## Evaluating saved model results

All three CleanRL evaluation scripts use the same stress parameters:

- `--delay`: action delay in decision steps; one decision step corresponds to four emulator frames after frame skipping.
- `--drop-prob`: probability of repeating the previous observation.
- `--episodes`: number of evaluation episodes.
- `--capture-video`: saves a gameplay video below `videos/`.
- `--csv-out`: appends the summary row to a CSV file.

Example PPO evaluation:

```bash
uv run python ppo_eval_stress.py \
  --model-path "runs/<run_name>/ppo_atari_save_model.pt" \
  --env-id BreakoutNoFrameskip-v4 \
  --episodes 10 \
  --delay 1 \
  --drop-prob 0.1 \
  --capture-video \
  --csv-out ppo_stress_results.csv
```

Example DQN evaluation:

```bash
uv run python dqn_eval_stress.py \
  --model-path "runs/<run_name>/dqn_atari.pt" \
  --env-id SpaceInvadersNoFrameskip-v4 \
  --episodes 10 \
  --delay 4 \
  --drop-prob 0.0 \
  --capture-video \
  --csv-out dqn_stress_results.csv
```

Example SAC evaluation:

```bash
uv run python sac_eval_stress.py \
  --model-path "runs/<run_name>/sac_atari.pt" \
  --env-id SpaceInvadersNoFrameskip-v4 \
  --episodes 10 \
  --delay 1 \
  --drop-prob 0.1 \
  --capture-video \
  --csv-out sac_stress_results.csv
```

To reproduce a stress grid, run the same command repeatedly while changing `--delay` and `--drop-prob`. Use a separate CSV file or remove the old output file before starting a new experiment if you do not want to append to an existing result table.

### Inference

Inference is performed by the evaluation scripts: they load a saved `state_dict`, run the policy without gradient updates, and report episode scores. To run a single result without disturbances, use `--delay 0 --drop-prob 0.0`; to test temporal robustness, change those two flags. The model architecture and environment must match the result used during training.

## Training and evaluating DreamerV3

Run DreamerV3 commands from `r2dreamer_github`. Because the checkpoints from our DreamerV3 run are too large to upload to GitHub, they are hosted on [Google Drive](https://drive.google.com/drive/folders/1FjTwmILnUCqJiV2Okh3q-aMJh3qZdmug?usp=sharing).

### Single training run

```bash
uv run python train.py \
  env=atari100k \
  env.task=atari_breakout \
  model.rep_loss=dreamer \
  model.compile=False \
  seed=0 \
  logdir=./logdir/example_breakout
```

For Space Invaders, use:

```bash
uv run python train.py \
  env=atari100k \
  env.task=atari_space_invaders \
  model.rep_loss=dreamer \
  model.compile=False \
  seed=0 \
  logdir=./logdir/example_space_invaders
```

### Corruption-trained DreamerV3 runs

The committed corruption runner trains four conditions: clean baseline, frame drop 0.1, input delay 1, and combined frame drop plus input delay.

```bash
uv run python runs/breakout_corruption.py
```

To run the same experiment on Space Invaders:

```bash
uv run python runs/breakout_corruption.py \
  --task atari_space_invaders
```

To run only one condition:

```bash
uv run python runs/breakout_corruption.py \
  --task atari_breakout \
  --only baseline
```

The runner writes logs and results below `logdir/<experiment>`. It also creates `summary.md` and `summary.json` containing training time, resource measurements, final evaluation score, and best evaluation score.

### DreamerV3 corruption evaluation

The evaluator reads saved run configurations and results, then evaluates the same trained models across a list of corruption cases. The default `--root` and `--cases` values can be overridden when evaluating the tracked Breakout or Space Invaders logs.

```bash
uv run python runs/eval_corruption.py \
  --root logdir/breakout_corruption \
  --cases path/to/test_cases.txt
```

For the tracked Space Invaders experiment, use:

```bash
uv run python runs/eval_corruption.py \
  --root logdir/spaceinvaders_corruption \
  --cases path/to/test_cases.txt
```

Each line in the cases file should contain both parameters, for example:

```text
frame_drop 0, input_delay 0
frame_drop 0.1, input_delay 0
frame_drop 0.25, input_delay 0
frame_drop 0.5, input_delay 0
frame_drop 0, input_delay 1
frame_drop 0, input_delay 2
frame_drop 0, input_delay 4
```

The evaluator writes:

```text
logdir/<experiment>/eval_test_cases/results.json
logdir/<experiment>/eval_test_cases/results.md
logdir/<experiment>/eval_test_cases/scores_bar.png
```

## TensorBoard and videos

CleanRL training logs:

```bash
cd Code
uv run tensorboard --logdir runs
```

DreamerV3 logs:

```bash
cd r2dreamer_github
uv run tensorboard --logdir logdir
```

Open the printed local address, usually `http://localhost:6006`. CleanRL logs include episodic return, episode length, SPS, learning rate, and algorithm-specific losses. DreamerV3 logs include training/evaluation metrics and reconstruction or imagination videos when those options are enabled.

Evaluation videos from the CleanRL scripts are saved under `Code/videos/`. DreamerV3 videos and charts are stored inside the relevant `logdir/<experiment>/` directory.

## Mapping code to reported results

Use this table as the reproducibility map in the paper. Replace the `Fig./Table ...` placeholders with the final numbering used by the paper.

| Paper item | Reported result | Reproduction path | Output |
|---|---|---|---|
| Fig./Table ... | PPO clean and stress scores | `Code/ppo_eval_stress.py` with a PPO result | `Code/ppo_stress_results.csv` |
| Fig./Table ... | DQN clean and stress scores | `Code/dqn_eval_stress.py` with a DQN result | `Code/dqn_stress_results.csv` |
| Fig./Table ... | SAC clean and stress scores | `Code/sac_eval_stress.py` with a SAC actor result | `Code/sac_stress_results.csv` |
| Fig./Table ... | PPO training curves | `Code/cleanrl/ppo_atari_save_model.py` or `ppo_atari_delay_drop_prob.py` | `Code/runs/<run_name>/events.out.tfevents.*` |
| Fig./Table ... | DQN training curves | `Code/cleanrl/dqn_atari_save_model.py` | `Code/runs/<run_name>/events.out.tfevents.*` |
| Fig./Table ... | SAC training curves | `Code/cleanrl/sac_atari_save_model.py` or `sac_atari_stress.py` | `Code/runs/<run_name>/events.out.tfevents.*` |
| Fig./Table ... | DreamerV3 Breakout corruption results | `r2dreamer_github/runs/breakout_corruption.py` and `runs/eval_corruption.py` | `r2dreamer_github/logdir/breakout_corruption/summary.md` and `eval_test_cases/results.md` |
| Fig./Table ... | DreamerV3 Space Invaders corruption results | `r2dreamer_github/runs/breakout_corruption.py --task atari_space_invaders` and `runs/eval_corruption.py` | `r2dreamer_github/logdir/spaceinvaders_corruption/summary.md` and `eval_test_cases/results.md` |

The repository's tracked `logdir/` summaries and figures are the already-generated artifacts used for the project discussion. Re-running the commands may produce different scores because Atari evaluation is stochastic and depends on seed, package versions, device, and result availability.

The CSV and Markdown result files are summaries, not raw trajectories. For a new run, record the commit hash, seed, environment ID, result path, training disturbance, evaluation disturbance, episode count, and hardware details alongside the generated output.

## Reproducibility checklist

Before reporting a new result, verify:

- The correct Python environment is active: Python 3.8–3.10 for CleanRL or Python 3.11 for DreamerV3.
- The Atari environment ID is exactly `BreakoutNoFrameskip-v4` or `SpaceInvadersNoFrameskip-v4`.
- The result of the architecture matches the evaluator being used.
- The preprocessing and frame-skip wrappers have not been changed.
- `--episodes` is recorded; the committed CleanRL stress summaries use 10 episodes.
- Delay and frame-drop settings are recorded separately for training and evaluation.
- CSV outputs are not accidentally mixing results from different experiments.
- The Git commit, random seed, device, and package lockfile are saved with the experiment.

## License and attribution

The project contains adapted CleanRL and DreamerV3-related code. Check the license files in `Code/` and `r2dreamer_github/` before redistributing modified code or trained artifacts. The project authors are Frank Shan, Daniel Chiu, and Katriel Chiu.

