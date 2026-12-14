"""Evaluate trained models under a list of corruption settings (frame drops / input delay).

Each model is the final agent of a run (<root>/<run>/latest.pt, written at the end of training), rebuilt
from that run's saved Hydra config. Evaluation follows the training-time protocol (trainer.eval): N
parallel environments, one episode each, greedy actions (policy mode), the run's own env settings with
only env.corruption replaced. Environment seeds are the same for every model, so within a test case all
models face the same episode starts and the same corruption random streams (until their actions differ).

Test cases file: one case per line, e.g. "frame_drop 0.25, input_delay 0"; blank lines are ignored.

Usage (from the repo root):
    python runs/eval_corruption.py --root logdir/breakout_corruption --cases ../test_cases.txt
Outputs in <root>/<out>/: results.json (every episode), results.md (score tables), eval.log.
"""

import argparse
import json
import pathlib
import re
import sys
import time

import torch
from omegaconf import OmegaConf

REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from dreamer import Dreamer  # noqa: E402
from envs import make_env, parallel  # noqa: E402

DEFAULT_RUNS = ["baseline", "frame_drop_0.1", "input_delay_1", "frame_drop_0.1_input_delay_1"]


def parse_cases(path):
    cases = []
    for line in pathlib.Path(path).read_text().splitlines():
        if not line.strip():
            continue
        fd = re.search(r"frame_drop\s*([0-9.]+)", line)
        dl = re.search(r"input_delay\s*([0-9]+)", line)
        if not fd or not dl:
            raise ValueError(f"cannot parse test case: {line!r}")
        cases.append({"frame_drop_prob": float(fd.group(1)), "input_delay": int(dl.group(1))})
    return cases


def case_name(case):
    return f"fd{case['frame_drop_prob']:g}_d{case['input_delay']}"


def make_eval_envs(env_cfg, case, episodes, autofire=False, first_idx=0):
    cfg = env_cfg.copy()
    cfg.autofire = autofire
    cfg.corruption.frame_drop_prob = case["frame_drop_prob"]
    cfg.corruption.input_delay = case["input_delay"]
    cfg.corruption.input_delay_jitter = 0
    cfg.corruption.eval = True

    def constructor(idx):
        return lambda: make_env(cfg, first_idx + idx, is_eval=True)

    return parallel.ParallelEnv(constructor, episodes, cfg.device)


def load_run_config(run_dir):
    """The run's Hydra config with all interpolations (${device}, ${model.deter}, ...) resolved."""
    cfg = OmegaConf.load(run_dir / ".hydra" / "config.yaml")
    return OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))


def load_agent(run_dir, envs, device):
    cfg = load_run_config(run_dir)
    cfg.model.compile = False
    cfg.model.device = device
    agent = Dreamer(cfg.model, envs.observation_space, envs.action_space).to(device)
    state = torch.load(run_dir / "latest.pt", map_location=device, weights_only=False)
    agent.load_state_dict(state["agent_state_dict"])  # in-place copy keeps the _frozen_* modules in sync
    agent.eval()
    return agent


@torch.no_grad()
def evaluate(agent, envs, epsilon=0.0, seed=0):
    """One episode per env, greedy actions; same loop as OnlineTrainer.eval without the video logging.

    epsilon > 0: each step, with that probability, a uniformly random action replaces the greedy one
    (CleanRL's DQN evaluation uses epsilon 0.01).
    """
    gen = torch.Generator(device=agent.device).manual_seed(seed)
    n = envs.env_num
    dev = agent.device
    done = torch.ones(n, dtype=torch.bool, device=dev)
    once_done = torch.zeros(n, dtype=torch.bool, device=dev)
    steps = torch.zeros(n, dtype=torch.int32, device=dev)
    returns = torch.zeros(n, dtype=torch.float32, device=dev)
    logs = {}
    state = agent.get_initial_state(n)
    act = state["prev_action"].clone()
    while not once_done.all():
        steps += ~done * ~once_done
        trans, step_done = envs.step(act.detach(), done)
        trans = trans.to(dev, non_blocking=True)
        done = step_done.to(dev)
        act, state = agent.act(trans, state, eval=True)
        if epsilon > 0:
            explore = torch.rand(n, device=dev, generator=gen) < epsilon
            rand = torch.randint(act.shape[-1], (n,), device=dev, generator=gen)
            rand = torch.nn.functional.one_hot(rand, act.shape[-1]).to(act.dtype)
            act = torch.where(explore[:, None], rand, act)
            state["prev_action"] = act  # the world model is told the action that was actually taken
        returns += trans["reward"][:, 0] * ~once_done
        for key, value in trans.items():
            if key.startswith("log_"):
                logs.setdefault(key, torch.zeros_like(returns))
                logs[key] += value[:, 0] * ~once_done
        once_done |= done
    out = {"scores": returns.tolist(), "lengths": steps.tolist()}
    if "log_frame_dropped" in logs:
        out["frames_dropped"] = logs["log_frame_dropped"].tolist()
    if "log_input_delay" in logs:
        out["mean_delay"] = (logs["log_input_delay"] / steps.clamp(min=1)).tolist()
    return out


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def write_tables(results, runs, cases, out_dir):
    lines = []
    header = "| case | " + " | ".join(runs) + " |"
    sep = "|" + "---|" * (len(runs) + 1)
    lines += ["### Mean score (± std. error over episodes)", "", header, sep]
    for case in cases:
        cn = case_name(case)
        cells = []
        for run in runs:
            r = results.get(cn, {}).get(run)
            if r is None:
                cells.append("-")
                continue
            s = r["scores"]
            m = mean(s)
            se = (sum((x - m) ** 2 for x in s) / max(1, len(s) - 1)) ** 0.5 / len(s) ** 0.5
            cells.append(f"{m:.1f} ± {se:.1f}")
        label = f"frame_drop {case['frame_drop_prob']:g}, input_delay {case['input_delay']}"
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "### Episodes that hit the time limit (stalled) / mean episode length", "", header, sep]
    for case in cases:
        cn = case_name(case)
        cells = []
        for run in runs:
            r = results.get(cn, {}).get(run)
            if r is None:
                cells.append("-")
                continue
            stalled = sum(length >= r["time_limit_steps"] for length in r["lengths"])
            cells.append(f"{stalled}/{len(r['lengths'])} / {mean(r['lengths']):.0f}")
        label = f"frame_drop {case['frame_drop_prob']:g}, input_delay {case['input_delay']}"
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="logdir/breakout_corruption")
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--cases", default=str(REPO.parent / "test_cases.txt"))
    parser.add_argument("--episodes", type=int, default=10, help="episodes per case")
    parser.add_argument("--chunk", type=int, default=0, help="max parallel envs (0: all episodes at once)")
    parser.add_argument("--out", default="eval_test_cases")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--cleanrl",
        action="store_true",
        help="CleanRL-style evaluation: auto-FIRE at reset and after each lost life, epsilon 0.01",
    )
    args = parser.parse_args()

    root = (REPO / args.root).resolve()
    out_dir = root / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = parse_cases(args.cases)
    results_path = out_dir / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    env_cfg = load_run_config(root / args.runs[0]).env
    env_cfg.device = args.device
    t_all = time.time()
    for case in cases:
        cn = case_name(case)
        todo = [run for run in args.runs if run not in results.get(cn, {})]
        if not todo:
            print(f"[{cn}] already done, skipping.", flush=True)
            continue
        chunk = args.chunk or args.episodes
        parts = {run: [] for run in todo}
        for first in range(0, args.episodes, chunk):
            n = min(chunk, args.episodes - first)
            envs = make_eval_envs(env_cfg, case, n, autofire=args.cleanrl, first_idx=first)
            for run in todo:
                agent = load_agent(root / run, envs, args.device)
                t0 = time.time()
                r = evaluate(agent, envs, epsilon=0.01 if args.cleanrl else 0.0, seed=first)
                r["eval_min"] = (time.time() - t0) / 60
                parts[run].append(r)
                print(f"[{cn}] {run}: episodes {first}-{first + n - 1} score {mean(r['scores']):.1f}, "
                      f"{r['eval_min']:.1f} min", flush=True)
                del agent
                torch.cuda.empty_cache()
            for env in envs.envs:  # ParallelEnv has no close(); shut down each worker process
                try:
                    env.close()
                except Exception:
                    pass
        for run in todo:
            r = {}
            for part in parts[run]:
                for key, value in part.items():
                    r[key] = r.get(key, 0) + value if key == "eval_min" else r.get(key, []) + value
            r["time_limit_steps"] = int(env_cfg.time_limit // env_cfg.action_repeat)
            results.setdefault(cn, {})[run] = r
            results_path.write_text(json.dumps(results, indent=1))  # save after every model: safe to re-run
            extra = ""
            if "frames_dropped" in r:
                extra += f", dropped {sum(r['frames_dropped']) / sum(r['lengths']):.3f} of frames"
            if "mean_delay" in r:
                extra += f", mean delay {mean(r['mean_delay']):.2f}"
            stalled = sum(length >= r["time_limit_steps"] for length in r["lengths"])
            print(
                f"[{cn}] {run}: score {mean(r['scores']):.1f} over {len(r['scores'])} episodes, "
                f"stalled {stalled}, mean length {mean(r['lengths']):.0f}, {r['eval_min']:.1f} min{extra}",
                flush=True,
            )
    print(f"Total evaluation time: {(time.time() - t_all) / 60:.1f} min", flush=True)
    write_tables(results, args.runs, cases, out_dir)


if __name__ == "__main__":
    main()
