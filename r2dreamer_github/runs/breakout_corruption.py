"""Atari 100k (Breakout by default, any game via --task) with the original Dreamer under env corruptions, with time / VRAM / RAM tracking.

Runs the configurations below one after another (so timings are not skewed by sharing the GPU).
Evaluation uses the same corruption setting as training (env.corruption.eval=True).

Usage (from the repo root):
    python runs/breakout_corruption.py                 # all runs
    python runs/breakout_corruption.py --only baseline # a subset
    python runs/breakout_corruption.py --steps 2000    # quick dry run (separate root dir)
    python runs/breakout_corruption.py --task atari_space_invaders --only baseline
        # other games: default output root is logdir/<game, underscores removed>_corruption

Re-running the script skips finished runs and resumes unfinished ones from their checkpoint.
Outputs per run in <root>/<name>/ (train.py logdir, plus monitor.csv); summary.{md,json} in <root>/.
"""

import argparse
import csv
import json
import pathlib
import subprocess
import sys
import threading
import time

import psutil

REPO = pathlib.Path(__file__).resolve().parent.parent

RUNS = {
    "baseline": [],
    "frame_drop_0.1": ["env.corruption.frame_drop_prob=0.1"],
    "input_delay_1": ["env.corruption.input_delay=1"],
    "frame_drop_0.1_input_delay_1": ["env.corruption.frame_drop_prob=0.1", "env.corruption.input_delay=1"],
    # baseline again, with train_recon_imagine videos (reconstruction + appended imagination rollout)
    "baseline_imagine": ["trainer.recon_imagine_video_log=True"],
    # 1M agent steps (4M frames), train_ratio 64, sparser eval/checkpoint/video logging (run with --root logdir/breakout_1m)
    "baseline_1m": [
        "env.steps=4e6",
        "env.train_ratio=64",
        "trainer.eval_every=2.5e5",
        "trainer.checkpoint_every=2.5e5",
        "trainer.train_video_every=2.5e5",
        "trainer.update_log_every=2e4",
        "trainer.recon_imagine_video_log=True",
    ],
}
# baseline_1m continued for 1M more agent steps (8M frames total); its folder is seeded with a copy of the
# finished baseline_1m run (checkpoint + logs), so it resumes from 4M frames
# 1M agent steps with 1-step input delay (same settings as baseline_1m otherwise)
RUNS["input_delay_1_1m"] = [*RUNS["baseline_1m"], "env.corruption.input_delay=1"]
# 1M agent steps with 10% frame drops (same settings as baseline_1m otherwise)
RUNS["frame_drop_0.1_1m"] = [*RUNS["baseline_1m"], "env.corruption.frame_drop_prob=0.1"]
# 1M agent steps with both 10% frame drops and 1-step input delay (same settings as baseline_1m otherwise)
RUNS["frame_drop_0.1_input_delay_1_1m"] = [*RUNS["baseline_1m"], "env.corruption.frame_drop_prob=0.1", "env.corruption.input_delay=1"]
RUNS["baseline_2m"] =[o if not o.startswith("env.steps=") else "env.steps=8e6" for o in RUNS["baseline_1m"]]
# baseline_2m continued for 1M more agent steps (12M frames total); folder seeded with a copy of the finished
# baseline_2m run, which is left untouched
RUNS["baseline_3m"] = [o if not o.startswith("env.steps=") else "env.steps=1.2e7" for o in RUNS["baseline_1m"]]
# baseline_3m continued for 1M more agent steps (16M frames total); seeded with a copy of baseline_3m (left untouched)
RUNS["baseline_4m"] = [o if not o.startswith("env.steps=") else "env.steps=1.6e7" for o in RUNS["baseline_1m"]]
RUNS["frame_drop_0.1_2m"] = [o if not o.startswith("env.steps=") else "env.steps=8e6" for o in RUNS["frame_drop_0.1_1m"]]
RUNS["input_delay_1_2m"] = [o if not o.startswith("env.steps=") else "env.steps=8e6" for o in RUNS["input_delay_1_1m"]]
RUNS["frame_drop_0.1_input_delay_1_2m"] = [o if not o.startswith("env.steps=") else "env.steps=8e6" for o in RUNS["frame_drop_0.1_input_delay_1_1m"]]

COMMON = [
    "env=atari100k",
    "model.rep_loss=dreamer",  # original Dreamer (decoder / reconstruction loss)
    "model.compile=False",  # torch.compile needs Triton, typically unavailable on Windows
    "seed=0",
    "env.corruption.eval=True",
    "env.eval_episode_num=10",
    "trainer.eval_every=5e4",
    "trainer.checkpoint_every=5e4",
    "trainer.video_save=True",
    "trainer.train_video_every=2.5e4",
    "trainer.recon_video_log=True",
]


def gpu_stats():
    """(memory.used MiB, utilization %) for GPU 0 from nvidia-smi, or (None, None)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        used, util = (float(x) for x in out.split(","))
        return used, util
    except Exception:
        return None, None


def tree_rss_gb(proc):
    total = 0
    try:
        procs = [proc, *proc.children(recursive=True)]
    except psutil.NoSuchProcess:
        return 0.0
    for p in procs:
        try:
            total += p.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total / 1e9


class Monitor(threading.Thread):
    def __init__(self, pid, csv_path, interval):
        super().__init__(daemon=True)
        self.proc = psutil.Process(pid)
        self.csv_path = csv_path
        self.interval = interval
        self.stop_event = threading.Event()
        self.samples = []

    def run(self):
        t0 = time.time()
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if f.tell() == 0:
                writer.writerow(["elapsed_s", "ram_gb", "gpu_used_mib", "gpu_util_pct"])
            while not self.stop_event.wait(self.interval):
                ram = tree_rss_gb(self.proc)
                used, util = gpu_stats()
                row = [round(time.time() - t0, 1), round(ram, 3), used, util]
                self.samples.append(row)
                writer.writerow(row)
                f.flush()


def read_eval(logdir):
    path = logdir / "metrics.jsonl"
    evals, train = [], []
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            if "episode/eval_score" in rec:
                evals.append((rec["step"], rec["episode/eval_score"]))
            if "episode/score" in rec:
                train.append(rec["episode/score"])
    return evals, train


def run_one(name, overrides, root, steps, interval, task):
    logdir = root / name
    if (logdir / "resources.json").exists():
        print(f"[{name}] already finished, skipping.")
        return
    resume = (logdir / "checkpoint.pt").exists()
    # run-specific overrides replace COMMON entries with the same key (Hydra rejects duplicate keys)
    merged = dict(o.split("=", 1) for o in [*COMMON, f"env.task={task}", *overrides])
    cmd = [sys.executable, "train.py", *(f"{k}={v}" for k, v in merged.items()), f"logdir={logdir.as_posix()}"]
    if steps:
        cmd.append(f"env.steps={steps}")
    if resume:
        cmd.append("resume=True")
    idle_gpu, _ = gpu_stats()
    print(f"[{name}] {'resuming' if resume else 'starting'}: {' '.join(cmd[1:])}", flush=True)
    root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(root / f"{name}.stdout.log", "a") as out:
        proc = subprocess.Popen(cmd, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
        logdir.mkdir(parents=True, exist_ok=True)
        mon = Monitor(proc.pid, logdir / "monitor.csv", interval)
        mon.start()
        code = proc.wait()
        mon.stop_event.set()
        mon.join()
    wall = time.time() - t0
    runner = {
        "exit_code": code,
        "wall_min_this_session": wall / 60,
        "idle_gpu_used_mib": idle_gpu,
        "peak_ram_gb_sampled": max((s[1] for s in mon.samples), default=None),
        "mean_ram_gb_sampled": (sum(s[1] for s in mon.samples) / len(mon.samples)) if mon.samples else None,
        "peak_gpu_used_mib": max((s[2] for s in mon.samples if s[2] is not None), default=None),
        "mean_gpu_util_pct": (
            sum(s[3] for s in mon.samples if s[3] is not None) / max(1, sum(s[3] is not None for s in mon.samples))
        ),
    }
    with open(logdir / "runner.json", "a") as f:
        f.write(json.dumps(runner) + "\n")
    print(f"[{name}] exited with {code} after {wall / 60:.1f} min", flush=True)
    if code != 0:
        raise SystemExit(f"[{name}] failed (exit {code}); see {root / f'{name}.stdout.log'}. Re-run to resume.")


def summarize(root, names):
    rows = []
    for name in names:
        logdir = root / name
        if not (logdir / "resources.json").exists():
            continue
        res = json.loads((logdir / "resources.json").read_text())
        sessions = [json.loads(line) for line in (logdir / "runner.json").read_text().splitlines()]
        evals, train = read_eval(logdir)
        idle = sessions[0]["idle_gpu_used_mib"]
        peak_gpu = max(s["peak_gpu_used_mib"] or 0 for s in sessions)
        rows.append({
            "run": name,
            "sessions": len(sessions),
            "wall_min": sum(s["wall_min_this_session"] for s in sessions),
            "train_min": res["time/train_min"],
            "eval_min": res["time/eval_min"],
            "checkpoint_min": res["time/checkpoint_min"],
            "vram_peak_reserved_gb": res.get("sys/vram_peak_reserved_gb"),
            "vram_peak_alloc_gb": res.get("sys/vram_peak_alloc_gb"),
            "gpu_used_over_idle_gb": (peak_gpu - idle) / 1024 if idle is not None else None,
            "ram_peak_gb": max(s["peak_ram_gb_sampled"] or 0 for s in sessions),
            "ram_mean_gb": sessions[-1]["mean_ram_gb_sampled"],
            "gpu_util_mean_pct": sessions[-1]["mean_gpu_util_pct"],
            "final_eval_score": evals[-1][1] if evals else None,
            "final_eval_step": evals[-1][0] if evals else None,
            "best_eval_score": max((e[1] for e in evals), default=None),
            "last10_train_score": (sum(train[-10:]) / len(train[-10:])) if train else None,
            "evals": evals,
        })
    (root / "summary.json").write_text(json.dumps(rows, indent=2))
    fmt = lambda v, p=2: "-" if v is None else (f"{v:.{p}f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = [
        "| run | wall (min) | train (min) | eval (min) | ckpt (min) | VRAM peak reserved (GB) | GPU used over idle, peak (GB) "
        "| RAM peak (GB) | RAM mean (GB) | GPU util mean (%) | final eval score | best eval | last-10 train score |",
        "|" + "---|" * 13,
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {fmt(r['wall_min'], 1)} | {fmt(r['train_min'], 1)} | {fmt(r['eval_min'], 1)} "
            f"| {fmt(r['checkpoint_min'], 1)} | {fmt(r['vram_peak_reserved_gb'])} | {fmt(r['gpu_used_over_idle_gb'])} "
            f"| {fmt(r['ram_peak_gb'])} | {fmt(r['ram_mean_gb'])} | {fmt(r['gpu_util_mean_pct'], 0)} "
            f"| {fmt(r['final_eval_score'], 1)} | {fmt(r['best_eval_score'], 1)} | {fmt(r['last10_train_score'], 1)} |"
        )
    (root / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="atari_breakout", help="env.task, e.g. atari_space_invaders")
    parser.add_argument("--only", nargs="*", choices=list(RUNS), help="subset of runs")
    parser.add_argument("--steps", type=int, default=0, help="override env.steps (dry runs)")
    parser.add_argument("--root", default=None, help="output root (default logdir/<game>_corruption)")
    parser.add_argument("--interval", type=float, default=5.0, help="monitor sampling interval (s)")
    args = parser.parse_args()
    game = args.task.removeprefix("atari_").replace("_", "")
    default_root = f"logdir/{game}_corruption" + (f"_dry{args.steps}" if args.steps else "")
    root = (REPO / (args.root or default_root)).resolve()
    names = args.only or list(RUNS)
    for name in names:
        run_one(name, RUNS[name], root, args.steps, args.interval, args.task)
    summarize(root, list(RUNS))  # table covers every finished run in root, not just this invocation's


if __name__ == "__main__":
    main()
