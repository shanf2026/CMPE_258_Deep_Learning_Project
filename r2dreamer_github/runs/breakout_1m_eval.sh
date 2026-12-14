#!/usr/bin/env bash
# After frame_drop_0.1_1m finishes: evaluate the 1M/2M Breakout models on test_cases.txt and plot the bar chart.
set -euo pipefail
ROOT=logdir/breakout_1m
RUNS="baseline_1m frame_drop_0.1_1m input_delay_1_1m baseline_2m"
until [ -f $ROOT/frame_drop_0.1_1m/resources.json ]; do
    grep -q Traceback $ROOT/frame_drop_0.1_1m.stdout.log 2>/dev/null && { echo "training failed"; exit 1; }
    sleep 60
done
echo "[$(date +%H:%M)] evaluating $RUNS"
.venv/Scripts/python.exe runs/eval_corruption.py --root $ROOT --runs $RUNS
.venv/Scripts/python.exe runs/plot_eval_bars.py --root $ROOT --runs $RUNS --title "Breakout 1M / 2M"
echo "[$(date +%H:%M)] eval done"
