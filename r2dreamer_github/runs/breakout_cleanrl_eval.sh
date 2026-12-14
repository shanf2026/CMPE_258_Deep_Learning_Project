#!/usr/bin/env bash
# After frame_drop_0.1_input_delay_1_1m finishes: 100-episode CleanRL-style evaluation (auto-FIRE after each
# lost life, epsilon 0.01) of the 1M corruption runs and the 1M-4M baselines, then bar charts.
set -euo pipefail
ROOT=logdir/breakout_1m
OUT=eval_cleanrl_100ep
CORR="baseline_1m frame_drop_0.1_1m input_delay_1_1m frame_drop_0.1_input_delay_1_1m"
SCALE="baseline_1m baseline_2m baseline_3m baseline_4m"
until [ -f $ROOT/frame_drop_0.1_input_delay_1_1m/resources.json ]; do
    grep -q Traceback $ROOT/combined_resume.log 2>/dev/null && { echo "training failed"; exit 1; }
    sleep 60
done
echo "[$(date +%H:%M)] training done; evaluating"
.venv/Scripts/python.exe runs/eval_corruption.py --root $ROOT --out $OUT --episodes 100 --chunk 50 --cleanrl \
    --runs baseline_1m frame_drop_0.1_1m input_delay_1_1m frame_drop_0.1_input_delay_1_1m baseline_2m baseline_3m baseline_4m
DESC="episodes, CleanRL-style: auto-FIRE after each lost life, ε = 0.01"
.venv/Scripts/python.exe runs/plot_eval_bars.py --root $ROOT --out $OUT --runs $CORR --name scores_bar_1m_corruption \
    --title "Breakout 1M" --episodes-desc "$DESC"
.venv/Scripts/python.exe runs/plot_eval_bars.py --root $ROOT --out $OUT --runs $SCALE --name scores_bar_baselines \
    --title "Breakout baselines" --episodes-desc "$DESC"
echo "[$(date +%H:%M)] eval done"
