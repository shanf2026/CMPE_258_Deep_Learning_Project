#!/usr/bin/env bash
# After the 50-episode eval finishes: redraw its chart (frame-drop model 2nd, input-delay 3rd), then copy the
# finished baseline_2m run to baseline_3m (baseline_2m itself is left untouched) and train it to 12M frames.
set -euo pipefail
ROOT=logdir/breakout_1m
PY=.venv/Scripts/python.exe
while powershell -NoProfile -Command "if (Get-CimInstance Win32_Process | Where-Object { \$_.CommandLine -match 'eval_corruption.py' -and \$_.Name -eq 'python.exe' }) { exit 0 } else { exit 1 }"; do
    sleep 60
done
sleep 30  # let the background job's own plot step finish
echo "[$(date +%H:%M)] eval finished; redrawing chart"
$PY runs/plot_eval_bars.py --root $ROOT --out eval_50ep --runs baseline_1m frame_drop_0.1_1m input_delay_1_1m baseline_2m --title "Breakout 1M / 2M"

if [ ! -d $ROOT/baseline_3m ]; then
    echo "[$(date +%H:%M)] seeding baseline_3m from a copy of baseline_2m"
    cp -r $ROOT/baseline_2m $ROOT/baseline_3m.tmp
    rm -f $ROOT/baseline_3m.tmp/resources.json   # otherwise the runner treats it as finished
    rm -rf $ROOT/baseline_3m.tmp/.hydra           # rewritten with the new env.steps on start
    mv $ROOT/baseline_3m.tmp $ROOT/baseline_3m
fi
echo "[$(date +%H:%M)] training baseline_3m"
$PY runs/breakout_corruption.py --only baseline_3m --root $ROOT
echo "[$(date +%H:%M)] baseline_3m done"
