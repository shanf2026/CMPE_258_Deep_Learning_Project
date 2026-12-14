#!/usr/bin/env bash
# Copy the finished input_delay_1_1m run to input_delay_1_2m (original left untouched) and train it to 8M frames.
set -euo pipefail
ROOT=logdir/breakout_1m
if [ ! -d $ROOT/input_delay_1_2m ]; then
    echo "[$(date +%H:%M)] seeding input_delay_1_2m from a copy of input_delay_1_1m"
    cp -r $ROOT/input_delay_1_1m $ROOT/input_delay_1_2m.tmp
    rm -f $ROOT/input_delay_1_2m.tmp/resources.json   # otherwise the runner treats it as finished
    rm -rf $ROOT/input_delay_1_2m.tmp/.hydra           # rewritten with the new env.steps on start
    mv $ROOT/input_delay_1_2m.tmp $ROOT/input_delay_1_2m
fi
echo "[$(date +%H:%M)] training input_delay_1_2m"
.venv/Scripts/python.exe runs/breakout_corruption.py --only input_delay_1_2m --root $ROOT
echo "[$(date +%H:%M)] input_delay_1_2m done"
