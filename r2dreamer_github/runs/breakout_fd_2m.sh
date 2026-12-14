#!/usr/bin/env bash
# Copy the finished frame_drop_0.1_1m run to frame_drop_0.1_2m (original left untouched) and train it to 8M frames.
set -euo pipefail
ROOT=logdir/breakout_1m
if [ ! -d $ROOT/frame_drop_0.1_2m ]; then
    echo "[$(date +%H:%M)] seeding frame_drop_0.1_2m from a copy of frame_drop_0.1_1m"
    cp -r $ROOT/frame_drop_0.1_1m $ROOT/frame_drop_0.1_2m.tmp
    rm -f $ROOT/frame_drop_0.1_2m.tmp/resources.json   # otherwise the runner treats it as finished
    rm -rf $ROOT/frame_drop_0.1_2m.tmp/.hydra           # rewritten with the new env.steps on start
    mv $ROOT/frame_drop_0.1_2m.tmp $ROOT/frame_drop_0.1_2m
fi
echo "[$(date +%H:%M)] training frame_drop_0.1_2m"
.venv/Scripts/python.exe runs/breakout_corruption.py --only frame_drop_0.1_2m --root $ROOT
echo "[$(date +%H:%M)] frame_drop_0.1_2m done"
