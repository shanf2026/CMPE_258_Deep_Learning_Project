#!/usr/bin/env bash
# Finish baseline_1m (4M frames), back it up, then continue it to 2M agent steps (8M frames) as baseline_2m.
# Run from the repo root. Safe to re-run: finished steps are skipped and runs resume from their checkpoints.
set -euo pipefail
ROOT=logdir/breakout_1m
PY=.venv/Scripts/python.exe

echo "[$(date +%H:%M)] finishing baseline_1m"
$PY runs/breakout_corruption.py --only baseline_1m --root $ROOT

if [ ! -d $ROOT/baseline_1m_backup ]; then
    echo "[$(date +%H:%M)] backing up baseline_1m -> baseline_1m_backup"
    cp -r $ROOT/baseline_1m $ROOT/baseline_1m_backup.tmp
    mv $ROOT/baseline_1m_backup.tmp $ROOT/baseline_1m_backup
fi

if [ ! -d $ROOT/baseline_2m ]; then
    echo "[$(date +%H:%M)] seeding baseline_2m from the finished baseline_1m"
    cp -r $ROOT/baseline_1m $ROOT/baseline_2m.tmp
    rm -f $ROOT/baseline_2m.tmp/resources.json   # otherwise the runner treats it as finished
    rm -rf $ROOT/baseline_2m.tmp/.hydra           # rewritten with the new env.steps on start
    mv $ROOT/baseline_2m.tmp $ROOT/baseline_2m
fi

echo "[$(date +%H:%M)] training baseline_2m"
$PY runs/breakout_corruption.py --only baseline_2m --root $ROOT
echo "[$(date +%H:%M)] all done"
