@echo off
rem After breakout_combined_case_eval.cmd finishes (both write results.json, so they must not overlap): evaluate the
rem 3M and 4M baselines on the added case (frame_drop 0.1 + input_delay 1), then redraw the 1M-4M baseline chart.
cd /d D:\SJSU\CMPE_258\Project\claude_workspace2\r2dreamer
:wait
findstr /c:"EVAL_CHAIN_DONE" logdir\breakout_1m\eval_combined_case.log >nul 2>&1 || (timeout /t 30 /nobreak >nul & goto wait)
.venv\Scripts\python.exe runs\eval_corruption.py --root logdir/breakout_1m --out eval_cleanrl_100ep --episodes 100 --chunk 50 --cleanrl --runs baseline_3m baseline_4m >> logdir\breakout_1m\eval_combined_case_3m4m.log 2>&1
.venv\Scripts\python.exe runs\plot_eval_bars.py --root logdir/breakout_1m --out eval_cleanrl_100ep --runs baseline_1m baseline_2m baseline_3m baseline_4m --name scores_bar_baselines --title "Breakout baselines" --episodes-desc "episodes, CleanRL-style: auto-FIRE after each lost life, epsilon 0.01" >> logdir\breakout_1m\eval_combined_case_3m4m.log 2>&1
echo EVAL_CHAIN_DONE >> logdir\breakout_1m\eval_combined_case_3m4m.log
