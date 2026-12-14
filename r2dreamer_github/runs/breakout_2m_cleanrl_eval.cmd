@echo off
rem 100-episode CleanRL-style eval of the 2M corruption models (added to eval_cleanrl_100ep), then the 2M chart.
cd /d D:\SJSU\CMPE_258\Project\claude_workspace2\r2dreamer
.venv\Scripts\python.exe runs\eval_corruption.py --root logdir/breakout_1m --out eval_cleanrl_100ep --episodes 100 --chunk 50 --cleanrl --runs baseline_2m frame_drop_0.1_2m input_delay_1_2m frame_drop_0.1_input_delay_1_2m >> logdir\breakout_1m\eval_2m_cleanrl.log 2>&1
.venv\Scripts\python.exe runs\plot_eval_bars.py --root logdir/breakout_1m --out eval_cleanrl_100ep --runs baseline_2m frame_drop_0.1_2m input_delay_1_2m frame_drop_0.1_input_delay_1_2m --name scores_bar_2m_corruption --title "Breakout 2M" --episodes-desc "episodes, CleanRL-style: auto-FIRE after each lost life, epsilon 0.01" >> logdir\breakout_1m\eval_2m_cleanrl.log 2>&1
echo EVAL_CHAIN_DONE >> logdir\breakout_1m\eval_2m_cleanrl.log
