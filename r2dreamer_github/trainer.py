import os
import pathlib
import random

import numpy as np
import torch

import tools

# Agent attributes outside state_dict() that must survive a resume.
_AGENT_COUNTERS = ("_slow_value_updates", "_ema_updates", "_nf_tensors", "_nf_skipped", "_nf_streak")


class OnlineTrainer:
    def __init__(self, config, replay_buffer, logger, logdir, train_envs, eval_envs):
        self.replay_buffer = replay_buffer
        self.logger = logger
        self.train_envs = train_envs
        self.eval_envs = eval_envs
        self.steps = int(config.steps)
        self.pretrain = int(config.pretrain)
        self.eval_every = int(config.eval_every)
        self.eval_episode_num = int(config.eval_episode_num)
        self.video_pred_log = bool(config.video_pred_log)
        self.params_hist_log = bool(config.params_hist_log)
        # Training episode videos: 0 = log every finished episode of env 0, N = at most one per N env steps.
        self.train_video_log = bool(config.train_video_log)
        self._should_train_video = tools.Every(config.train_video_every)
        self._train_video_every = float(config.train_video_every)
        self._train_video_due = True
        # Full-sequence posterior reconstruction videos (requires decoder, i.e. rep_loss=dreamer).
        self.recon_video_log = bool(config.recon_video_log)
        # Same training reconstruction videos with an imagination rollout appended (train_recon_imagine):
        # the reconstruction row keeps playing the imagined frames while truth / error rows hold their last frame.
        self.recon_imagine_video_log = bool(config.recon_imagine_video_log)
        self.recon_imagine_steps = int(config.recon_imagine_steps)
        # Draw env corruption markers (dropped frames, input delay) on train/eval episode videos.
        self.video_corruption_overlay = bool(config.video_corruption_overlay)
        # Record train/eval episode videos at the env's native resolution (210x160 for Atari) instead of
        # the agent's downscaled observation. Frames are fetched from env 0 only while recording.
        self.video_native_resolution = bool(config.video_native_resolution)
        # Full checkpoints (agent + optimizer + replay buffer + trainer state) for resuming.
        self._ckpt_path = pathlib.Path(logdir) / "checkpoint.pt"
        self._should_checkpoint = tools.Every(config.checkpoint_every)
        self._resume_state = None
        self._last_saved_step = None
        self._logdir = pathlib.Path(logdir)
        self.resources = None  # tools.ResourceTracker, created when training begins
        self.batch_length = int(config.batch_length)
        batch_steps = int(config.batch_size * config.batch_length)
        # train_ratio is based on data steps rather than environment steps.
        self._updates_needed = tools.Every(batch_steps / config.train_ratio * config.action_repeat)
        self._should_pretrain = tools.Once()
        self._should_log = tools.Every(config.update_log_every)
        self._should_eval = tools.Every(self.eval_every)
        self._action_repeat = config.action_repeat

    def eval(self, agent, train_step):
        """Run evaluation episodes.

        For CPU-based environments (``ParallelEnv``), stepping is executed on
        CPU and observations are moved to GPU asynchronously.  For GPU-resident
        environments (``IsaacLabVecEnv``), no device transfer is needed —
        ``.to()`` is a no-op when source and target devices match.
        """
        print("Evaluating the policy...")
        envs = self.eval_envs
        agent.eval()
        # (B,)
        done = torch.ones(envs.env_num, dtype=torch.bool, device=agent.device)
        once_done = torch.zeros(envs.env_num, dtype=torch.bool, device=agent.device)
        steps = torch.zeros(envs.env_num, dtype=torch.int32, device=agent.device)
        returns = torch.zeros(envs.env_num, dtype=torch.float32, device=agent.device)
        log_metrics = {}
        # cache is only used for video logging / open-loop prediction.
        cache = []
        video_frames = []  # env 0 frames for eval_video (native resolution if enabled)
        agent_state = agent.get_initial_state(envs.env_num)
        # (B, A)
        act = agent_state["prev_action"].clone()
        while not once_done.all():
            steps += ~done * ~once_done
            # Step environments.  Each env backend handles device placement
            # internally (ParallelEnv converts to CPU, IsaacLabVecEnv keeps
            # on GPU).  The .to() calls below are no-ops when the data is
            # already on agent.device.
            # (B, A), (B,)
            trans, step_done = envs.step(act.detach(), done)
            # dict of (B, 1, *)
            trans = trans.to(agent.device, non_blocking=True)
            # (B,)
            done = step_done.to(agent.device)

            # Store transition.
            # We keep the observation and the action that produced it together.
            trans["action"] = act
            if len(cache) < self.batch_length:
                cache.append(trans.clone())
                video_frames.append(self._video_frame(trans, self._native_frame(envs)))
            # (B, A)
            act, agent_state = agent.act(trans, agent_state, eval=True)
            returns += trans["reward"][:, 0] * ~once_done
            for key, value in trans.items():
                if key.startswith("log_"):
                    if key not in log_metrics:
                        log_metrics[key] = torch.zeros_like(returns)
                    log_metrics[key] += value[:, 0] * ~once_done
            once_done |= done
        # dict of (B, T, *)
        cache = torch.stack(cache, dim=1) if len(cache) else None
        self.logger.scalar("episode/eval_score", returns.mean())
        self.logger.scalar("episode/eval_length", steps.to(torch.float32).mean())
        for key, value in log_metrics.items():
            if key == "log_success":
                value = torch.clip(value, max=1.0)  # make sure 1.0 for success episode
            if key == "log_input_delay":
                value = value / steps.clamp(min=1)  # mean delay per step rather than a per-episode sum
            self.logger.scalar(f"episode/eval_{key[4:]}", value.mean())
        if cache is not None and "image" in cache and video_frames:
            if len({tuple(f.shape) for f in video_frames}) > 1:  # native rendering got disabled midway
                video_frames = [self._video_frame(cache[:, t], None) for t in range(cache.shape[1])]
            self.logger.video("eval_video", tools.to_np(torch.stack([f.cpu() for f in video_frames])[None]))
        if self.recon_video_log and cache is not None:
            initial = agent.get_initial_state(1)
            self.logger.video(
                "eval_recon",
                tools.to_np(agent.video_recon(cache[:1], (initial["stoch"], initial["deter"]))),
            )
        if self.video_pred_log and cache is not None:
            initial = agent.get_initial_state(1)
            self.logger.video(
                "eval_open_loop",
                tools.to_np(
                    agent.video_pred(
                        cache[:1],  # give only first batch
                        (initial["stoch"], initial["deter"]),
                    )
                ),
            )
        self.logger.write(train_step)
        agent.train()

    def _native_frame(self, envs):
        """Native-resolution frame of env 0 as a uint8 (H, W, C) CPU tensor, or None if unavailable."""
        if not self.video_native_resolution or not hasattr(envs, "envs"):
            return None
        try:
            frame = envs.envs[0].render()()  # Parallel proxy: call returns a promise
        except Exception as e:
            frame = e
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            print(f"Native-resolution video not available ({frame!r:.80}); using observations instead.")
            self.video_native_resolution = False
            return None
        return torch.from_numpy(np.ascontiguousarray(frame, dtype=np.uint8))

    def _video_frame(self, trans, native):
        """One episode-video frame for env 0, at native resolution if available, with corruption markers."""
        image = native if native is not None else trans["image"][0]
        if self.video_corruption_overlay:
            return tools.corruption_frames(trans, 0, image=image)
        return image

    def _timers(self):
        return {
            "updates_needed": self._updates_needed,
            "should_log": self._should_log,
            "should_eval": self._should_eval,
            "should_train_video": self._should_train_video,
            "should_checkpoint": self._should_checkpoint,
        }

    def save_checkpoint(self, agent, step, update_count):
        """Write a full training checkpoint atomically to <logdir>/checkpoint.pt."""
        print(f"Saving checkpoint at step {step} to {self._ckpt_path} ...")
        rows_path = self._ckpt_path.parent / f"checkpoint_buffer_{int(step)}.bin"
        state = {
            "agent": agent.state_dict(),
            "optimizer": agent._optimizer.state_dict(),
            "scheduler": agent._scheduler.state_dict(),
            "agent_counters": {k: getattr(agent, k) for k in _AGENT_COUNTERS if hasattr(agent, k)},
            # replay rows are streamed to their own file (one per step, so the old checkpoint stays valid
            # until checkpoint.pt is replaced); checkpoint.pt stores only their layout
            "buffer": self.replay_buffer.state_dict(rows_path=rows_path),
            "trainer": {
                "step": int(step),
                "update_count": int(update_count),
                "timers": {k: t._last for k, t in self._timers().items()},
                "pretrain_done": not self._should_pretrain._once,
                "train_video_due": self._train_video_due,
            },
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                "numpy": np.random.get_state(),
                "random": random.getstate(),
            },
        }
        tmp = self._ckpt_path.with_suffix(".pt.tmp")
        torch.save(state, tmp)
        os.replace(tmp, self._ckpt_path)  # never leave a half-written checkpoint behind
        # checkpoint.pt now points at this step's buffer file; older buffer files are no longer referenced
        for old in self._ckpt_path.parent.glob("checkpoint_buffer_*.bin"):
            if old.name != rows_path.name:
                old.unlink()
        self._last_saved_step = int(step)
        print("Checkpoint saved.")

    def load_checkpoint(self, agent, state, ckpt_dir=None):
        """Restore everything saved by save_checkpoint(); training continues from the saved step."""
        # load_state_dict copies in place, which keeps the _frozen_* modules sharing memory with the originals.
        agent.load_state_dict(state["agent"])
        agent._optimizer.load_state_dict(state["optimizer"])
        agent._scheduler.load_state_dict(state["scheduler"])
        for k, v in state["agent_counters"].items():
            setattr(agent, k, v)
        self.replay_buffer.load_state_dict(state["buffer"], ckpt_dir=ckpt_dir)
        tr = state["trainer"]
        for k, t in self._timers().items():
            t._last = tr["timers"][k]
        if tr["pretrain_done"]:
            self._should_pretrain()
        self._train_video_due = tr["train_video_due"]
        rng = state["rng"]
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])
        self._resume_state = tr
        print(f"Resumed from step {tr['step']} ({tr['update_count']} updates, {self.replay_buffer.count()} transitions in replay).")

    def begin(self, agent):
        """Main online training loop.

        For CPU-based environments the loop overlaps CPU stepping and GPU
        model execution via pinned-memory async H2D transfers.  For
        GPU-resident environments (IsaacLab) no transfer is needed —
        ``.to()`` is a no-op when the data is already on the target device.
        """
        envs = self.train_envs
        self.resources = tools.ResourceTracker(agent.device)
        if (self.recon_video_log or self.recon_imagine_video_log) and getattr(agent, "rep_loss", None) != "dreamer":
            print(f"Reconstruction videos require rep_loss=dreamer (got {agent.rep_loss}); disabling them.")
            self.recon_video_log = False
            self.recon_imagine_video_log = False
        video_cache = []
        step = self.replay_buffer.count() * self._action_repeat
        update_count = 0
        if self._resume_state is not None:
            step = self._resume_state["step"]
            update_count = self._resume_state["update_count"]
        else:
            self._should_checkpoint(step)  # start the interval now, so the first save is checkpoint_every steps in
        # (B,)
        done = torch.ones(envs.env_num, dtype=torch.bool, device=agent.device)
        returns = torch.zeros(envs.env_num, dtype=torch.float32, device=agent.device)
        lengths = torch.zeros(envs.env_num, dtype=torch.int32, device=agent.device)
        log_sums = {}  # per-env episode sums of log_* keys (e.g. frame drops, input delay)
        episode_ids = torch.arange(
            envs.env_num, dtype=torch.int32, device=agent.device
        )  # Kept constant so short episodes (< batch_length) remain sampable; RSSM resets via is_first.
        train_metrics = tools.MetricAccumulator()
        agent_state = agent.get_initial_state(envs.env_num)
        # (B, A)
        act = agent_state["prev_action"].clone()
        try:
            while step < self.steps:
                # Evaluation
                if self._should_eval(step) and self.eval_episode_num > 0 and self.eval_envs is not None:
                    with self.resources.timed("eval"):
                        self.eval(agent, step)
                # Save metrics
                if done.any():
                    for i, d in enumerate(done):
                        if d and lengths[i] > 0:
                            if i == 0 and len(video_cache) > 0:
                                if self.train_video_log and self._train_video_due:
                                    if len({tuple(f.shape) for f in video_cache}) > 1:
                                        video_cache = [f for f in video_cache if f.shape == video_cache[-1].shape]
                                    video = torch.stack([f.cpu() for f in video_cache], axis=0)
                                    self.logger.video("train_video", tools.to_np(video[None]))
                                    self._train_video_due = self._train_video_every <= 0
                                video_cache = []
                            self.logger.scalar("episode/score", returns[i])
                            self.logger.scalar("episode/length", lengths[i])
                            for key, total in log_sums.items():
                                value = total[i] / lengths[i] if key == "log_input_delay" else total[i]
                                self.logger.scalar(f"episode/{key[4:]}", value)
                                total[i] = 0
                            self.logger.write(step + i)  # to show all values on tensorboard
                            returns[i] = lengths[i] = 0
                step += int((~done).sum()) * self._action_repeat  # step is based on env side
                if self._train_video_every > 0 and self._should_train_video(step):
                    self._train_video_due = True
                lengths += ~done

                # Step environments.  Each env backend handles device placement
                # internally (ParallelEnv converts to CPU, IsaacLabVecEnv keeps
                # on GPU).  The .to() calls below are no-ops when the data is
                # already on agent.device.
                # (B, A), (B,)
                trans, step_done = envs.step(act.detach(), done)
                # dict of (B, 1, *)
                trans = trans.to(agent.device, non_blocking=True)
                # (B,)
                done = step_done.to(agent.device)

                # Policy inference on GPU.
                # "agent_state" is reset by the agent based on the "is_first" flag in trans.
                # (B, A)
                act, agent_state = agent.act(trans.clone(), agent_state, eval=False)

                # Store transition.
                # We keep the observation and the action that produced it together.
                # Mask actions after an episode has ended.
                trans["action"] = act * ~done.unsqueeze(-1)
                trans["stoch"] = agent_state["stoch"]
                trans["deter"] = agent_state["deter"]
                trans["episode"] = episode_ids  # Don't lift dim
                if self.train_video_log and "image" in trans:
                    video_cache.append(self._video_frame(trans, self._native_frame(envs)))
                for key in trans.keys():
                    if key.startswith("log_"):
                        log_sums.setdefault(key, torch.zeros_like(returns))
                        log_sums[key] += trans[key][:, 0] * ~done
                self.replay_buffer.add_transition(trans.detach())
                returns += trans["reward"][:, 0]
                # Update models after enough data has accumulated
                if step // (envs.env_num * self._action_repeat) > self.batch_length + 1:
                    if self._should_pretrain():
                        update_num = self.pretrain
                    else:
                        update_num = self._updates_needed(step)
                    for _ in range(update_num):
                        train_metrics.add(agent.update(self.replay_buffer))
                    update_count += update_num
                    # Log training metrics
                    if self._should_log(step):
                        for name, value in train_metrics.mean().items():
                            self.logger.scalar(f"train/{name}", value)
                        self.logger.scalar("train/opt/updates", update_count)
                        for name, value in self.resources.snapshot().items():
                            self.logger.scalar(name, value)
                        if self.video_pred_log:
                            data, _, initial = self.replay_buffer.sample(prefer_online=False)
                            self.logger.video("open_loop", tools.to_np(agent.video_pred(data, initial)))
                        if self.recon_video_log or self.recon_imagine_video_log:
                            data, _, initial = self.replay_buffer.sample(prefer_online=False)
                            imagine = self.recon_imagine_steps if self.recon_imagine_video_log else 0
                            video = tools.to_np(agent.video_recon(data, initial, imagine=imagine))
                            if self.recon_video_log:
                                self.logger.video("train_recon", video[:, : video.shape[1] - imagine])
                            if self.recon_imagine_video_log:
                                T = video.shape[1] - imagine
                                captions = [("Reconstruction", (255, 40, 40))] * T + [("Imagination", (40, 255, 40))] * imagine
                                self.logger.video("train_recon_imagine", video, captions=captions)
                        if self.params_hist_log:
                            for name, param in agent._named_params.items():
                                self.logger.histogram(name, tools.to_np(param))
                        self.logger.write(step, fps=True)
                # Periodic full checkpoint (after this step's updates so state is consistent).
                if self._should_checkpoint(step):
                    with self.resources.timed("checkpoint"):
                        self.save_checkpoint(agent, step, update_count)
        except KeyboardInterrupt:
            print("Interrupted; saving checkpoint before exiting.")
            self.save_checkpoint(agent, step, update_count)
            raise
        # Final checkpoint so the run can later be extended with a larger env.steps.
        if self._last_saved_step != step:
            with self.resources.timed("checkpoint"):
                self.save_checkpoint(agent, step, update_count)
        self._write_resources(step, update_count)

    def _write_resources(self, step, update_count):
        """Final time / memory summary to <logdir>/resources.json (and the console)."""
        import json

        summary = {"step": int(step), "updates": int(update_count), **self.resources.snapshot()}
        if self._resume_state is not None:
            summary["resumed_from_step"] = int(self._resume_state["step"])  # times cover this process only
        with (self._logdir / "resources.json").open("w") as f:
            json.dump(summary, f, indent=2)
        print("Resources:", json.dumps(summary))
