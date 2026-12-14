import collections

import gymnasium as gym
import numpy as np
import torch

import tools


class TimeLimit(gym.Wrapper):
    def __init__(self, env, duration):
        super().__init__(env)
        self._duration = duration
        self._step = None

    def step(self, action):
        assert self._step is not None, "Must reset environment."
        obs, reward, done, info = self.env.step(action)
        self._step += 1
        if self._step >= self._duration:
            done = True
            if "discount" not in info:
                info["discount"] = np.array(1.0).astype(np.float32)
            self._step = None
            # keep is_terminal as it is
            obs["is_last"] = True
        return obs, reward, done, info

    def reset(self):
        self._step = 0
        return self.env.reset()


class NormalizeActions(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self._mask = np.logical_and(np.isfinite(env.action_space.low), np.isfinite(env.action_space.high))
        self._low = np.where(self._mask, env.action_space.low, -1)
        self._high = np.where(self._mask, env.action_space.high, 1)
        low = np.where(self._mask, -np.ones_like(self._low), self._low)
        high = np.where(self._mask, np.ones_like(self._low), self._high)
        self.action_space = gym.spaces.Box(low, high, dtype=np.float32)

    def step(self, action):
        original = (action + 1) / 2 * (self._high - self._low) + self._low
        original = np.where(self._mask, original, action)
        return self.env.step(original)


class OneHotAction(gym.Wrapper):
    def __init__(self, env):
        assert isinstance(env.action_space, gym.spaces.Discrete)
        super().__init__(env)
        self._random = np.random.RandomState()
        shape = (self.env.action_space.n,)
        space = gym.spaces.Box(low=0, high=1, shape=shape, dtype=np.float32)
        space.discrete = True
        self.action_space = space

    def step(self, action):
        index = np.argmax(action).astype(int)
        reference = np.zeros_like(action)
        reference[index] = 1
        if not np.allclose(reference, action):
            raise ValueError(f"Invalid one-hot action:\n{action}")
        return self.env.step(index)

    def reset(self):
        return self.env.reset()

    def _sample_action(self):
        actions = self.env.action_space.n
        index = self._random.randint(0, actions)
        reference = np.zeros(actions, dtype=np.float32)
        reference[index] = 1.0
        return reference


class MultiOneHotAction(gym.Wrapper):
    def __init__(self, env, device):
        assert isinstance(env.action_space, gym.spaces.MultiDiscrete)
        super().__init__(env)
        self.index_low = torch.tensor(self.action_space.low, device=device)
        space = gym.spaces.Box(low=0, high=1, shape=self.env.action_space.nvec, dtype=np.float32)
        space.multi_discrete = True
        self.action_space = space

    def step(self, action1, action2, done):
        action1 = self.convert(action1)
        action2 = self.convert(action2)
        return self.env.step(action1, action2, done)

    def convert(self, action):
        now = 0
        indexes = []
        for dim in self.action_space.shape:
            index = torch.argmax(action[:, now : now + dim], dim=-1, keepdim=True)
            indexes.append(index)
            now += dim
        return torch.cat(indexes, dim=-1) + self.index_low


class RewardObs(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        spaces = self.env.observation_space.spaces
        if "obs_reward" not in spaces:
            spaces["obs_reward"] = gym.spaces.Box(-np.inf, np.inf, shape=(1,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        if "obs_reward" not in obs:
            obs["obs_reward"] = np.array([reward], dtype=np.float32)
        return obs, reward, done, info

    def reset(self):
        obs = self.env.reset()
        if "obs_reward" not in obs:
            obs["obs_reward"] = np.array([0.0], dtype=np.float32)
        return obs


class Dtype(gym.Wrapper):
    def step(self, action):
        obs, rew, done, info = self.env.step(action)
        return tools.convert(obs), np.float32(rew), done, info

    def reset(self):
        return tools.convert(self.env.reset())


class InputDelay(gym.Wrapper):
    """Input lag: the action executed at each step is the one the agent issued `d` steps earlier.

    `d` is drawn uniformly from {min_delay, ..., max_delay} every step (one agent step = action_repeat
    frames), so min_delay == max_delay gives a fixed delay and min < max gives jitter. With jitter, a
    shrinking delay can repeat an action and a growing one can skip actions, as with real network lag.
    Until enough actions exist after a reset, a no-op (index 0 for discrete actions, zeros otherwise)
    is executed. The delay used for each step is exposed as obs["log_input_delay"].
    """

    def __init__(self, env, min_delay, max_delay, seed=None):
        super().__init__(env)
        assert 0 <= int(min_delay) <= int(max_delay), (min_delay, max_delay)
        self._min = int(min_delay)
        self._max = int(max_delay)
        self._rng = np.random.default_rng(seed)
        self._history = collections.deque(maxlen=self._max + 1)
        space = self.env.action_space
        self._noop = np.zeros(space.shape, dtype=np.float32)
        if getattr(space, "discrete", False):
            self._noop[0] = 1.0  # index 0 is NOOP in ALE/Crafter/MemoryMaze action sets
        spaces = dict(self.env.observation_space.spaces)
        spaces["log_input_delay"] = gym.spaces.Box(0, np.inf, (), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    def step(self, action):
        self._history.append(np.asarray(action))
        delay = int(self._rng.integers(self._min, self._max + 1))
        obs, reward, done, info = self.env.step(self._history[-1 - delay])
        obs["log_input_delay"] = np.float32(delay)
        return obs, reward, done, info

    def reset(self):
        self._history.clear()
        self._history.extend([self._noop] * (self._max + 1))
        obs = self.env.reset()
        obs["log_input_delay"] = np.float32(0.0)
        return obs


class FrameDrop(gym.Wrapper):
    """Random frame drops: with probability `prob` per step the new image never arrives.

    mode="repeat" re-delivers the last frame that did arrive (a frozen stream; consecutive drops keep
    the same frame), mode="black" delivers an all-zero frame. Only the observation is corrupted; the
    game itself, rewards and episode ends are unaffected. The first frame after reset is never dropped.
    Whether each step's frame was dropped is exposed as obs["log_frame_dropped"].
    """

    def __init__(self, env, prob, mode="repeat", key="image", seed=None):
        super().__init__(env)
        assert 0.0 <= float(prob) <= 1.0, prob
        assert mode in ("repeat", "black"), mode
        self._prob = float(prob)
        self._mode = mode
        self._key = key
        self._rng = np.random.default_rng(seed)
        self._last = None
        self._dropped = False
        self._last_render = None  # native-resolution frame matching the last delivered observation
        self._can_render = True
        spaces = dict(self.env.observation_space.spaces)
        spaces["log_frame_dropped"] = gym.spaces.Box(0, 1, (), dtype=np.float32)
        self.observation_space = gym.spaces.Dict(spaces)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        dropped = self._rng.random() < self._prob
        if dropped:
            obs[self._key] = self._last.copy() if self._mode == "repeat" else np.zeros_like(obs[self._key])
        else:
            self._last = np.array(obs[self._key], copy=True)
            self._last_render = self._render_inner()
        self._dropped = dropped
        obs["log_frame_dropped"] = np.float32(dropped)
        return obs, reward, done, info

    def reset(self):
        obs = self.env.reset()
        self._last = np.array(obs[self._key], copy=True)
        self._last_render = self._render_inner()
        self._dropped = False
        obs["log_frame_dropped"] = np.float32(0.0)
        return obs

    def _render_inner(self):
        if not self._can_render:
            return None
        try:
            frame = self.env.render()
        except Exception:
            frame = None
        if not isinstance(frame, np.ndarray):
            self._can_render = False
            return None
        return frame.copy()

    def render(self):
        if not self._dropped:
            return self.env.render()
        if self._mode == "black" or self._last_render is None:
            return np.zeros_like(self.env.render())
        return self._last_render.copy()
