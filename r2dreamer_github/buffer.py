import pathlib
from collections import deque

import torch
from tensordict import TensorDict
from torchrl.data.replay_buffers import LazyTensorStorage, ReplayBuffer
from torchrl.data.replay_buffers.samplers import SliceSampler


class OnlineQueue:
    """Windows set aside at collection time so training can use them immediately.

    Holds the data itself rather than reading it back from storage, whose layout does not
    keep an env's consecutive steps adjacent.
    """

    def __init__(self, window, max_windows):
        self.window = int(window)
        self._pending = {}
        # Keep at most two training batches; drop the oldest windows if collection
        # outruns training so the queue cannot grow without bound.
        self.queue = deque(maxlen=int(max_windows))

    def push(self, data, coords):
        # env identity is the row position in `data`; coords only says where it landed
        where = {int(env): int(row) for row, env in coords.tolist()}
        for env in range(data.batch_size[0]):
            pending = self._pending.setdefault(env, [])
            pending.append((data[env].clone(), where[env]))
            if len(pending) == self.window:
                steps, rows = zip(*pending)
                self.queue.append((torch.stack(steps), env, torch.tensor(rows)))
                pending.clear()

    def take(self, count):
        """Stacked (data, env, rows) for `count` windows, or None while fewer are ready."""
        if len(self.queue) < count:
            return None
        windows = [self.queue.popleft() for _ in range(count)]
        data, envs, rows = zip(*windows)
        return torch.stack(data), torch.tensor(envs), torch.stack(rows)


class Buffer:
    _CHUNK = 20000  # rows per GPU<->CPU copy when saving/restoring the buffer in a checkpoint

    def __init__(self, config):
        self.device = torch.device(config.device)
        self.storage_device = torch.device(config.storage_device)
        self.batch_size = int(config.batch_size)
        self.batch_length = int(config.batch_length)
        self.num_eps = 0
        self._buffer = ReplayBuffer(
            storage=LazyTensorStorage(max_size=config.max_size, device=self.storage_device, ndim=2),
            sampler=SliceSampler(
                num_slices=self.batch_size, end_key=None, traj_key="episode", truncated_key=None, strict_length=True
            ),
            prefetch=0,
            batch_size=self.batch_size * (self.batch_length + 1),  # +1 for context
        )
        self._online = OnlineQueue(self.batch_length + 1, 2 * self.batch_size) if config.online else None
        self._update_latents = bool(config.update_latents)

    def add_transition(self, data):
        # This is batched data and lifted for storage.
        # (B, ...) -> (B, 1, ...)
        coords = self._buffer.extend(data.unsqueeze(1))
        if self._online is not None:
            self._online.push(data, coords)

    def sample(self, prefer_online=True):
        # Freshly collected windows take precedence for training. Logging can sample
        # regular replay without consuming a window reserved for learning.
        ready = self._online.take(self.batch_size) if prefer_online and self._online is not None else None
        if ready is not None:
            return self._online_batch(ready)
        sample_td, info = self._buffer.sample(return_info=True)
        # The sampler returns a flattened batch of length B*(T+1).
        # (B*(T+1), ...) -> (B, T+1, ...)
        sample_td = sample_td.view(-1, self.batch_length + 1)
        sample_td = self._to_device(sample_td)
        # The initial ones are used only to extract the latent vector
        initial = (sample_td["stoch"][:, 0], sample_td["deter"][:, 0])
        data = sample_td[:, 1:]
        data.set_("action", sample_td["action"][:, :-1].clone())  # action is 1 step back
        index = [ind.view(-1, self.batch_length + 1)[:, 1:] for ind in info["index"]]
        return data, index, initial

    def _to_device(self, sample_td):
        # A stacked TensorDict reports device None, so read it off an entry: the configured
        # storage device is not necessarily where the data actually sits.
        src_dev = sample_td.device or next(iter(sample_td.values())).device
        if src_dev == self.device:
            return sample_td
        if src_dev.type == "cpu" and self.device.type == "cuda":
            return sample_td.pin_memory().to(self.device, non_blocking=True)
        return sample_td.to(self.device, non_blocking=True)

    def _online_batch(self, ready):
        sample_td, envs, rows = ready
        sample_td = self._to_device(sample_td)
        initial = (sample_td["stoch"][:, 0], sample_td["deter"][:, 0])
        data = sample_td[:, 1:]
        data.set_("action", sample_td["action"][:, :-1].clone())
        envs = envs.to(self.device).unsqueeze(-1).expand(-1, self.batch_length)
        return data, [rows[:, 1:].to(self.device), envs], initial

    def update(self, index, stoch, deter):
        # Off means training keeps seeing the latents recorded at collection time.
        if not self._update_latents:
            return
        # Flatten the data
        index = [ind.reshape(-1) for ind in index]
        # (B, T, S, K) -> (B*T, S, K)
        stoch = stoch.reshape(-1, *stoch.shape[2:])
        # (B, T, D) -> (B*T, D)
        deter = deter.reshape(-1, *deter.shape[2:])
        # In storage, the length is the first dimension, and the batch (number of environments) is the second dimension.
        n = index[0].shape[0]
        self._buffer[index[1], index[0]] = TensorDict({"stoch": stoch, "deter": deter}, batch_size=(n,))

    def state_dict(self, rows_path=None):
        """Filled part of the replay storage, for checkpointing.

        torchrl's own ReplayBuffer.state_dict() serializes the whole preallocated storage
        (max_size entries, mostly zeros), so only the rows written so far are saved here.
        The online queue is not saved; it refills from fresh data after resuming.

        With rows_path, the rows are streamed to that file as raw bytes, chunk by chunk, and only their
        layout goes into the returned dict: a full buffer is ~12 GB, and holding a complete copy in RAM
        (or a same-size temporary on the GPU) ran out of memory. Without rows_path, the rows are returned
        in memory (older checkpoint format, still loadable).
        """
        st = self._buffer.storage
        if not st.initialized or len(st) == 0:
            return {"rows": None}
        n = st._len_along_dim0  # storage is (time, env); rows written so far along time
        src = st._storage[:n]
        meta = {"len": len(st), "cursor": int(self._buffer._writer._cursor), "num_eps": self.num_eps}
        if rows_path is not None:
            layout = []
            with open(rows_path, "wb") as f:
                for key, tensor in src.items(include_nested=True, leaves_only=True):
                    layout.append((key, tuple(tensor.shape), tensor.dtype))
                    for i in range(0, n, self._CHUNK):
                        chunk = tensor[i : i + self._CHUNK].to("cpu").contiguous()
                        f.write(chunk.view(torch.uint8).numpy().tobytes())
            return {"rows_file": pathlib.Path(rows_path).name, "rows_layout": layout,
                    "rows_batch_size": tuple(src.batch_size), **meta}
        rows = TensorDict({}, batch_size=src.batch_size, device="cpu")
        for key, tensor in src.items(include_nested=True, leaves_only=True):
            out = torch.empty(tensor.shape, dtype=tensor.dtype, device="cpu")
            for i in range(0, n, self._CHUNK):
                out[i : i + self._CHUNK].copy_(tensor[i : i + self._CHUNK])
            rows.set(key, out)
        return {"rows": rows, **meta}

    def load_state_dict(self, state, ckpt_dir=None):
        st = self._buffer.storage
        if st.initialized and len(st) > 0:
            raise RuntimeError("Can only restore into an empty replay buffer.")
        if "rows_file" in state:
            self._load_rows_file(pathlib.Path(ckpt_dir) / state["rows_file"], state)
        else:
            rows = state["rows"]
            if rows is None:
                return
            # Allocate the storage through the regular write path (same shape/device as during training),
            # then copy the saved rows in.
            self._buffer.extend(rows[0].unsqueeze(1).to(self.storage_device))
            n = rows.shape[0]
            for i in range(0, n, self._CHUNK):  # chunked, so no full-size temporary on the GPU
                j = min(i + self._CHUNK, n)
                st._storage[i:j] = rows[i:j].to(self.storage_device)
        st._len = int(state["len"])
        self._buffer._writer._cursor = int(state["cursor"])
        self.num_eps = state["num_eps"]

    def _load_rows_file(self, path, state):
        """Stream rows written by state_dict(rows_path) back into the storage, one chunk at a time."""
        layout, bs = state["rows_layout"], state["rows_batch_size"]
        n = bs[0]
        with open(path, "rb") as f:
            first = TensorDict({}, batch_size=(1, *bs[1:]))
            pos = f.tell()
            for key, shape, dtype in layout:  # read row 0 of every key to allocate the storage
                nbytes = torch.empty((1, *shape[1:]), dtype=dtype).view(torch.uint8).numel()
                first.set(key, self._read(f, nbytes, dtype, (1, *shape[1:])))
                f.seek(nbytes * (n - 1), 1)
            self._buffer.extend(first[0].unsqueeze(1).to(self.storage_device))
            f.seek(pos)
            st = self._buffer.storage
            for key, shape, dtype in layout:
                row_bytes = torch.empty((1, *shape[1:]), dtype=dtype).view(torch.uint8).numel()
                for i in range(0, n, self._CHUNK):
                    j = min(i + self._CHUNK, n)
                    chunk = self._read(f, row_bytes * (j - i), dtype, (j - i, *shape[1:]))
                    st._storage[key][i:j] = chunk.to(self.storage_device)

    @staticmethod
    def _read(f, nbytes, dtype, shape):
        buf = bytearray(f.read(nbytes))
        if len(buf) != nbytes:
            raise EOFError("replay buffer file is truncated")
        return torch.frombuffer(buf, dtype=torch.uint8).view(dtype).reshape(shape)

    def count(self):
        if self._buffer.storage.shape is None:
            return 0
        return self._buffer.storage.shape.numel()
