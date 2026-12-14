import contextlib
import io
import json
import os
import pathlib
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import init as nn_init
from torch.utils.tensorboard import SummaryWriter


class Tee(io.TextIOBase):
    """A text stream that duplicates writes to multiple underlying streams.

    This is used to mirror stdout/stderr to a log file while keeping the
    original console output unchanged.
    """

    def __init__(self, *streams):
        super().__init__()
        # Filter out None and keep a stable order.
        self._streams = [s for s in streams if s is not None]

    def write(self, s):
        # io.TextIOBase requires returning number of characters written.
        # Some streams may return None; we still return len(s).
        for stream in self._streams:
            stream.write(s)
        return len(s)

    def flush(self):
        for stream in self._streams:
            stream.flush()

    def isatty(self):
        # Preserve tty detection for progress bars etc.
        return any(hasattr(stream, "isatty") and stream.isatty() for stream in self._streams)

    def fileno(self):
        # Some libraries, including Isaac Sim's faulthandler setup, require a
        # real file descriptor from sys.stdout/sys.stderr.
        for stream in self._streams:
            if hasattr(stream, "fileno"):
                try:
                    return stream.fileno()
                except io.UnsupportedOperation:
                    continue
        raise io.UnsupportedOperation("fileno")


class ConsoleLogHandle:
    def __init__(self, stdout, stderr, stdout_tee, stderr_tee, file):
        self._stdout = stdout
        self._stderr = stderr
        self._stdout_tee = stdout_tee
        self._stderr_tee = stderr_tee
        self._file = file
        self._closed = False

    def close(self):
        if self._closed:
            return

        import sys

        if sys.stdout is self._stdout_tee:
            sys.stdout = self._stdout
        if sys.stderr is self._stderr_tee:
            sys.stderr = self._stderr
        self._file.close()
        self._closed = True


def setup_console_log(logdir, filename="console.log"):
    """Mirror stdout/stderr to a file under logdir.

    After calling this, anything written to stdout/stderr (print, tracebacks,
    etc.) will be visible both in the terminal and in the log file.

    Returns
    -------
    file handle
        The opened file handle so that the caller can manage its lifetime.
    """
    import sys

    # Line-buffered text file for timely flushing.
    path = logdir / filename
    f = path.open("a", buffering=1)
    stdout = sys.stdout
    stderr = sys.stderr
    stdout_tee = Tee(stdout, f)
    stderr_tee = Tee(stderr, f)
    sys.stdout = stdout_tee
    sys.stderr = stderr_tee
    return ConsoleLogHandle(stdout, stderr, stdout_tee, stderr_tee, f)


def to_np(x):
    return x.detach().cpu().numpy()


def to_f32(x):
    return x.to(dtype=torch.float32)


def to_i32(x):
    return x.to(dtype=torch.int32)


def weight_init_(m, fan_type="in"):
    # RMSNorm: initialize scale to 1.
    if isinstance(m, nn.RMSNorm):
        with torch.no_grad():
            m.weight.fill_(1.0)
        return

    weight = getattr(m, "weight", None)
    if weight is None:
        return

    if weight.numel() == 0:
        return

    # This is a torch private API, but widely used and stable.
    in_num, out_num = nn_init._calculate_fan_in_and_fan_out(weight)

    with torch.no_grad():
        fan = {"avg": (in_num + out_num) / 2, "in": in_num, "out": out_num}[fan_type]
        std = 1.1368 * np.sqrt(1 / fan)
        nn.init.trunc_normal_(weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
        # set bias always 0
        bias = getattr(m, "bias", None)
        if bias is not None:
            bias.fill_(0.0)


class MetricAccumulator:
    """Interval mean of an update's metrics, accumulated on the device.

    Reading the values on the host each step would force a GPU->CPU sync per metric, so
    they stay packed as tensors and only `mean()` syncs. Non-tensor entries keep their
    latest value; min/max entries become the mean of the per-batch min/max, not the
    interval extremum.
    """

    def __init__(self):
        self._keys: tuple[str, ...] | None = None
        self._sum: torch.Tensor | None = None
        self._latest: dict[str, float] = {}
        self._count = 0

    def add(self, metrics):
        tensors = {k: v for k, v in metrics.items() if isinstance(v, torch.Tensor)}
        self._latest = {k: v for k, v in metrics.items() if not isinstance(v, torch.Tensor)}
        keys = tuple(sorted(tensors))
        if keys != self._keys:
            # first call, or the metric set changed: start a fresh interval rather than
            # silently averaging over a different set of keys
            self._keys = keys
            self._sum = None
            self._count = 0
        packed = torch.stack([tensors[k].detach().reshape(()).float() for k in keys])
        self._sum = packed if self._sum is None else self._sum + packed
        self._count += 1

    def mean(self):
        """Interval means, then reset. Empty dict if nothing was accumulated."""
        if self._sum is None or self._count == 0:
            return dict(self._latest)
        values = (self._sum / self._count).tolist()  # the one sync
        out = dict(zip(self._keys, values))
        out.update(self._latest)
        self._sum = None
        self._count = 0
        return out


class CudaBenchmark:
    def __init__(self, comment):
        self._comment = comment

    def __enter__(self):
        self._st = torch.cuda.Event(enable_timing=True)
        self._nd = torch.cuda.Event(enable_timing=True)
        self._st.record()

    def __exit__(self, *args):
        self._nd.record()
        torch.cuda.synchronize()
        print(self._comment, self._st.elapsed_time(self._nd) / 1000)


def overlay_corruption(image, dropped=None, delay=None):
    """Mark env corruptions on video frames (never on the agent's observations).

    image: uint8 tensor (..., H, W, C). dropped / delay: tensors with the same leading dims
    (a trailing singleton dim is fine) or None. Dropped frames get a red border; the input delay
    of the step is drawn as that many yellow ticks along the bottom-left edge.
    """
    image = image.clone()
    lead = image.shape[:-3]
    H, W, C = image.shape[-3:]
    flat = image.reshape(-1, H, W, C)
    s = max(1, round(W / 64))  # marker size: 1px border / 2px ticks at 64px, scaled up for native frames
    red = torch.tensor([255, 0, 0] if C == 3 else [255] * C, dtype=image.dtype, device=image.device)
    yellow = torch.tensor([255, 255, 0] if C == 3 else [255] * C, dtype=image.dtype, device=image.device)
    if dropped is not None:
        m = dropped.to(image.device).reshape(lead).reshape(-1) > 0.5
        flat[m, :s, :] = red
        flat[m, -s:, :] = red
        flat[m, :, :s] = red
        flat[m, :, -s:] = red
    if delay is not None:
        d = delay.to(image.device).reshape(lead).reshape(-1)
        ticks = min(int(d.max().item()) if d.numel() else 0, (W - 2 * s) // (3 * s))
        for k in range(ticks):
            m = d > k
            x = 2 * s + 3 * s * k
            flat[m, H - 4 * s : H - 2 * s, x : x + 2 * s] = yellow
    return flat.reshape(*lead, H, W, C)


def corruption_frames(td, index=slice(None), image=None):
    """Image frames from a transition TensorDict, annotated with any corruption flags it carries.

    `image` optionally replaces td["image"][index] (e.g. native-resolution frames of the same steps).
    """
    image = td["image"][index] if image is None else image
    keys = td.keys()
    dropped = td["log_frame_dropped"][index] if "log_frame_dropped" in keys else None
    delay = td["log_input_delay"][index] if "log_input_delay" in keys else None
    if dropped is None and delay is None:
        return image
    return overlay_corruption(image, dropped, delay)


class ResourceTracker:
    """Wall-clock split (train / eval / checkpoint) and memory usage of this run.

    RAM is the resident set size of this process plus its children (the env worker processes).
    VRAM is what PyTorch allocates/reserves in this process (CUDA context overhead not included;
    on Windows nvidia-smi cannot report per-process usage).
    """

    def __init__(self, device):
        import psutil

        self._psutil = psutil
        self._proc = psutil.Process()
        self._cuda = torch.device(device).type == "cuda"
        self.start = time.time()
        self.seconds = {"eval": 0.0, "checkpoint": 0.0}
        self.peak_ram = 0.0

    @contextlib.contextmanager
    def timed(self, kind):
        t0 = time.time()
        try:
            yield
        finally:
            self.seconds[kind] += time.time() - t0

    def ram_gb(self):
        total = 0
        for p in [self._proc, *self._proc.children(recursive=True)]:
            try:
                total += p.memory_info().rss
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                pass
        gb = total / 1e9
        self.peak_ram = max(self.peak_ram, gb)
        return gb

    def snapshot(self):
        wall = time.time() - self.start
        out = {
            "time/wall_min": wall / 60,
            "time/train_min": (wall - self.seconds["eval"] - self.seconds["checkpoint"]) / 60,
            "time/eval_min": self.seconds["eval"] / 60,
            "time/checkpoint_min": self.seconds["checkpoint"] / 60,
            "sys/ram_gb": self.ram_gb(),
            "sys/ram_peak_sampled_gb": self.peak_ram,
        }
        if self._cuda:
            out.update({
                "sys/vram_alloc_gb": torch.cuda.memory_allocated() / 1e9,
                "sys/vram_reserved_gb": torch.cuda.memory_reserved() / 1e9,
                "sys/vram_peak_alloc_gb": torch.cuda.max_memory_allocated() / 1e9,
                "sys/vram_peak_reserved_gb": torch.cuda.max_memory_reserved() / 1e9,
            })
        return out


_CAPTION_CACHE = {}


def _caption_font(size):
    from PIL import ImageFont

    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:
        return ImageFont.load_default()


def add_caption_strip(frames, captions):
    """Append a black strip with a large centered label below each (T, H, W, 3) uint8 frame.

    `captions` is one (text, (r, g, b)) per frame; each distinct label is rendered once.
    """
    from PIL import Image, ImageDraw

    T, H, W, C = frames.shape
    strip_h = max(16, H // 8)
    strip_h += strip_h % 2  # keep even dimensions for the video codec
    strips = {}
    for text, color in set((t, tuple(c)) for t, c in captions):
        key = (text, color, W, strip_h, C)
        if key not in _CAPTION_CACHE:
            img = Image.new("RGB", (W, strip_h), (0, 0, 0))
            draw = ImageDraw.Draw(img)
            size = int(strip_h * 0.8)
            font = _caption_font(size)
            while size > 8:  # shrink until it fits the width
                box = draw.textbbox((0, 0), text, font=font)
                if box[2] - box[0] <= 0.95 * W:
                    break
                size = int(size * 0.9)
                font = _caption_font(size)
            box = draw.textbbox((0, 0), text, font=font)
            xy = ((W - (box[2] - box[0])) / 2 - box[0], (strip_h - (box[3] - box[1])) / 2 - box[1])
            draw.text(xy, text, fill=color, font=font)
            arr = np.asarray(img, dtype=np.uint8)
            _CAPTION_CACHE[key] = arr if C == 3 else arr.mean(-1, keepdims=True).astype(np.uint8)
        strips[(text, color)] = _CAPTION_CACHE[key]
    below = np.stack([strips[(t, tuple(c))] for t, c in captions])
    return np.concatenate([frames, below], axis=1)


class Logger:
    def __init__(self, logdir, filename="metrics.jsonl", video_save=False, video_fps=16, purge_step=None):
        self._logdir = logdir
        self._filename = filename
        if purge_step is not None:
            # Resuming: drop metrics logged after the checkpoint so steps are not duplicated.
            self._truncate_metrics(int(purge_step))
        # When enabled, every logged video is also written to <logdir>/videos/<name>/<step>.mp4
        self._video_save = video_save
        self._video_fps = int(video_fps)
        # purge_step hides TensorBoard events at or after that step from earlier runs in this logdir.
        self._writer = SummaryWriter(log_dir=str(logdir), max_queue=1000, purge_step=purge_step)
        self._last_step = None
        self._last_time = None
        self._scalars = {}
        self._images = {}
        self._videos = {}
        self._captions = {}
        self._histograms = {}

    def scalar(self, name, value):
        self._scalars[name] = float(value)

    def image(self, name, value):
        self._images[name] = np.array(value)

    def video(self, name, value, captions=None):
        """Queue a (B, T, H, W, C) video. `captions` optionally gives one (text, (r, g, b)) per time step,
        drawn as a large label in a strip below the frames (in both TensorBoard and the saved mp4)."""
        self._videos[name] = np.array(value)
        if captions is not None:
            assert len(captions) == self._videos[name].shape[1], "need one caption per time step"
            self._captions[name] = list(captions)

    def histogram(self, name, value):
        self._histograms[name] = np.array(value)

    def write(self, step, fps=False):
        scalars = list(self._scalars.items())
        if fps:
            scalars.append(("fps/fps", self._compute_fps(step)))
        print(f"[{step}]", " / ".join(f"{k} {v:.1f}" for k, v in scalars))
        with (self._logdir / self._filename).open("a") as f:
            f.write(json.dumps({"step": step, **dict(scalars)}) + "\n")
        for name, value in scalars:
            if "/" not in name:
                self._writer.add_scalar("scalars/" + name, value, step)
            else:
                self._writer.add_scalar(name, value, step)
        for name, value in self._images.items():
            self._writer.add_image(name, value, step)
        for name, value in self._videos.items():
            name = name if isinstance(name, str) else name.decode("utf-8")
            if np.issubdtype(value.dtype, np.floating):
                value = np.clip(255 * value, 0, 255).astype(np.uint8)
            B, T, H, W, C = value.shape
            captions = self._captions.get(name)
            if self._video_save:
                # (B, T, H, W, C) -> (T, H, B*W, C): batch entries side by side
                self._save_video_file(
                    name, value.transpose(1, 2, 0, 3, 4).reshape((T, H, B * W, C)), step, W, captions
                )
            if captions is not None:
                tiled = add_caption_strip(value.transpose(1, 2, 0, 3, 4).reshape((T, H, B * W, C)), captions)
                H = tiled.shape[1]
                value = tiled.reshape(T, H, B, W, C).transpose(2, 0, 1, 3, 4)
            value = value.transpose(1, 4, 2, 0, 3).reshape((1, T, C, H, B * W))
            self._writer.add_video(name, value, step, self._video_fps)
        for name, value in self._histograms.items():
            self._writer.add_histogram(name, value, step)

        self._writer.flush()
        self._scalars = {}
        self._images = {}
        self._videos = {}
        self._captions = {}

    def _truncate_metrics(self, purge_step):
        path = pathlib.Path(self._logdir) / self._filename
        if not path.exists():
            return
        lines = path.read_text().splitlines(keepends=True)
        kept = [line for line in lines if line.strip() and json.loads(line).get("step", 0) < purge_step]
        path.write_text("".join(kept))

    def _save_video_file(self, name, frames, step, frame_width, captions=None):
        """Write (T, H, W, C) uint8 frames to <logdir>/videos/<name>/<step>.mp4."""
        import imageio

        path = pathlib.Path(self._logdir) / "videos" / name.replace("/", "_")
        path.mkdir(parents=True, exist_ok=True)
        # Upscale small frames (e.g. 64x64 -> 256x256) so they are watchable; native 210x160 Atari stays as is.
        scale = max(1, 256 // max(int(frame_width), 1))
        if scale > 1:
            frames = frames.repeat(scale, axis=1).repeat(scale, axis=2)
        if frames.shape[-1] == 1:
            frames = frames.repeat(3, axis=-1)
        if captions is not None:
            frames = add_caption_strip(frames, captions)
        try:
            imageio.mimwrite(path / f"{int(step):08d}.mp4", frames, fps=self._video_fps, macro_block_size=2)
        except Exception as e:  # never crash training because of a video
            print(f"Failed to save video {name} at step {step}: {e}")

    def _compute_fps(self, step):
        if self._last_step is None:
            self._last_time = time.time()
            self._last_step = step
            return 0
        steps = step - self._last_step
        duration = time.time() - self._last_time
        self._last_time += duration
        self._last_step = step
        return steps / duration

    def log_hydra_config(self, config, name="config", step=0, log_hparams=False, hparams_run_name="."):
        """
        Log a Hydra/OmegaConf config to TensorBoard:
          - as YAML text under "{name}/yaml"
          - as flattened hparams to the HParams plugin
        """
        # 1) Log YAML to Text plugin
        yaml_str = None
        try:
            from omegaconf import (
                OmegaConf,  # local import to avoid hard dependency at module import
            )

            yaml_str = OmegaConf.to_yaml(config, resolve=True)
        except ImportError:
            # Fallback to string representation
            yaml_str = str(config)
        self._writer.add_text(f"{name}/yaml", f"```yaml\n{yaml_str}\n```", step)

        # 2) Log flattened hparams to HParams plugin
        flat = {}
        container = None
        try:
            from omegaconf import OmegaConf  # local import again

            container = OmegaConf.to_container(config, resolve=True)
        except Exception:
            container = None

        if log_hparams and container is not None:

            def _flatten(prefix, obj):
                if isinstance(obj, dict):
                    for k, v in obj.items():
                        _flatten(f"{prefix}.{k}" if prefix else k, v)
                elif isinstance(obj, (list, tuple)):
                    flat[prefix] = str(obj)
                elif isinstance(obj, (int, float, bool, str)) or obj is None:
                    flat[prefix] = obj if obj is not None else "null"
                else:
                    flat[prefix] = str(obj)

            _flatten("", container)
            # add_hparams requires a non-empty metrics dict
            with contextlib.suppress(TypeError):
                # Avoid creating a timestamped subdirectory by specifying run_name (PyTorch >= 1.14)
                self._writer.add_hparams(flat, {"_": 0}, run_name=hparams_run_name)


def convert(value, precision=32):
    if isinstance(value, dict):
        return {key: convert(val) for key, val in value.items()}
    value = np.array(value)
    if np.issubdtype(value.dtype, np.floating):
        dtype = {16: np.float16, 32: np.float32, 64: np.float64}[precision]
    elif np.issubdtype(value.dtype, np.signedinteger):
        dtype = {16: np.int16, 32: np.int32, 64: np.int64}[precision]
    elif np.issubdtype(value.dtype, np.uint8):
        dtype = np.uint8
    elif np.issubdtype(value.dtype, bool):
        dtype = bool
    else:
        raise NotImplementedError(value.dtype)
    return value.astype(dtype)


class Every:
    def __init__(self, every):
        self._every = every
        self._last = None

    def __call__(self, step):
        if not self._every:
            return 0
        if self._last is None:
            self._last = step
            return 1
        count = int((step - self._last) / self._every)
        self._last += self._every * count
        return count


class Once:
    def __init__(self):
        self._once = True

    def __call__(self):
        if self._once:
            self._once = False
            return True
        return False


def tensorstats(tensor, prefix):
    return {
        f"{prefix}_mean": torch.mean(tensor),
        f"{prefix}_std": torch.std(tensor),
        f"{prefix}_min": torch.min(tensor),
        f"{prefix}_max": torch.max(tensor),
    }


def set_seed_everywhere(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def enable_deterministic_run():
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def recursively_collect_optim_state_dict(obj, path="", optimizers_state_dicts=None, visited=None):
    if optimizers_state_dicts is None:
        optimizers_state_dicts = {}
    if visited is None:
        visited = set()
    # avoid cyclic reference
    if id(obj) in visited:
        return optimizers_state_dicts
    visited.add(id(obj))
    attrs = obj.__dict__
    if isinstance(obj, torch.nn.Module):
        attrs.update({k: attr for k, attr in obj.named_modules() if "." not in k and obj != attr})
    for name, attr in attrs.items():
        new_path = path + "." + name if path else name
        if isinstance(attr, torch.optim.Optimizer):
            optimizers_state_dicts[new_path] = attr.state_dict()
        elif hasattr(attr, "__dict__"):
            optimizers_state_dicts.update(
                recursively_collect_optim_state_dict(attr, new_path, optimizers_state_dicts, visited)
            )
    return optimizers_state_dicts


def recursively_load_optim_state_dict(obj, optimizers_state_dicts):
    for path, state_dict in optimizers_state_dicts.items():
        keys = path.split(".")
        obj_now = obj
        for key in keys:
            obj_now = getattr(obj_now, key)
        obj_now.load_state_dict(state_dict)


def build_module_tree(module: nn.Module, module_name: str = "") -> dict:
    """Recursively traverse the given nn.Module and build a dictionary with."""
    # 1) Count direct parameters in this module
    direct_param_count = 0
    param_details = {}
    for pname, p in module.named_parameters(recurse=False):
        nump = p.numel()
        param_details[pname] = nump
        direct_param_count += nump

    # 2) Recursively process child modules
    children_info = {}
    for cname, child in module.named_children():
        children_info[cname] = build_module_tree(child, cname)

    # 3) Calculate total parameter count for this module (including all children)
    total = direct_param_count + sum(child["total"] for child in children_info.values())

    return {
        "name": module_name,
        "params": param_details,
        "children": children_info,
        "total": total,
    }


def print_module_tree(info: dict, parent_path: str = "", indent: int = 0):
    """
    Print the module tree built by build_module_tree() in a hierarchical format:
    "(total_parameter_count) (path_to_module_or_param)"
    The function sorts parameters and submodules in descending order of total size.
    """
    # Construct the current path
    name = info["name"]
    if not parent_path:
        full_path = name  # top level
    else:
        if name:  # submodule name is not empty
            full_path = f"{parent_path}/{name}"
        else:
            full_path = parent_path

    # Print total parameter count for the current module
    line = f"{info['total']:11,d} {full_path}"
    print(" " * indent + line)

    # Create a combined list of param_nodes (parameters) and child_nodes (submodules)
    param_nodes = []
    for param_name, count in info["params"].items():
        param_nodes.append({
            "name": param_name,
            "params": {},
            "children": {},
            "total": count,
        })

    child_nodes = list(info["children"].values())

    # Sort by 'total' in descending order
    combined = param_nodes + child_nodes
    combined.sort(key=lambda x: x["total"], reverse=True)

    # Recursively print all children
    for child_info in combined:
        print_module_tree(child_info, full_path, indent + 2)


def compute_rms(tensors):
    """Compute the root mean square (RMS) of a list of tensors."""
    flattened = torch.cat([t.view(-1) for t in tensors if t is not None])
    if len(flattened) == 0:
        return torch.tensor(0.0)
    return torch.linalg.norm(flattened, ord=2) / (flattened.numel() ** 0.5)


def compute_global_norm(tensors):
    """Compute the global norm (L2 norm) across a list of tensors."""
    flattened = torch.cat([t.view(-1) for t in tensors if t is not None])
    if len(flattened) == 0:
        return torch.tensor(0.0)
    return torch.linalg.norm(flattened, ord=2)


def rpad(x, pad):
    for _ in range(pad):
        x = x.unsqueeze(-1)
    return x


def print_param_stats(model):
    """
    Prints formatted statistical information of the parameter values (not gradients)
    for the trainable parameters (.requires_grad=True) of the specified PyTorch model.

    - mean
    - std  (population standard deviation: std(unbiased=False))
    - L2 norm (param.data.norm())
    - RMS (root mean square: sqrt(mean(tensor^2)))

    The hierarchical name is displayed by replacing '.' with '/' in the default names
    (e.g., converting "layer.weight" to "layer/weight").
    """

    # List to temporarily store the statistics
    stats = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            data = param.data
            mean_val = data.mean().item()
            std_val = data.std(unbiased=False).item()
            l2_val = data.norm().item()
            rms_val = data.pow(2).mean().sqrt().item()

            hierarchical_name = name.replace(".", "/")
            stats.append((hierarchical_name, mean_val, std_val, l2_val, rms_val))

    # Format function to display numbers in scientific notation with 3 significant digits
    def fmt(v):
        return f"{v:.3e}"

    # Column width settings (adjust if necessary)
    col_widths = [60, 15, 15, 15, 15]
    header_format = (
        f"{{:<{col_widths[0]}}}{{:>{col_widths[1]}}}{{:>{col_widths[2]}}}{{:>{col_widths[3]}}}{{:>{col_widths[4]}}}"
    )
    row_format = header_format

    # Print the header
    print(header_format.format("Parameter", "Mean", "Std", "L2 norm", "RMS"))
    print("-" * (sum(col_widths) + 1))

    # Print the main content
    for hname, mean_val, std_val, l2_val, rms_val in stats:
        print(
            row_format.format(
                hname,
                fmt(mean_val),
                fmt(std_val),
                fmt(l2_val),
                fmt(rms_val),
            )
        )
