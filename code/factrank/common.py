"""Distributed helpers, reproducibility, atomic files and the wall-clock guard."""
import json
import os
import random
import time
from datetime import timedelta

import numpy as np
import torch
import torch.distributed as dist


def init_distributed():
    """Join the process group created by torchrun. NCCL on GPUs, Gloo on CPU (tests)."""
    if "RANK" in os.environ and not dist.is_initialized():
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=2))
    # The number of face crops varies between batches, so shape-specific cuDNN tuning is disabled.
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = True


def rank():
    return dist.get_rank() if dist.is_initialized() else 0


def world():
    return dist.get_world_size() if dist.is_initialized() else 1


def is_main():
    return rank() == 0


def device():
    return torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")


def barrier():
    if dist.is_initialized():
        dist.barrier()


def broadcast(obj):
    """Rank 0 decides, every rank obeys (prevents ranks from diverging on time-based decisions)."""
    if not dist.is_initialized():
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def gather_arrays(arrays):
    """Collect a dict of numpy arrays from all ranks on every rank (concatenated along axis 0)."""
    if not dist.is_initialized():
        return arrays
    parts = [None] * world()
    dist.all_gather_object(parts, arrays)
    return {k: np.concatenate([p[k] for p in parts]) for k in arrays}


def log(*msg):
    if is_main():
        print(*msg, flush=True)


def seed_everything(seed):
    """Seed python, numpy and torch. Ranks get different streams so that augmentation differs across GPUs;
    model initialisation is synchronised by DDP, which broadcasts rank 0's weights."""
    s = seed + 1000 * rank()
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def autocast():
    """FP16 mixed precision on GPU; full precision on CPU."""
    return torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available())


def save_atomic(obj, path):
    """Write to a temporary file and rename, so an interrupted session never leaves a corrupt checkpoint."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)


def read_json(path, default=None):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def seconds_left():
    """Seconds until the budget set by the notebook is used up (infinite if no deadline is defined)."""
    return float(os.environ.get("FACT_DEADLINE", "inf")) - time.time()


class DevicePrefetcher:
    """Copies the next batch to the GPU on a separate CUDA stream while the current batch is being processed.
    ``wait`` accumulates the time during which the training loop had to wait for data."""

    def __init__(self, loader):
        self.loader, self.dev, self.wait = loader, device(), 0.0
        self.stream = torch.cuda.Stream() if self.dev.type == "cuda" else None

    def fetch(self, it):
        t = time.time()
        batch = next(it, None)
        self.wait += time.time() - t
        if batch is None or self.stream is None:
            return batch
        with torch.cuda.stream(self.stream):
            return {k: v.to(self.dev, non_blocking=True) for k, v in batch.items()}

    def __iter__(self):
        it = iter(self.loader)
        batch = self.fetch(it)
        while batch is not None:
            if self.stream is not None:
                torch.cuda.current_stream().wait_stream(self.stream)
                for v in batch.values():
                    v.record_stream(torch.cuda.current_stream())
            following = self.fetch(it)
            yield batch
            batch = following
