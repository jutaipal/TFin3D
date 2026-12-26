"""Asynchronous producer-consumer streaming shard loader for 1000x whole-genome Fiber-seq.

Design:
  - CPU producer workers (`DataLoader(num_workers > 0, prefetch_factor=4, pin_memory=True)`)
    stream compact `float16` `.npz` shards produced by `fiberseq_allelic_extract.py --shard-dir`,
    partition shards across `(ddp_rank, worker_id)` with zero duplication, shuffle within a
    bounded in-memory pair buffer, apply exact RC augmentation in the producer, and emit ready
    `[B, 8, L]` float32 tensors + symmetric depth×activity precision weights directly into the
    bounded prefetch queue consumed by the GPU/CPU training loop.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from fiberseq_layer import rc_x8_tensor


class AllelicShardStreamDataset(IterableDataset):
    """Streaming producer dataset over a directory of `.npz` allelic-contrast shards."""

    def __init__(
        self,
        shard_dir: Path,
        *,
        batch_size: int = 32,
        rc_augment: bool = True,
        shuffle: bool = True,
        max_pairs_epoch: int = 0,
        ddp_rank: int = 0,
        ddp_world: int = 1,
        seed: int = 17,
    ) -> None:
        super().__init__()
        self.shard_dir = Path(shard_dir)
        self.shard_paths = sorted(self.shard_dir.glob("*.npz"))
        if not self.shard_paths:
            raise FileNotFoundError(f"No .npz shards found in {self.shard_dir}")
        self.batch_size = int(batch_size)
        self.rc_augment = bool(rc_augment)
        self.shuffle = bool(shuffle)
        self.max_pairs_epoch = int(max_pairs_epoch)
        self.ddp_rank = int(ddp_rank)
        self.ddp_world = max(int(ddp_world), 1)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self):
        wi = get_worker_info()
        w_id = wi.id if wi is not None else 0
        n_w = wi.num_workers if wi is not None else 1

        global_worker = self.ddp_rank * n_w + w_id
        total_workers = self.ddp_world * n_w
        rng = np.random.default_rng(self.seed + 10007 * self._epoch + 97 * global_worker)

        shards = list(self.shard_paths)
        if self.shuffle:
            # Deterministic epoch-level shard permutation shared across workers, then strided slice
            ep_rng = np.random.default_rng(self.seed + 10007 * self._epoch)
            ep_rng.shuffle(shards)

        my_shards = shards[global_worker::total_workers]
        if not my_shards:
            return

        worker_cap = (
            math.ceil(self.max_pairs_epoch / total_workers) if self.max_pairs_epoch > 0 else 0
        )
        emitted = 0

        # Accumulate a small rolling buffer across shards so batches mix genomic loci cleanly
        buf_x1, buf_x2, buf_w = [], [], []
        buf_n = 0
        flush_threshold = max(self.batch_size * 8, 256)

        def _flush_buffer(final: bool = False):
            nonlocal buf_x1, buf_x2, buf_w, buf_n, emitted
            if buf_n == 0:
                return
            x1_all = np.concatenate(buf_x1, axis=0)
            x2_all = np.concatenate(buf_x2, axis=0)
            w_all = np.concatenate(buf_w, axis=0)
            buf_x1, buf_x2, buf_w, buf_n = [], [], [], 0

            if self.shuffle:
                perm = rng.permutation(len(w_all))
                x1_all, x2_all, w_all = x1_all[perm], x2_all[perm], w_all[perm]

            n_total = len(w_all)
            s0 = 0
            while s0 < n_total:
                if worker_cap > 0 and emitted >= worker_cap:
                    return
                s1 = min(s0 + self.batch_size, n_total)
                if not final and (s1 - s0) < self.batch_size:
                    # Keep remainder in buffer for next shard
                    buf_x1.append(x1_all[s0:s1])
                    buf_x2.append(x2_all[s0:s1])
                    buf_w.append(w_all[s0:s1])
                    buf_n += s1 - s0
                    return
                if (s1 - s0) < 4 and self.shuffle:
                    return
                x1_t = torch.from_numpy(x1_all[s0:s1].astype(np.float32))
                x2_t = torch.from_numpy(x2_all[s0:s1].astype(np.float32))
                w_t = torch.from_numpy(w_all[s0:s1].astype(np.float32))
                if self.rc_augment:
                    flip_mask = torch.from_numpy(rng.random(s1 - s0) < 0.5)
                    if bool(flip_mask.any()):
                        x1_t = torch.where(flip_mask[:, None, None], rc_x8_tensor(x1_t), x1_t)
                        x2_t = torch.where(flip_mask[:, None, None], rc_x8_tensor(x2_t), x2_t)
                emitted += s1 - s0
                yield x1_t, x2_t, w_t
                s0 = s1

        for sp in my_shards:
            if worker_cap > 0 and emitted >= worker_cap:
                break
            with np.load(sp) as d:
                n_s = len(d["coords"])
                if n_s == 0:
                    continue
                x1 = d["x8_hp1"]
                x2 = d["x8_hp2"]
                cov1 = np.maximum(d["cov_hp1"].astype(np.float32), 1.0)
                cov2 = np.maximum(d["cov_hp2"].astype(np.float32), 1.0)
                acc1 = d["acc100_hp1"].astype(np.float32)
                acc2 = d["acc100_hp2"].astype(np.float32)
                cov_prec = np.minimum(1.0 / (1.0 / cov1 + 1.0 / cov2), 25.0)
                w = cov_prec * (0.5 + 4.0 * np.maximum(acc1, acc2))
                buf_x1.append(x1)
                buf_x2.append(x2)
                buf_w.append(w)
                buf_n += n_s
            if buf_n >= flush_threshold:
                yield from _flush_buffer(final=False)

        yield from _flush_buffer(final=True)


def build_shard_dataloader(
    shard_dir: Path,
    *,
    batch_size: int = 32,
    num_workers: int = 2,
    prefetch_factor: int = 4,
    pin_memory: bool = False,
    rc_augment: bool = True,
    shuffle: bool = True,
    max_pairs_epoch: int = 0,
    ddp_rank: int = 0,
    ddp_world: int = 1,
    seed: int = 17,
) -> tuple[AllelicShardStreamDataset, DataLoader]:
    """Create a producer-consumer PyTorch DataLoader streaming directly from `--shard-dir`."""
    ds = AllelicShardStreamDataset(
        shard_dir,
        batch_size=batch_size,
        rc_augment=rc_augment,
        shuffle=shuffle,
        max_pairs_epoch=max_pairs_epoch,
        ddp_rank=ddp_rank,
        ddp_world=ddp_world,
        seed=seed,
    )
    kw = {}
    if num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor
        kw["persistent_workers"] = False  # clean epoch reshuffling across workers
        kw["multiprocessing_context"] = "spawn"
    loader = DataLoader(
        ds,
        batch_size=None,  # dataset yields pre-batched tensors
        num_workers=num_workers,
        pin_memory=pin_memory,
        **kw,
    )
    return ds, loader
