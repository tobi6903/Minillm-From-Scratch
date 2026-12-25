"""The one training loop shared by pretraining, instruction tuning and DPO.

Handles LR schedule, AMP, gradient accumulation and clipping, multi-GPU (DDP),
checkpoint/resume, a wall-clock deadline for Kaggle sessions, and CSV logging.
"""

import csv
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, fields

import numpy as np
import torch
import torch.distributed as dist

from ..model import ModelConfig, Transformer

LOG_FIELDS = ["step", "tokens", "lr", "loss", "val_loss", "val_bpb", "grad_norm", "tok_per_s"]


@dataclass
class TrainConfig:
    seq_len: int = 512
    batch_size: int = 64  # sequences per forward pass per GPU
    global_batch: int = 256  # sequences per optimizer step, across all GPUs
    max_steps: int = 4000
    lr: float = 8e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 200
    schedule: str = "cosine"  # cosine | linear | constant
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0  # 0 disables clipping
    eval_every: int = 250
    eval_batches: int = 50
    log_every: int = 20
    save_every: int = 250
    seed: int = 0
    compile: bool = False

    @classmethod
    def from_dict(cls, d):
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown train settings: {sorted(unknown)}")
        return cls(**d)


def lr_at(step, cfg):
    if cfg.warmup_steps and step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    if cfg.schedule == "constant":
        return cfg.lr
    t = min(1.0, (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps))
    frac = 1 - t if cfg.schedule == "linear" else 0.5 * (1 + math.cos(math.pi * t))
    return cfg.lr * (cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * frac)


class Runtime:
    """Device and (optional) distributed setup. Works for `python` and `torchrun`."""

    def __init__(self):
        self.world = int(os.environ.get("WORLD_SIZE", 1))
        self.rank = int(os.environ.get("RANK", 0))
        local = int(os.environ.get("LOCAL_RANK", 0))
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            self.device = torch.device("cuda", local)
        else:
            self.device = torch.device("cpu")
        if self.world > 1 and not dist.is_initialized():
            dist.init_process_group("nccl" if self.device.type == "cuda" else "gloo")
        self.amp = self.device.type == "cuda"

    @property
    def main(self):
        return self.rank == 0

    def autocast(self):
        return torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp)

    def all_true(self, flag):
        """True on every rank if rank 0 says so."""
        if self.world == 1:
            return flag
        t = torch.tensor(int(flag), device=self.device)
        dist.broadcast(t, 0)
        return bool(t.item())

    def close(self):
        if dist.is_initialized():
            dist.destroy_process_group()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def save_checkpoint(path, model, **extra):
    torch.save({"model": model.state_dict(), "model_cfg": model.cfg.to_dict(), **extra}, path + ".tmp")
    os.replace(path + ".tmp", path)


def load_model(path, device="cpu"):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Transformer(ModelConfig.from_dict(ckpt["model_cfg"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device)


def _prune_log(path, step):
    """Drop rows logged after the checkpoint we are resuming from."""
    if not os.path.exists(path):
        return
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if int(r["step"]) <= step]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, LOG_FIELDS)
        w.writeheader()
        w.writerows(rows)


def train(rt, model, cfg, out_dir, get_batch, loss_fn, val_fn=None,
          deadline=None, bytes_per_token=None):
    """Run the loop. Returns True if max_steps was reached, False if out of time.

    get_batch(index, rank) -> tuple of CPU tensors
    loss_fn(model, batch) -> (mean loss, number of training tokens in the batch)
    val_fn(model) -> mean validation loss in nats
    """
    os.makedirs(out_dir, exist_ok=True)
    micro = cfg.batch_size * rt.world
    if cfg.global_batch % micro:
        raise ValueError(f"global_batch ({cfg.global_batch}) must be a multiple of "
                         f"batch_size x GPUs ({micro})")
    accum = cfg.global_batch // micro

    model.to(rt.device)
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=rt.device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(rt.device.type, enabled=rt.amp)

    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    log_path = os.path.join(out_dir, "log.csv")
    step, tokens = 0, 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        step, tokens = ck["step"], ck["tokens"]
        if rt.main:
            print(f"resumed {out_dir} at step {step}", flush=True)
            _prune_log(log_path, step)

    if cfg.compile:
        model.compile()
    net = model
    if rt.world > 1:
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[rt.device.index] if rt.device.type == "cuda" else None)

    log_file = writer = None
    if rt.main:
        new = not os.path.exists(log_path)
        log_file = open(log_path, "a", newline="")
        writer = csv.DictWriter(log_file, LOG_FIELDS)
        if new:
            writer.writeheader()
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump({"model": model.cfg.to_dict(), "train": asdict(cfg),
                       "params": model.num_params(), "world_size": rt.world}, f, indent=2)
        print(f"{out_dir}: {model.num_params() / 1e6:.1f}M params, {rt.world} process(es), "
              f"accum {accum}", flush=True)

    def log(**row):
        if writer:
            writer.writerow(row)
            log_file.flush()
            shown = {k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in row.items()}
            print("  ".join(f"{k} {v}" for k, v in shown.items()), flush=True)

    def validate():
        if val_fn is None:
            return
        if rt.main:
            model.eval()
            with torch.no_grad():
                loss = val_fn(model)
            model.train()
            row = {"step": step, "tokens": tokens, "val_loss": loss}
            if bytes_per_token:  # comparable across different tokenizers
                row["val_bpb"] = loss / math.log(2) / bytes_per_token
            log(**row)
        if rt.world > 1:
            dist.barrier()

    model.train()
    t0, window_tokens, window_loss, window_n = time.time(), 0, 0.0, 0
    while step < cfg.max_steps:
        lr = lr_at(step, cfg)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.zero_grad(set_to_none=True)
        for micro_step in range(accum):
            batch = [t.to(rt.device, non_blocking=True)
                     for t in get_batch(step * accum + micro_step, rt.rank)]
            sync = micro_step == accum - 1
            with net.no_sync() if rt.world > 1 and not sync else _null():
                with rt.autocast():
                    loss, n = loss_fn(net, batch)
                scaler.scale(loss / accum).backward()
            window_loss += loss.item()
            window_n += 1
            window_tokens += int(n) * rt.world
            tokens += int(n) * rt.world
        scaler.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg.grad_clip if cfg.grad_clip > 0 else float("inf")).item()
        scaler.step(opt)
        scaler.update()
        step += 1

        if step % cfg.log_every == 0 or step == 1:
            log(step=step, tokens=tokens, lr=lr, loss=window_loss / window_n, grad_norm=norm,
                tok_per_s=window_tokens / (time.time() - t0))
            t0, window_tokens, window_loss, window_n = time.time(), 0, 0.0, 0
        if step % cfg.eval_every == 0 or step == cfg.max_steps:
            validate()

        out_of_time = rt.all_true(deadline is not None and time.time() > deadline)
        if step % cfg.save_every == 0 or step == cfg.max_steps or out_of_time:
            if rt.main:
                save_checkpoint(ckpt_path, model, optimizer=opt.state_dict(),
                                scaler=scaler.state_dict(), step=step, tokens=tokens)
        if out_of_time and step < cfg.max_steps:
            if rt.main:
                print(f"time limit reached at step {step}; rerun to resume", flush=True)
            break

    done = step >= cfg.max_steps
    if rt.main:
        log_file.close()
        if done:
            save_checkpoint(os.path.join(out_dir, "final.pt"), model)
    if rt.world > 1:
        dist.barrier()
    return done


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False
