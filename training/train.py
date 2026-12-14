# Training loop.  Run from the moe_chess_engine folder:
#   python -m training.train
#   python -m training.train --data_path path/to/shard.bag --max_rows 100000 --use_moe true

import dataclasses
import math
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import parse_config
from .data import MoveDataset, load_rows, split_by_position
from .model import build_model
from .tokenizer import SEN_LEN, VOCAB


def warmup_then_cosine(step, warmup_steps, total_steps):
    # learning-rate multiplier: climbs 0 -> 1 during warmup, then slides down to 0
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    total, count = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        total += loss_fn(model(xb), yb).item() * len(yb)
        count += len(yb)
    return total / count


def main():
    cfg = parse_config()
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # data
    df = load_rows(cfg.data_path, cfg.max_rows)
    train_df, val_df = split_by_position(df, cfg.val_fraction, cfg.seed)
    train_loader = DataLoader(MoveDataset(train_df), batch_size=cfg.batch_size, shuffle=True)
    val_loader = DataLoader(MoveDataset(val_df), batch_size=cfg.batch_size)

    # model, loss, optimizer, schedule
    model = build_model(cfg, len(VOCAB), SEN_LEN).to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total_steps = cfg.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: warmup_then_cosine(step, cfg.warmup_steps, total_steps))

    # baseline: always guess the training mean. The model has to beat this.
    mean = torch.tensor(train_df.win_prob.mean()).clamp(1e-4, 1 - 1e-4)
    y_val = torch.tensor(val_df.win_prob.values, dtype=torch.float32)
    baseline = loss_fn(torch.logit(mean).expand_as(y_val), y_val).item()

    params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"device {device} | params {params:.2f}M | moe {cfg.use_moe}")
    print(f"train rows {len(train_df)} | val rows {len(val_df)} | baseline val loss {baseline:.4f}")

    best_val = float("inf")
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        start, total = time.time(), 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            total += loss.item() * len(yb)

        train_loss = total / len(train_df)
        val_loss = evaluate(model, val_loader, loss_fn, device)
        mark = ""
        if val_loss < best_val:            # keep only the best weights
            best_val = val_loss
            os.makedirs(os.path.dirname(cfg.checkpoint) or ".", exist_ok=True)
            torch.save({"model": model.state_dict(), "config": dataclasses.asdict(cfg)}, cfg.checkpoint)
            mark = "  <- saved"
        print(f"epoch {epoch:>3} | train {train_loss:.4f} | val {val_loss:.4f} "
              f"| lr {sched.get_last_lr()[0]:.1e} | {time.time() - start:.0f}s{mark}")

    print(f"best val loss {best_val:.4f} (baseline {baseline:.4f}) -> {cfg.checkpoint}")


if __name__ == "__main__":
    main()
