# All settings live here. Add a new field to Config and it automatically
# becomes a command-line flag, e.g.  --lr 3e-4  --use_moe true

import argparse
from dataclasses import dataclass, fields


@dataclass
class Config:
    # data
    data_path: str = "Data_Engineering/manual_dataset.csv"   # .csv or .bag
    max_rows: int = 0            # 0 = use every row
    val_fraction: float = 1 / 6  # share of POSITIONS kept for validation

    # model
    input_embed: int = 256
    num_blocks: int = 12
    num_head: int = 8
    dropout: float = 0.1
    residual_dropout: float = 0.1
    use_moe: bool = False        # swap the FFN in every block for your Moe layer
    num_experts: int = 4
    top_k: int = 2

    # training
    batch_size: int = 32
    epochs: int = 30
    lr: float = 1e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100      # learning rate climbs from 0 to lr over these steps
    grad_clip: float = 1.0
    seed: int = 0
    checkpoint: str = "checkpoints/move_scorer.pt"


def _to_bool(text):
    return str(text).lower() in ("1", "true", "yes", "y")


def parse_config():
    parser = argparse.ArgumentParser()
    for f in fields(Config):
        kind = _to_bool if f.type in (bool, "bool") else type(f.default)
        parser.add_argument(f"--{f.name}", type=kind, default=f.default)
    return Config(**vars(parser.parse_args()))
