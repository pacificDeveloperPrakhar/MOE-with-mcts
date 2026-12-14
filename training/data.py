# Loading rows (fen, move, win_prob) and turning them into tensors.
# To add a new data source, write a read_xxx(path, limit) that returns a
# DataFrame with those three columns and add it to load_rows().

import struct

import pandas as pd
import torch
from torch.utils.data import Dataset

from .tokenizer import tokenize


def read_csv(path, limit=0):
    df = pd.read_csv(path)
    return df.head(limit) if limit else df


# --- DeepMind ChessBench .bag reader (Python port of your bag_reader.rs) ---

def _read_varint(data, pos):
    # 7 bits per byte, top bit = "more bytes follow"
    value, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        value |= (b & 0x7F) << shift
        if b & 0x80 == 0:
            return value, pos
        shift += 7


def _read_string(data, pos):
    length, pos = _read_varint(data, pos)
    return data[pos:pos + length].decode("utf-8"), pos + length


def read_bag(path, limit=0):
    with open(path, "rb") as f:
        blob = f.read()
    # index = one little-endian u64 "end offset" per record, stored after all records;
    # the last 8 bytes say where the index starts
    index_start = struct.unpack_from("<Q", blob, len(blob) - 8)[0]
    num_records = (len(blob) - index_start) // 8
    if limit:
        num_records = min(num_records, limit)

    rows, start = [], 0
    for i in range(num_records):
        end = struct.unpack_from("<Q", blob, index_start + i * 8)[0]
        record = blob[start:end]
        fen, pos = _read_string(record, 0)
        move, pos = _read_string(record, pos)
        win_prob = struct.unpack_from(">d", record, pos)[0]   # big-endian f64
        rows.append((fen, move, win_prob))
        start = end
    return pd.DataFrame(rows, columns=["fen", "move", "win_prob"])


def load_rows(path, limit=0):
    if path.endswith(".bag"):
        return read_bag(path, limit)
    if path.endswith(".csv"):
        return read_csv(path, limit)
    raise ValueError(f"don't know how to read {path}")


# --- tensors ---

class MoveDataset(Dataset):
    def __init__(self, df):
        self.X = torch.tensor([tokenize(f, m) for f, m in zip(df.fen, df.move)])
        self.y = torch.tensor(df.win_prob.values, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def split_by_position(df, val_fraction, seed):
    # every move of the same board goes to the SAME side, so the model
    # can't "cheat" by seeing a board in training and again in validation
    fens = pd.Series(df.fen.unique()).sample(frac=1.0, random_state=seed)
    n_val = max(1, int(len(fens) * val_fraction))
    val_fens = set(fens.iloc[:n_val])
    is_val = df.fen.isin(val_fens)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True)
