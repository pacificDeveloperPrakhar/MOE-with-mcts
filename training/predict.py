# Score every legal move of a position with a trained checkpoint.
# This is the call your MCTS will use later: board in -> score per move out.
#   python -m training.predict "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"

import sys

import chess
import torch

from .config import Config
from .model import build_model
from .tokenizer import SEN_LEN, VOCAB, tokenize


def load_model(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location=device)
    cfg = Config(**saved["config"])
    model = build_model(cfg, len(VOCAB), SEN_LEN).to(device)
    model.load_state_dict(saved["model"])
    model.eval()
    return model


@torch.no_grad()
def score_moves(model, fen, device="cpu"):
    board = chess.Board(fen)
    moves = [m.uci() for m in board.legal_moves]
    X = torch.tensor([tokenize(fen, m) for m in moves], device=device)
    win_probs = torch.sigmoid(model(X)).cpu().tolist()
    return sorted(zip(moves, win_probs), key=lambda pair: pair[1], reverse=True)


def main():
    fen = sys.argv[1] if len(sys.argv) > 1 else chess.STARTING_FEN
    checkpoint = sys.argv[2] if len(sys.argv) > 2 else "checkpoints/move_scorer.pt"
    model = load_model(checkpoint)
    for move, p in score_moves(model, fen)[:10]:
        print(f"{move:<6} {p:.3f}")


if __name__ == "__main__":
    main()
