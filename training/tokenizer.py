# Turns one (fen, move) pair into exactly SEN_LEN token ids, one per character:
#   64 board squares + 1 side to move + 4 castling + 2 en passant + 5 move
# Example: "rnbqkbnr/pppppppp/8/..." -> "rnbqkbnrpppppppp........" ...

SEN_LEN = 76
VOCAB = sorted(set(".pnbrqkPNBRQKw" + "abcdefgh" + "12345678"))
CHAR_TO_ID = {c: i for i, c in enumerate(VOCAB)}


def tokenize(fen, move):
    board, side, castling, ep = fen.split()[:4]
    for d in "12345678":
        board = board.replace(d, "." * int(d))      # "3" -> "..." (empty squares)
    board = board.replace("/", "")                    # 64 chars
    castling = castling.replace("-", "").ljust(4, ".")
    ep = ep.replace("-", "").ljust(2, ".")
    text = board + side + castling + ep + move.ljust(5, ".")
    if len(text) != SEN_LEN:
        raise ValueError(f"bad fen/move {fen!r} {move!r}: got {len(text)} tokens")
    return [CHAR_TO_ID[c] for c in text]
