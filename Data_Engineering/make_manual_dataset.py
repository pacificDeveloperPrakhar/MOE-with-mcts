# Builds a small hand-made dataset in the same shape as the DeepMind
# action_value .bag records: (fen, move, win_prob).
# Labels come from Stockfish (50 ms per move, like DeepMind) and use
# DeepMind's centipawn -> win probability formula.
#
# Usage: python make_manual_dataset.py [rows] [out.csv]

import csv
import math
import random
import sys

import chess
import chess.engine

ROWS = int(sys.argv[1]) if len(sys.argv) > 1 else 400
OUT = sys.argv[2] if len(sys.argv) > 2 else "manual_dataset.csv"
STOCKFISH = "/usr/games/stockfish"   # change if stockfish lives elsewhere
MOVES_PER_POSITION = 4               # how many legal moves to label per board

def win_prob(score):
    # score is from the point of view of the player who made the move
    if score.is_mate():
        return 1.0 if score.mate() > 0 else 0.0
    cp = score.score()
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))

def random_position(rng):
    # play a random number of random moves from the start position
    board = chess.Board()
    for _ in range(rng.randint(4, 60)):
        moves = list(board.legal_moves)
        if not moves or board.is_game_over():
            break
        board.push(rng.choice(moves))
    return board

rng = random.Random(0)
engine = chess.engine.SimpleEngine.popen_uci(STOCKFISH)
engine.configure({"Threads": 1, "Hash": 16})

rows = []
while len(rows) < ROWS:
    board = random_position(rng)
    if board.is_game_over():
        continue
    fen = board.fen()
    moves = list(board.legal_moves)
    for mv in rng.sample(moves, min(MOVES_PER_POSITION, len(moves))):
        mover = board.turn
        board.push(mv)
        info = engine.analyse(board, chess.engine.Limit(time=0.05))
        board.pop()
        # read the score from the view of the player who made the move
        score = info["score"].pov(mover)
        rows.append((fen, mv.uci(), round(win_prob(score), 4)))

engine.quit()

with open(OUT, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fen", "move", "win_prob"])
    w.writerows(rows[:ROWS])

print(f"wrote {min(len(rows), ROWS)} rows to {OUT}")
