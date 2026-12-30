"""Train the learned player on a PGN file.

Games are split into training and test sets before any position is taken from
them, so positions from one game never appear on both sides.
"""

import argparse
import io
import json
import random
import sys
from pathlib import Path

import chess.pgn
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from chess_ai.model import FEATURES, move_features, rank_moves

CATEGORICAL = ("piece", "captured", "promotion")


def open_pgn(path):
    """Open a .pgn file, or a .pgn.zst file as published by Lichess."""
    if str(path).endswith(".zst"):
        import zstandard

        stream = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return io.TextIOWrapper(stream, encoding="utf-8")
    return open(path, encoding="utf-8")


def read_games(path, count, min_elo=0):
    """Return up to count games where both players are rated at least min_elo."""

    def rating(headers, side):
        value = headers.get(side, "")
        return int(value) if value.isdigit() else 0

    games = []
    with open_pgn(path) as pgn:
        while len(games) < count and (game := chess.pgn.read_game(pgn)):
            ratings = [rating(game.headers, side) for side in ("WhiteElo", "BlackElo")]
            if min(ratings) >= min_elo and game.next():
                games.append(game)
    return games


def split_games(games, test_share, seed):
    games = list(games)
    random.Random(seed).shuffle(games)
    cut = max(1, round(len(games) * test_share))
    return games[cut:], games[:cut]


def positions(game):
    board = game.board()
    for move in game.mainline_moves():
        yield board, move
        board.push(move)


def training_rows(games, others, seed):
    """The move that was played, against a few legal moves that were not."""
    rng = random.Random(seed)
    rows, labels = [], []
    for game in games:
        for board, played in positions(game):
            rest = [m for m in board.legal_moves if m != played]
            for move in [played, *rng.sample(rest, min(others, len(rest)))]:
                rows.append(move_features(board, move))
                labels.append(move == played)
    return np.array(rows, dtype=np.float32), np.array(labels)


def measure(games, model, limit):
    """Share of positions where the played move is ranked first, or in the top 3."""
    first = top3 = chance = total = 0
    for game in games:
        for board, played in positions(game):
            if total == limit:
                break
            place = rank_moves(board, model).index(played)
            first += place == 0
            top3 += place < 3
            chance += 1 / board.legal_moves.count()
            total += 1
    return {
        "positions": total,
        "top1": round(first / total, 4),
        "top3": round(top3 / total, 4),
        "random_top1": round(chance / total, 4),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pgn", help=".pgn or .pgn.zst file")
    parser.add_argument("--games", type=int, default=8000)
    parser.add_argument("--min-elo", type=int, default=0)
    parser.add_argument("--others", type=int, default=8, help="unplayed moves per position")
    parser.add_argument("--test-share", type=float, default=0.1)
    parser.add_argument("--test-positions", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("model.joblib"))
    args = parser.parse_args(argv)

    games = read_games(args.pgn, args.games, args.min_elo)
    if len(games) < 2:
        sys.exit("Need at least two games. Check the file and --min-elo.")
    train, test = split_games(games, args.test_share, args.seed)
    rows, labels = training_rows(train, args.others, args.seed)
    print(f"Training on {len(train)} games, {len(rows)} moves", flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        max_leaf_nodes=63,
        categorical_features=[FEATURES.index(name) for name in CATEGORICAL],
        random_state=args.seed,
    ).fit(rows, labels)
    joblib.dump(model, args.out)
    print(f"Testing on {len(test)} games the model has not seen", flush=True)
    print(json.dumps(measure(test, model, args.test_positions), indent=2))


if __name__ == "__main__":
    main()
