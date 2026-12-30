"""Play matches between the players, or against Stockfish, and report the score."""

import argparse
import math
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import chess
import chess.engine

from chess_ai import model as learned
from chess_ai import search

OPENING_PLIES = 6
MAX_PLIES = 300


class Player:
    def __init__(self, choose, close=lambda: None):
        self.choose, self.close = choose, close


def make_player(spec, model_path, engine_path, seed):
    """Build a player from random, learned, search:DEPTH or stockfish:ELO."""
    kind, _, value = spec.partition(":")
    if kind == "random":
        rng = random.Random(seed)
        return Player(lambda board: rng.choice(list(board.legal_moves)))
    if kind == "learned":
        return Player(partial(learned.best_move, model=learned.load(model_path)))
    if kind == "search":
        return Player(partial(search.best_move, depth=int(value or 2)))
    if kind == "stockfish":
        engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        engine.configure({"UCI_LimitStrength": True, "UCI_Elo": int(value), "Threads": 1})
        limit = chess.engine.Limit(time=0.1)
        return Player(lambda board: engine.play(board, limit).move, engine.quit)
    raise ValueError(f"Unknown player: {spec}")


def opening(seed):
    """A few random moves, so repeated games are not identical."""
    rng = random.Random(seed)
    while True:
        board = chess.Board()
        for _ in range(OPENING_PLIES):
            board.push(rng.choice(list(board.legal_moves)))
            if board.is_game_over():
                break
        else:
            # Skip openings that already lose material.
            if abs(search.settle(board, -search.MATE, search.MATE)) < 100:
                return board


def play_game(number, first, second, model_path, engine_path):
    """Return the first player's result. Each opening is used for both colours."""
    players = [make_player(s, model_path, engine_path, number) for s in (first, second)]
    if number % 2:
        players.reverse()
    try:
        board = opening(number // 2)
        while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
            board.push(players[board.ply() % 2].choose(board))
        result = board.result(claim_draw=True)
    finally:
        for player in players:
            player.close()
    white = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
    return 1 - white if number % 2 else white


def elo_difference(score):
    """Rating difference that predicts this score, or None at 0% and 100%."""
    return None if score in (0, 1) else -400 * math.log10(1 / score - 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", help="random, learned, search:DEPTH or stockfish:ELO")
    parser.add_argument("second")
    parser.add_argument("--games", type=int, default=100, help="use an even number")
    parser.add_argument("--model", default="model.joblib")
    parser.add_argument("--engine", default="stockfish", help="path to Stockfish")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    play = partial(
        play_game,
        first=args.first,
        second=args.second,
        model_path=args.model,
        engine_path=args.engine,
    )
    if args.workers == 1:
        results = [play(number) for number in range(args.games)]
    else:
        # Forking a process that has already used scikit-learn can hang.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
            results = list(pool.map(play, range(args.games)))
    score = sum(results) / len(results)
    spread = math.sqrt(sum((r - score) ** 2 for r in results) / len(results))
    margin = 1.96 * spread / math.sqrt(len(results))
    print(
        f"{args.first} vs {args.second}: {results.count(1)} won, "
        f"{results.count(0.5)} drawn, {results.count(0)} lost, "
        f"score {score:.1%} (95% margin {margin:.1%})"
    )
    difference = elo_difference(score)
    if difference is not None:
        print(f"Rating difference: {difference:+.0f}")


if __name__ == "__main__":
    main()
