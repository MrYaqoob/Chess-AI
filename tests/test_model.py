import io

import chess
import chess.pgn
import numpy as np
import pytest

from chess_ai import match
from chess_ai.model import FEATURES, move_features, rank_moves
from chess_ai.train import main as train
from chess_ai.train import read_games, split_games

GAME = '[White "a"]\n[WhiteElo "{elo}"]\n[BlackElo "1500"]\n\n1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Bxc6 dxc6 5. O-O f6 *\n\n'


@pytest.fixture
def pgn(tmp_path):
    path = tmp_path / "games.pgn"
    path.write_text("".join(GAME.format(elo=elo) for elo in [1000] * 5 + [1600] * 15))
    return path


def feature(board, uci, name):
    return move_features(board, chess.Move.from_uci(uci))[FEATURES.index(name)]


def test_features_are_the_same_for_both_colours():
    white = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    black = white.mirror()
    assert move_features(white, chess.Move.from_uci("e4d5")) == move_features(
        black, chess.Move.from_uci("e5d4")
    )


def test_feature_values():
    board = chess.Board("4k3/2p5/3p4/8/8/3Q4/8/4K3 w - - 0 1")
    assert feature(board, "d3d6", "captured") == chess.PAWN
    assert feature(board, "d3d6", "to_attacked_by_pawn")
    assert feature(board, "d3d6", "exchange") == 100 - 900


def test_ranking_uses_the_move_scores():
    class LikesE4:
        def predict_proba(self, rows):
            names = [FEATURES.index(n) for n in ("piece", "to_file", "to_rank")]
            hit = (rows[:, names] == (chess.PAWN, 4, 3)).all(axis=1)
            return np.column_stack([1 - hit, hit])

    assert rank_moves(chess.Board(), LikesE4())[0].uci() == "e2e4"


def test_split_keeps_games_apart():
    train_games, test_games = split_games(range(100), 0.1, seed=1)
    assert len(test_games) == 10
    assert not set(train_games) & set(test_games)
    assert set(train_games) | set(test_games) == set(range(100))


def test_rating_filter(pgn):
    assert len(read_games(pgn, 100)) == 20
    assert len(read_games(pgn, 100, min_elo=1500)) == 15
    assert len(read_games(pgn, 7)) == 7


def test_train_then_play(pgn, tmp_path, capsys):
    out = tmp_path / "m.joblib"
    train([str(pgn), "--out", str(out)])
    assert '"top1"' in capsys.readouterr().out
    match.main(["learned", "random", "--games", "2", "--model", str(out)])
    assert "learned vs random" in capsys.readouterr().out


def test_colours_are_scored_correctly(monkeypatch):
    """The stronger player should score well from both sides."""
    monkeypatch.setattr(match, "MAX_PLIES", 120)
    results = [match.play_game(n, "search:1", "random", None, None) for n in range(4)]
    assert sum(results) >= 3
    results = [match.play_game(n, "random", "search:1", None, None) for n in range(4)]
    assert sum(results) <= 1


def test_elo_difference():
    assert match.elo_difference(0.5) == 0
    assert round(match.elo_difference(0.75)) == 191
    assert match.elo_difference(1.0) is None
