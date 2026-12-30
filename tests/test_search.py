import chess
import pytest

from chess_ai.search import best_move, evaluate


def test_start_position_is_level():
    assert evaluate(chess.Board()) == 0


@pytest.mark.parametrize(
    "fen, expected",
    [
        ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),  # mate in one, White
        ("r5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1", "a8a1"),  # mate in one, Black
        ("4k3/8/8/3q4/8/2N5/8/4K3 w - - 0 1", "c3d5"),  # take the free queen
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),  # promote
    ],
)
@pytest.mark.parametrize("depth", [1, 2])
def test_finds_the_obvious_move(fen, expected, depth):
    assert best_move(chess.Board(fen), depth).uci() == expected


def test_does_not_take_a_defended_pawn_with_the_queen():
    board = chess.Board("4k3/2p5/3p4/8/8/3Q4/8/4K3 w - - 0 1")
    assert best_move(board, 1).uci() != "d3d6"


def test_choice_depends_on_the_move():
    """The notebook scored every move the same, so it always played the first one."""
    board = chess.Board("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1")
    assert next(iter(board.legal_moves)).uci() != "e4d5"
    assert best_move(board).uci() == "e4d5"


def test_search_leaves_the_board_unchanged():
    board = chess.Board()
    best_move(board)
    assert board == chess.Board()
