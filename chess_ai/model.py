"""The learned player: ranks legal moves by how likely a person is to play them."""

import chess
import joblib
import numpy as np

from chess_ai.search import VALUES

FEATURES = (
    "piece",
    "captured",
    "promotion",
    "from_file",
    "from_rank",
    "to_file",
    "to_rank",
    "centre_gain",
    "gives_check",
    "is_castling",
    "from_attacked",
    "from_defended",
    "to_attacked",
    "to_attacked_by_pawn",
    "to_defended",
    "exchange",
    "in_check",
    "recaptures",
    "pieces_left",
)


def centre_distance(square):
    return max(abs(chess.square_file(square) - 3.5), abs(chess.square_rank(square) - 3.5))


def move_features(board, move):
    """Describe one legal move, seen from the side that is moving."""
    us, them = board.turn, not board.turn
    start, end = move.from_square, move.to_square
    piece = board.piece_type_at(start)
    captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(end) or 0
    flip = 0 if us == chess.WHITE else 7
    attackers = board.attackers(them, end)
    pawns = board.pieces_mask(chess.PAWN, them)
    gain = VALUES.get(captured, 0)
    return (
        piece,
        captured,
        move.promotion or 0,
        chess.square_file(start),
        chess.square_rank(start) ^ flip,
        chess.square_file(end),
        chess.square_rank(end) ^ flip,
        centre_distance(start) - centre_distance(end),
        board.gives_check(move),
        board.is_castling(move),
        board.is_attacked_by(them, start),
        board.is_attacked_by(us, start),
        len(attackers),
        bool(int(attackers) & pawns),
        len(board.attackers(us, end)) - (piece != chess.PAWN),
        gain - (VALUES[piece] if attackers else 0),
        board.is_check(),
        bool(board.move_stack) and board.peek().to_square == end and captured > 0,
        chess.popcount(board.occupied),
    )


def rank_moves(board, model):
    """Return the legal moves, most likely first."""
    moves = list(board.legal_moves)
    rows = np.array([move_features(board, m) for m in moves], dtype=np.float32)
    scores = model.predict_proba(rows)[:, 1]
    return [moves[i] for i in np.argsort(-scores, kind="stable")]


def best_move(board, model):
    return rank_moves(board, model)[0]


def load(path):
    """Load a model you trained yourself. Never load a model file you do not trust."""
    return joblib.load(path)
