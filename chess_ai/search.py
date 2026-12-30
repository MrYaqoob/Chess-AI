"""The search player: alpha-beta search over material and piece placement."""

import chess

VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}
MATE = 100_000


def placement(piece_type, square, white):
    """Small bonus for central pieces and advanced pawns, in centipawns."""
    file, rank = chess.square_file(square), chess.square_rank(square)
    centre = 3.5 - max(abs(file - 3.5), abs(rank - 3.5))  # 0 at the edge, 3 in the centre
    if piece_type == chess.PAWN:
        steps = rank - 1 if white else 6 - rank
        return 5 * steps + 5 * centre
    if piece_type in (chess.KNIGHT, chess.BISHOP):
        return 10 * centre
    if piece_type == chess.KING:
        return -10 * centre
    return 2 * centre


BONUS = {
    (kind, white): [VALUES[kind] + placement(kind, sq, white) for sq in chess.SQUARES]
    for kind in chess.PIECE_TYPES
    for white in (True, False)
}


def evaluate(board):
    """Score the position in centipawns for the side to move."""
    score = 0
    for square, piece in board.piece_map().items():
        value = BONUS[piece.piece_type, piece.color][square]
        score += value if piece.color == board.turn else -value
    return score


def capture_value(board, move):
    victim = board.piece_type_at(move.to_square) or chess.PAWN  # en passant
    return 10 * VALUES[victim] - VALUES[board.piece_type_at(move.from_square)]


def ordered_moves(board):
    """Captures of valuable pieces first, so more of the tree can be skipped."""

    def key(move):
        gain = VALUES[move.promotion] * 10 if move.promotion else 0
        return gain + (capture_value(board, move) if board.is_capture(move) else 0)

    return sorted(board.legal_moves, key=key, reverse=True)


def settle(board, alpha, beta):
    """Follow captures to a quiet position before trusting the evaluation."""
    score = evaluate(board)
    if score >= beta:
        return score
    alpha = max(alpha, score)
    captures = sorted(
        board.generate_legal_captures(),
        key=lambda move: capture_value(board, move),
        reverse=True,
    )
    for move in captures:
        board.push(move)
        value = -settle(board, -beta, -alpha)
        board.pop()
        score = max(score, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    return score


def negamax(board, depth, alpha, beta):
    """Best score the side to move can force within depth moves."""
    if board.is_repetition(3) or board.halfmove_clock >= 100 or board.is_insufficient_material():
        return 0
    if depth == 0 and not board.is_check():
        return settle(board, alpha, beta)
    best = None
    for move in ordered_moves(board):
        board.push(move)
        value = -negamax(board, max(depth - 1, 0), -beta, -alpha)
        board.pop()
        best = value if best is None else max(best, value)
        alpha = max(alpha, value)
        if alpha >= beta:
            break
    if best is None:  # no legal moves
        return -MATE - depth if board.is_check() else 0
    return best


def best_move(board, depth=2):
    """Return the legal move with the best searched score."""
    best, alpha, beta = None, -10 * MATE, 10 * MATE
    for move in ordered_moves(board):
        board.push(move)
        value = -negamax(board, depth - 1, -beta, -alpha)
        board.pop()
        if best is None or value > alpha:
            best, alpha = move, value
    return best
