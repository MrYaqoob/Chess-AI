"""Play against the computer in the terminal."""

import argparse

import chess

from chess_ai.match import make_player


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opponent", default="search:2", help="search:DEPTH, learned or random")
    parser.add_argument("--black", action="store_true", help="play as Black")
    parser.add_argument("--model", default="model.joblib")
    args = parser.parse_args(argv)
    computer = make_player(args.opponent, args.model, None, None)
    you = chess.BLACK if args.black else chess.WHITE
    board = chess.Board()

    while not board.is_game_over():
        if board.turn != you:
            move = computer.choose(board)
            print(f"Computer plays {board.san(move)}")
            board.push(move)
            continue
        print(f"\n{board}\n")
        try:
            text = input("Your move, like Nf3 or g1f3 (or exit): ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text == "exit":
            return
        try:
            board.push_san(text)
        except ValueError:
            try:
                board.push_uci(text.lower())
            except ValueError:
                print("That is not a legal move.")
    print(f"\n{board}\n\nResult: {board.result()}")


if __name__ == "__main__":
    main()
