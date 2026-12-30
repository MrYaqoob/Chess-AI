# Chess-AI: a search player and a learned player, measured

Two small chess programs you can read in one sitting, play against, and test:

- **Search player:** looks a few moves ahead with alpha-beta search and picks the line that keeps the most material and the best placed pieces.
- **Learned player:** a machine learning model trained on Lichess games. It ranks the legal moves by how likely a person is to play each one.

## Why it matters

The two players show the difference between calculating and imitating. The learned player picks the same move as a person far more often than chance, but still loses heavily to a search that looks only two moves ahead. Every figure below comes with the command that produced it.

## Install

You need Python 3.10 or newer.

```
git clone https://github.com/MrYaqoob/Chess-AI
cd Chess-AI
pip install -r requirements.txt
```

## Play

```
python -m chess_ai.play
```

Type moves like `Nf3` or `g1f3`. Add `--black` to play as Black, or `--opponent search:3` for a stronger opponent.

## Train the learned player

Download a month of games from the [Lichess database](https://database.lichess.org/) and train on it. No need to unpack the file.

```
python -m chess_ai.train lichess_db_standard_rated_2013-11.pgn.zst --games 8000
python -m chess_ai.play --opponent learned
```

This took under three minutes on a 4-core computer.

## Results

**Predicting the move a person played**, on 10,000 positions from games the model did not see in training:

| | Right first time | In its top 3 |
| --- | --- | --- |
| Learned player | 36.2% | 61.2% |
| Picking at random | 6.2% | not measured |

**Playing strength**, 100 games per match. A draw counts as half:

| Match | Won | Drawn | Lost | Score |
| --- | --- | --- | --- | --- |
| Learned player against random moves | 76 | 24 | 0 | 88.0% ± 4.2 |
| Search, depth 2, against the learned player | 76 | 23 | 1 | 87.5% ± 4.5 |
| Search, depth 2, against Stockfish set to 1320 | 53 | 12 | 35 | 59.0% ± 9.0 |
| Search, depth 3, against Stockfish set to 1320 | 80 | 7 | 13 | 83.5% ± 6.8 |
| Search, depth 3, against Stockfish set to 1600 | 44 | 11 | 45 | 49.5% ± 9.2 |

At depth 3 the search player is about level with Stockfish set to 1600. That is far below grandmaster level, and so is this project.

To repeat a match, install [Stockfish](https://stockfishchess.org/download/) and run:

```
python -m chess_ai.match learned random --games 100
python -m chess_ai.match search:2 learned --games 100
python -m chess_ai.match search:3 stockfish:1320 --games 100 --engine path/to/stockfish
```

## Limits

- Stockfish had 0.1 seconds a move. Its rating settings are tuned for longer games, so treat these scores as a comparison, not as an official rating.
- Each opening starts with six random moves, so that games differ. Each one is played twice with colours swapped.
- The learned player copies typical players from 2013. It has no plan and does not look ahead.
- The search player has no opening book or endgame knowledge.

## How it works

| File | What it does |
| --- | --- |
| `chess_ai/search.py` | Position scoring and alpha-beta search |
| `chess_ai/model.py` | Describes each legal move in numbers and ranks the moves |
| `chess_ai/train.py` | Reads games, trains the model and tests it |
| `chess_ai/match.py` | Plays matches and reports the score |
| `chess_ai/play.py` | Lets you play in the terminal |

## The original notebook

This began as a university assignment, kept in `Chess Grandmasters.ipynb`. Rereading it turned up three faults, which the package fixes:

- **The search ignored the move it was scoring.** Every move got the same score, so the program always played the first legal one.
- **The model's answer was misread.** It predicted a type of piece, but the code treated that number as a square on the board. When no legal move started there, the program moved at random.
- **The 83.95% accuracy was measured on overlapping data.** Positions were duplicated before being split into training and test sets, so copies could land in both. It also measured which type of piece moves, not which move is played, so it cannot be compared with the results above.

## Tests

```
pip install -r requirements-dev.txt
python -m pytest
```

## License

MIT
