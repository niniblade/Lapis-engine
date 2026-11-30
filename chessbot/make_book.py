"""Build a small opening book PGN from Lichess raw games.

Keeps one game per distinct opening (position after --depth plies), so the book has no
duplicates, optionally filtered by rating. The consumer (eval.py / cutechess `plies=`) cuts each
game after --book-depth plies. Output stays tiny.

Run:  uv run python -m chessbot.make_book --pgn data/raw/2014-01.pgn.zst \
          --out assets/book.pgn --depth 10 --games 150 --min-elo 1800
"""
import argparse
import io

import chess.pgn
import zstandard as zstd
from tqdm import tqdm


def _elo(s):
    try: return int(s)
    except (ValueError, TypeError): return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--out", default="assets/book.pgn")
    ap.add_argument("--depth", type=int, default=10, help="plies that define 'the same opening'")
    ap.add_argument("--games", type=int, default=150, help="distinct openings to collect")
    ap.add_argument("--min-elo", type=int, default=1800)
    ap.add_argument("--scan", type=int, default=200000, help="max source games to scan")
    args = ap.parse_args()

    seen, written, scanned = set(), 0, 0
    with open(args.pgn, "rb") as fh, \
         zstd.ZstdDecompressor().stream_reader(fh) as reader, \
         io.TextIOWrapper(reader, encoding="utf-8") as text, \
         open(args.out, "w") as out, tqdm(total=args.games, desc="book") as pbar:
        exporter = chess.pgn.StringExporter(headers=True, variations=False, comments=False)
        while written < args.games and scanned < args.scan:
            game = chess.pgn.read_game(text)
            if game is None:
                break
            scanned += 1
            h = game.headers
            if min(_elo(h.get("WhiteElo")), _elo(h.get("BlackElo"))) < args.min_elo:
                continue
            board = game.board()
            for i, node in enumerate(game.mainline()):
                if i >= args.depth:
                    break
                board.push(node.move)
            if board.ply() < args.depth:
                continue
            key = board.epd()
            if key in seen:
                continue
            seen.add(key)
            out.write(game.accept(exporter) + "\n\n")
            written += 1; pbar.update(1)
    print(f"wrote {args.out}: {written} distinct openings (scanned {scanned} games)")


if __name__ == "__main__":
    main()
