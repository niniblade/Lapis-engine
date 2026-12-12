#!/usr/bin/env python3
"""Download Syzygy endgame tablebases (3/4/5 pieces) from the Lichess mirror.

Default target: `assets/syzygy/` with 145 material classes (~984 MB total:
~396 MB of `.rtbw` WDL files + ~588 MB of `.rtbz` DTZ files).

    uv run python scripts/download_syzygy.py --out assets/syzygy --pieces 3,4,5

Files already present with the expected size are skipped, so re-running is cheap.
Downloads are written to `<name>.part` and atomically renamed after a size check.

Then enable them:

    uv run python -m chessbot.uci_server --ckpt checkpoints/best.pt --syzygy-path assets/syzygy

or just leave the directory at the default location: the engine, eval harness and DAgger
collector pick up `SYZYGY_PATH`, then `assets/syzygy`, automatically.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import chess.syzygy
from tqdm import tqdm

MIRROR = "https://tablebase.lichess.ovh/tables/standard"
SUBDIRS = {"wdl": "3-4-5-wdl", "dtz": "3-4-5-dtz"}
SUFFIXES = {"wdl": ".rtbw", "dtz": ".rtbz"}
PIECE_LETTERS = "KQRBNP"

INDEX_LINE_RE = re.compile(
    r'([KQRBNP]+v[KQRBNP]+\.(?:rtbw|rtbz)).*?(\d+)\s*$')


# ----------------------------------------------------------------- helpers ----
def piece_count(name: str) -> int:
    return sum(c in PIECE_LETTERS for c in name)


def requested_tablenames(pieces) -> list[str]:
    """`{3,4,5}` -> the 145 `K...vK...` material names in those piece counts."""
    pieces = sorted(set(int(p) for p in pieces))
    if not pieces:
        return []
    names = list(chess.syzygy.tablenames(piece_count=pieces[-1]))
    return [n for n in names if piece_count(n) in pieces]


def parse_index(html: str) -> dict[str, int]:
    """`{filename: size}` from an Apache-style directory index."""
    sizes: dict[str, int] = {}
    for line in html.splitlines():
        m = INDEX_LINE_RE.search(line)
        if m:
            sizes[m.group(1)] = int(m.group(2))
    return sizes


def fetch_index(url: str, timeout: float) -> dict[str, int]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return parse_index(resp.read().decode("utf-8", "replace"))


def _size_ok(path: Path, expected: int | None, verify: bool) -> bool:
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size <= 0:
        return False
    return size == expected if (verify and expected is not None) else True


def download(url: str, dest: Path, expected: int | None, *, retries: int,
             timeout: float, verify: bool, bar: tqdm | None = None) -> bool:
    """Download one file; return True if bytes were written. Raises on failure."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:
                total = int(resp.headers.get("Content-Length") or 0) or expected
                got = 0
                with open(part, "wb") as fh:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        fh.write(chunk)
                        got += len(chunk)
                        if bar is not None:
                            bar.update(len(chunk))
                if verify:
                    if expected is not None and got != expected:
                        raise IOError(f"size mismatch: got {got}, expected {expected}")
                    if got <= 0:
                        raise IOError("empty response")
            os.replace(part, dest)
            return True
        except (urllib.error.URLError, TimeoutError, OSError, IOError) as exc:
            last_err = exc
            if part.exists():
                part.unlink()
            if attempt < retries:
                time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"{url}: {last_err}")


# -------------------------------------------------------------------- main ----
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="assets/syzygy", help="destination directory")
    ap.add_argument("--pieces", default="3,4,5",
                    help="comma-separated piece counts to fetch (3, 4, 5)")
    ap.add_argument("--mirror", default=MIRROR, help="mirror base URL")
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True,
                    help="verify sizes against the mirror index (default: on)")
    args = ap.parse_args(argv)

    try:
        pieces = [int(p) for p in args.pieces.split(",") if p.strip()]
    except ValueError:
        ap.error("--pieces must be a comma-separated list of integers, e.g. 3,4,5")
    names = requested_tablenames(pieces)
    if not names:
        ap.error("no table names for the requested piece counts")
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    print(f"{len(names)} material classes, {len(names) * 2} files -> {out}")
    indexes: dict[str, dict[str, int]] = {}
    for kind in ("wdl", "dtz"):
        url = f"{args.mirror}/{SUBDIRS[kind]}/"
        try:
            indexes[kind] = fetch_index(url, args.timeout)
        except Exception as exc:                  # noqa: BLE001 - size verification is optional
            print(f"warning: cannot read {url} ({exc}); sizes will be unverified")
            indexes[kind] = {}

    jobs: list[tuple[str, Path, str, int | None]] = []
    total = 0
    for name in names:
        for kind in ("wdl", "dtz"):
            filename = name + SUFFIXES[kind]
            expected = indexes[kind].get(filename)
            if expected is not None:
                total += expected
            jobs.append((kind, out / filename,
                         f"{args.mirror}/{SUBDIRS[kind]}/{filename}", expected))

    missing = 0
    if args.verify:
        missing = sum(1 for _, _, _, size in jobs if size is None)
        if missing:
            print(f"note: {missing} file(s) have no size in the index; "
                  f"existence is checked but not the exact size")

    total = total if (total and not missing) else None
    bar = tqdm(total=total, unit="B", unit_scale=True, desc="syzygy", smoothing=0.05)
    written = skipped = 0
    try:
        for kind, dest, url, expected in jobs:
            if _size_ok(dest, expected, args.verify):
                skipped += 1
                if bar.total is not None:
                    bar.update(expected or 0)
                continue
            download(url, dest, expected, retries=args.retries, timeout=args.timeout,
                     verify=args.verify, bar=bar)
            written += 1
    finally:
        bar.close()

    bad = [p for p in out.iterdir()
           if p.suffix in SUFFIXES.values() and (not p.is_file() or p.stat().st_size <= 0)]
    if bad:
        print(f"error: {len(bad)} empty table file(s), e.g. {bad[0]}", file=sys.stderr)
        return 1
    print(f"done: {written} downloaded, {skipped} already present, "
          f"{sum(p.stat().st_size for p in out.iterdir() if p.suffix in ('.rtbw', '.rtbz')) / 1e6:.1f} MB")

    if 3 in pieces:
        probe = out / "KQvK.rtbw"
        if probe.exists():
            try:
                import chess
                with chess.syzygy.open_tablebase(str(out)) as tb:
                    board = chess.Board("k7/8/8/8/8/8/5K2/6Q1 w - - 0 1")
                    wdl = tb.probe_wdl(board)
                print(f"sanity: KQvK probe_wdl = {wdl} (expected 2)")
            except Exception as exc:              # noqa: BLE001 - informational only
                print(f"warning: KQvK sanity probe failed: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
