#!/usr/bin/env python3
"""Stage exported .pte model and 3-4 piece Syzygy tables into Android APK assets."""

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
PTE_SRC = ROOT / "mobile" / "fixtures" / "lapis_xnnpack.pte"
TB_SRC = ROOT / "assets" / "syzygy"

ANDROID_ASSETS = ROOT / "mobile" / "android" / "app" / "src" / "main" / "assets"
MODEL_DST = ANDROID_ASSETS / "model" / "lapis_xnnpack.pte"
TB_DST = ANDROID_ASSETS / "syzygy"


def is_three_or_four_piece(filename: str) -> bool:
    stem = Path(filename).stem
    sides = stem.split("v")
    if len(sides) != 2:
        return False
    total_pieces = len(sides[0]) + len(sides[1])
    return 3 <= total_pieces <= 4


def main() -> None:
    if not PTE_SRC.exists():
        raise FileNotFoundError(
            f"Missing {PTE_SRC}. Run `.venv/bin/python scripts/export_mobile.py` first."
        )

    MODEL_DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(PTE_SRC, MODEL_DST)
    print(f"Copied model -> {MODEL_DST} ({MODEL_DST.stat().st_size / (1024 * 1024):.1f} MB)")

    TB_DST.mkdir(parents=True, exist_ok=True)
    copied = 0
    total_bytes = 0
    if TB_SRC.exists():
        for f in sorted(TB_SRC.iterdir()):
            if f.suffix in {".rtbw", ".rtbz"} and is_three_or_four_piece(f.name):
                shutil.copy2(f, TB_DST / f.name)
                copied += 1
                total_bytes += f.stat().st_size

    print(f"Copied {copied} 3-4 piece Syzygy files -> {TB_DST} ({total_bytes / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()
