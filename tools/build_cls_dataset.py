from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd


APP_DIR = Path(__file__).resolve().parents[1]
INVENTORY_PATH = APP_DIR / "inventory.csv"
OUTPUT_DIR = APP_DIR / "datasets" / "parts_cls"
REQUIRED_COLUMNS = {"code", "image_path"}


def resolve_image(path_text: str) -> Path:
    path = Path(str(path_text).strip())
    return path if path.is_absolute() else APP_DIR / path


def safe_dirname(value: str) -> str:
    return "".join(char if char.isalnum() or char in "._-" else "_" for char in value.strip()) or "part"


def copy_photo(source: Path, target_dir: Path, index: int) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{index:04d}{source.suffix.lower() or '.jpg'}"
    shutil.copy2(source, target)


def main() -> int:
    parser = argparse.ArgumentParser(description="从 inventory.csv 的照片生成 YOLO 分类训练集")
    parser.add_argument("--output", default=str(OUTPUT_DIR), help="输出目录")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    output_dir = Path(args.output)
    df = pd.read_csv(INVENTORY_PATH, dtype=str).fillna("")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise SystemExit("inventory.csv missing columns: " + ", ".join(sorted(missing)))

    rows = []
    for _, row in df.iterrows():
        code = row["code"].strip()
        image_path = row["image_path"].strip()
        if not code or not image_path:
            continue
        source = resolve_image(image_path)
        if source.exists():
            rows.append((code, source))

    if not rows:
        raise SystemExit("No usable photos found in inventory.csv")

    random.seed(args.seed)
    by_code: dict[str, list[Path]] = {}
    for code, source in rows:
        by_code.setdefault(code, []).append(source)

    copied = 0
    for code, sources in by_code.items():
        random.shuffle(sources)
        val_count = max(1, round(len(sources) * args.val_ratio)) if len(sources) > 1 else 0
        split_at = len(sources) - val_count
        for index, source in enumerate(sources[:split_at], start=1):
            copy_photo(source, output_dir / "train" / safe_dirname(code), index)
            copied += 1
        for index, source in enumerate(sources[split_at:], start=1):
            split = "val" if val_count else "train"
            copy_photo(source, output_dir / split / safe_dirname(code), index)
            copied += 1

    print(f"Created classification dataset at {output_dir}")
    print(f"Classes: {len(by_code)}")
    print(f"Images: {copied}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
