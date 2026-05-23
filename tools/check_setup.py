from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd


APP_DIR = Path(__file__).resolve().parents[1]
INVENTORY_PATH = APP_DIR / "inventory.csv"
MODEL_PATH = APP_DIR / "models" / "best.pt"
CLS_DATASET_PATH = APP_DIR / "datasets" / "parts_cls"
REQUIRED_COLUMNS = {"code", "name", "price", "parent_code", "parent_name", "image_path"}


def ok(message: str) -> None:
    print(f"[OK] {message}")


def warn(message: str) -> None:
    print(f"[WARN] {message}")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")


def resolve_image(path_text: str) -> Path:
    path = Path(str(path_text).strip())
    return path if path.is_absolute() else APP_DIR / path


def main() -> int:
    exit_code = 0

    if importlib.util.find_spec("streamlit"):
        ok("streamlit installed")
    else:
        fail("streamlit is not installed")
        exit_code = 1

    if importlib.util.find_spec("ultralytics"):
        ok("ultralytics installed")
    else:
        warn("ultralytics is not installed; photo recognition will not run")

    if MODEL_PATH.exists():
        ok(f"model found: {MODEL_PATH}")
        if importlib.util.find_spec("ultralytics"):
            try:
                from ultralytics import YOLO

                model = YOLO(str(MODEL_PATH))
                names = set(str(value) for value in getattr(model, "names", {}).values())
                if names:
                    ok(f"model classes: {len(names)}")
                else:
                    warn("model loaded, but no class names were found")
            except Exception as exc:
                warn(f"model exists but could not be loaded: {exc}")
    else:
        warn(f"model not found: {MODEL_PATH}")

    if not INVENTORY_PATH.exists():
        fail(f"inventory not found: {INVENTORY_PATH}")
        return 1

    df = pd.read_csv(INVENTORY_PATH, dtype=str).fillna("")
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        fail("inventory.csv missing columns: " + ", ".join(sorted(missing)))
        return 1
    ok(f"inventory columns valid, rows: {len(df)}")

    duplicated = df[df["code"].duplicated(keep=False)]["code"].tolist()
    if duplicated:
        fail("duplicated part codes: " + ", ".join(duplicated))
        exit_code = 1
    else:
        ok("part codes are unique")

    invalid_prices = []
    for _, row in df.iterrows():
        price = row["price"].strip()
        if not price:
            continue
        try:
            float(price)
        except ValueError:
            invalid_prices.append(row["code"])

    if invalid_prices:
        warn("prices are not numeric: " + ", ".join(invalid_prices))
    else:
        ok("prices are numeric or blank")

    missing_photos = []
    for _, row in df.iterrows():
        image_path = row["image_path"].strip()
        if image_path and not resolve_image(image_path).exists():
            missing_photos.append(f"{row['code']} -> {image_path}")

    if missing_photos:
        warn("missing photos:")
        for item in missing_photos:
            print(f"  - {item}")
    else:
        ok("all configured photos exist")

    train_dir = CLS_DATASET_PATH / "train"
    if train_dir.exists():
        class_counts = {
            class_dir.name: len([path for path in class_dir.iterdir() if path.is_file()])
            for class_dir in train_dir.iterdir()
            if class_dir.is_dir()
        }
        ok(f"classification training classes: {len(class_counts)}")
        low_counts = [code for code, count in class_counts.items() if count < 10]
        if low_counts:
            warn("classes with fewer than 10 training photos: " + ", ".join(low_counts[:20]))
    else:
        warn(f"classification training dataset not found: {train_dir}")

    if MODEL_PATH.exists() and importlib.util.find_spec("ultralytics"):
        model_codes = names if "names" in locals() else set()
        inventory_codes = set(df["code"].str.strip())
        missing_in_inventory = sorted(model_codes - inventory_codes)
        missing_in_model = sorted(inventory_codes - model_codes) if model_codes else []
        if missing_in_inventory:
            warn("model classes missing in inventory.csv: " + ", ".join(missing_in_inventory))
        if missing_in_model:
            warn("inventory codes missing in model classes: " + ", ".join(missing_in_model[:20]))

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
