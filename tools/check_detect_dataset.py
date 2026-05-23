from __future__ import annotations

from pathlib import Path

import yaml


APP_DIR = Path(__file__).resolve().parents[1]
DATA_YAML = APP_DIR / "datasets" / "parts.yaml"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ok(message: str) -> None:
    print(f"[OK] {message}")


def warn(message: str) -> None:
    print(f"[WARN] {message}")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")


def load_config() -> dict:
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Missing dataset config: {DATA_YAML}")
    return yaml.safe_load(DATA_YAML.read_text(encoding="utf-8"))


def image_files(path: Path) -> list[Path]:
    if not path.exists():
        return []
    return sorted(file for file in path.rglob("*") if file.suffix.lower() in IMAGE_SUFFIXES)


def label_path_for(image_path: Path, images_root: Path, labels_root: Path) -> Path:
    relative = image_path.relative_to(images_root)
    return (labels_root / relative).with_suffix(".txt")


def check_split(name: str, dataset_root: Path, image_dir: str, names: dict[int, str]) -> int:
    exit_code = 0
    images_root = dataset_root / image_dir
    labels_root = dataset_root / image_dir.replace("images", "labels", 1)
    images = image_files(images_root)

    if not images:
        fail(f"{name}: no images found in {images_root}")
        return 1

    ok(f"{name}: images found: {len(images)}")
    missing_labels = []
    invalid_labels = []
    seen_class_ids: set[int] = set()

    for image in images:
        label_path = label_path_for(image, images_root, labels_root)
        if not label_path.exists():
            missing_labels.append(str(image.relative_to(dataset_root)))
            continue

        for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            values = line.split()
            if len(values) != 5:
                invalid_labels.append(f"{label_path}:{line_number} expected 5 values")
                continue
            try:
                class_id = int(values[0])
                coords = [float(value) for value in values[1:]]
            except ValueError:
                invalid_labels.append(f"{label_path}:{line_number} contains non-numeric values")
                continue
            if class_id not in names:
                invalid_labels.append(f"{label_path}:{line_number} unknown class id {class_id}")
            if any(value < 0 or value > 1 for value in coords):
                invalid_labels.append(f"{label_path}:{line_number} box values must be 0-1")
            seen_class_ids.add(class_id)

    if missing_labels:
        warn(f"{name}: images missing labels: {len(missing_labels)}")
        for item in missing_labels[:20]:
            print(f"  - {item}")

    if invalid_labels:
        fail(f"{name}: invalid label lines: {len(invalid_labels)}")
        for item in invalid_labels[:20]:
            print(f"  - {item}")
        exit_code = 1
    else:
        ok(f"{name}: label format valid")

    missing_classes = sorted(set(names) - seen_class_ids)
    if missing_classes:
        warn(f"{name}: classes not seen in labels: {missing_classes}")

    return exit_code


def main() -> int:
    config = load_config()
    dataset_root = (APP_DIR / config.get("path", "")).resolve()
    names_raw = config.get("names", {})
    names = {int(key): str(value) for key, value in names_raw.items()}

    if not names:
        fail("No class names found in datasets/parts.yaml")
        return 1

    ok(f"classes: {len(names)}")
    for class_id, code in sorted(names.items()):
        print(f"  {class_id}: {code}")

    exit_code = 0
    exit_code |= check_split("train", dataset_root, config.get("train", "images/train"), names)
    exit_code |= check_split("val", dataset_root, config.get("val", "images/val"), names)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
