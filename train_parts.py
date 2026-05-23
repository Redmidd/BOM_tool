from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="训练配件识别 YOLO 模型")
    parser.add_argument("--data", default="datasets/parts.yaml", help="YOLO 数据集 YAML")
    parser.add_argument("--model", default="yolo11n.pt", help="预训练模型或已有权重")
    parser.add_argument("--task", choices=["detect", "classify"], default="detect", help="训练任务类型")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", default="runs/parts")
    parser.add_argument("--name", default="train")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"找不到数据集配置: {data_path}")

    model = YOLO(args.model)
    if args.task == "classify":
        model.task = "classify"
    model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()
