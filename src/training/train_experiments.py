"""Train and compare multiple YOLO/RT-DETR candidates, outputting a unified JSON report."""

import argparse
import json
from pathlib import Path
import time

from ultralytics import YOLO

DEFAULT_HYP = {
    "imgsz": 832,
    "epochs": 120,
    "patience": 25,
    "batch": 16,
    "optimizer": "AdamW",
    "lr0": 0.0015,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "dropout": 0.0,
    "box": 7.5,
    "cls": 0.65,
    "dfl": 1.5,
    "mosaic": 0.8,
    "close_mosaic": 15,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "flipud": 0.0,
    "hsv_h": 0.01,
    "hsv_s": 0.4,
    "hsv_v": 0.3,
}


def train_one(model_name: str, data_yaml: str, project_dir: Path, hyp: dict) -> dict:
    """Train a single model candidate and return its summary metrics."""
    run_name = Path(model_name).stem
    model = YOLO(model_name)
    t0 = time.perf_counter()
    results = model.train(data=data_yaml, project=str(project_dir), name=run_name, exist_ok=True, **hyp)
    elapsed_sec = round(time.perf_counter() - t0, 2)

    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    val_res = YOLO(str(best_pt)).val(data=data_yaml, imgsz=hyp["imgsz"], verbose=False)
    names = val_res.names
    per_class_recall = {
        names[i]: round(float(val_res.box.r[i]), 4) for i in range(len(names)) if i < len(val_res.box.r)
    }

    return {
        "model": model_name,
        "best_weights": str(best_pt),
        "weights_size_mb": round(best_pt.stat().st_size / (1024 * 1024), 2) if best_pt.exists() else 0.0,
        "train_time_sec": elapsed_sec,
        "metrics": {
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "per_class_recall": per_class_recall,
        },
        "hyperparameters": hyp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-model training & JSON comparison.")
    parser.add_argument("--models", nargs="+", default=["yolo11n.pt", "yolo11s.pt", "yolov8n.pt"])
    parser.add_argument("--data", default="data/data_training/data.yaml")
    parser.add_argument("--epochs", type=int, default=DEFAULT_HYP["epochs"])
    parser.add_argument("--imgsz", type=int, default=DEFAULT_HYP["imgsz"])
    parser.add_argument("--batch", type=int, default=DEFAULT_HYP["batch"])
    parser.add_argument("--output", default="runs/experiments_summary.json")
    args = parser.parse_args()

    hyp = {**DEFAULT_HYP, "epochs": args.epochs, "imgsz": args.imgsz, "batch": args.batch}
    project_dir = Path("runs/train")
    summary = {"data": args.data, "candidates": []}

    for m in args.models:
        summary["candidates"].append(train_one(m, args.data, project_dir, hyp))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved training comparison JSON: {out_path}")


if __name__ == "__main__":
    main()
