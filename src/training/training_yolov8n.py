"""Official 2-phase YOLOv8n training script configured via JSON."""

import argparse
import json
from pathlib import Path
import sys
import time

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.optimization.quantize_int8 import export_and_quantize


def disable_heavy_blur_on_phase2(trainer) -> None:
    """Disable heavy blur/compression in Phase 2 (last close_mosaic epochs)."""
    close_m = int(trainer.args.close_mosaic or 0)
    if close_m <= 0 or trainer.epoch < (trainer.epochs - close_m):
        return
    albu = getattr(getattr(trainer, "train_loader", None), "dataset", None)
    transforms = getattr(getattr(albu, "albumentations", None), "transform", None)
    if transforms is None:
        return
    for t in getattr(transforms, "transforms", []):
        if t.__class__.__name__ in {"MotionBlur", "ImageCompression"}:
            t.p = 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Official YOLOv8n 2-phase training from JSON config.")
    parser.add_argument("--config", default="configs/train_yolov8n.json", help="Path to JSON config")
    args = parser.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    hyp = cfg["hyperparameters"]
    model = YOLO(cfg["model"])
    model.add_callback("on_train_epoch_start", disable_heavy_blur_on_phase2)

    t0 = time.perf_counter()
    model.train(
        data=cfg["data"],
        project=cfg.get("project", "runs/train"),
        name=cfg.get("name", "yolov8n_official"),
        exist_ok=True,
        **hyp,
    )
    elapsed_sec = round(time.perf_counter() - t0, 2)

    best_pt = Path(model.trainer.save_dir) / "weights" / "best.pt"
    val_res = YOLO(str(best_pt)).val(data=cfg["data"], imgsz=hyp["imgsz"], verbose=False)
    names = val_res.names
    per_class_recall = {
        names[i]: round(float(val_res.box.r[i]), 4) for i in range(len(names)) if i < len(val_res.box.r)
    }

    int8_path = None
    exp_cfg = cfg.get("export_int8", {})
    if exp_cfg.get("enabled", False):
        int8_path = str(
            export_and_quantize(
                best_pt,
                Path(exp_cfg.get("calib_dir", "data/calibration")),
                Path(exp_cfg.get("output", "runs/yolov8n_int8.onnx")),
                int(exp_cfg.get("width", 960)),
                int(exp_cfg.get("height", 544)),
            )
        )

    summary = {
        "config": args.config,
        "best_weights": str(best_pt),
        "int8_onnx": int8_path,
        "train_time_sec": elapsed_sec,
        "metrics_fp32": {
            "mAP50": round(float(val_res.box.map50), 4),
            "mAP50_95": round(float(val_res.box.map), 4),
            "precision": round(float(val_res.box.mp), 4),
            "recall": round(float(val_res.box.mr), 4),
            "per_class_recall": per_class_recall,
        },
    }
    out_path = Path(cfg.get("summary_output", "runs/yolov8n_official_summary.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved official summary: {out_path}")


if __name__ == "__main__":
    main()
