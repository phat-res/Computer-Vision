"""Reusable 3-Gate Evaluation Protocol outputting a comprehensive comparison JSON."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def eval_gate1_val(model_path: str, data_yaml: str, imgsz_hw: tuple[int, int]) -> dict:
    """Gate 1: mAP@50 and critical class Recall on val."""
    res = YOLO(model_path, task="detect").val(data=data_yaml, imgsz=list(imgsz_hw), conf=0.35, verbose=False)
    names = res.names
    recalls = {names[i]: round(float(res.box.r[i]), 4) for i in range(len(names)) if i < len(res.box.r)}
    return {
        "mAP50": round(float(res.box.map50), 4),
        "mAP50_95": round(float(res.box.map), 4),
        "recall_no_helmet": recalls.get("no_helmet", 0.0),
        "recall_forklift": recalls.get("forklift", 0.0),
        "per_class_recall": recalls,
    }


def eval_gate2_safe_fp(model_path: str, safe_dir: Path, imgsz_hw: tuple[int, int]) -> dict:
    """Gate 2a: False Positive rate on safe warehouse images (test_a/safe)."""
    imgs = sorted(p for p in safe_dir.glob("*.*") if p.suffix.lower() in IMG_EXTS)
    if not imgs:
        return {"total_safe": 0, "fp_images": 0, "fp_rate": 0.0}
    model = YOLO(model_path, task="detect")
    fp_imgs = 0
    for p in imgs:
        r = model.predict(str(p), imgsz=list(imgsz_hw), conf=0.35, verbose=False)[0]
        if len(r.boxes) > 0:
            fp_imgs += 1
    return {"total_safe": len(imgs), "fp_images": fp_imgs, "fp_rate": round(fp_imgs / len(imgs), 4)}


def eval_gate3_cpu_speed(onnx_path: Path, video_path: Path, max_frames: int = 200, shape: tuple[int, int] = (960, 544)) -> dict:
    """Gate 3: End-to-end ONNX Runtime CPU FPS & P50/P95 Latency on test_b video."""
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    cap = cv2.VideoCapture(str(video_path))
    latencies_ms = []

    while cap.isOpened() and len(latencies_ms) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        resized = cv2.resize(frame, shape)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        inp = np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)
        t0 = time.perf_counter()
        sess.run(None, {in_name: inp})
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    cap.release()

    if not latencies_ms:
        return {"frames": 0, "effective_fps": 0.0, "p50_ms": 0.0, "p95_ms": 0.0}
    arr = np.array(latencies_ms)
    return {
        "frames": len(latencies_ms),
        "effective_fps": round(1000.0 / float(arr.mean()), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3-Gate Model Evaluation & JSON Report.")
    parser.add_argument("--models", nargs="+", required=True, help="List of .pt or .onnx model paths")
    parser.add_argument("--data", default="data/data_training/data.yaml")
    parser.add_argument("--safe-dir", default="data/test/test_a/safe")
    parser.add_argument("--test-video", default="data/test/test_b/2018-03-07.16-50-01.16-55-01.school.G328.r13.avi")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=544)
    parser.add_argument("--output", default="runs/evaluation_report.json")
    args = parser.parse_args()

    report = {"imgsz": [args.height, args.width], "results": []}
    for m in args.models:
        p = Path(m)
        entry = {
            "model": m,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0,
            "gate1_val": eval_gate1_val(m, args.data, (args.height, args.width)),
            "gate2_safe_fp": eval_gate2_safe_fp(m, Path(args.safe_dir), (args.height, args.width)),
        }
        if p.suffix.lower() == ".onnx":
            entry["gate3_cpu_speed"] = eval_gate3_cpu_speed(p, Path(args.test_video), shape=(args.width, args.height))
        report["results"].append(entry)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved evaluation JSON: {out_path}")


if __name__ == "__main__":
    main()
