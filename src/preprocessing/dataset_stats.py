"""Compute exact descriptive statistics for all datasets in data/."""

from collections import Counter
import json
from pathlib import Path

import cv2

NAMES = {0: "person", 1: "forklift", 2: "helmet", 3: "no_helmet", 4: "vest"}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def scan_yolo_split(split_dir_img: Path, split_dir_lbl: Path) -> dict:
    """Scan a YOLO split for image sizes, source breakdown, and class box counts."""
    imgs = sorted(p for p in split_dir_img.glob("*.*") if p.suffix.lower() in IMG_EXTS)
    total_bytes = sum(p.stat().st_size for p in imgs)
    sources = Counter()
    resolutions = Counter()
    cls_counts = Counter()
    bbox_sizes = Counter()
    empty_lbls = 0

    for p in imgs:
        prefix = p.name.split("_")[0]
        sources[prefix] += 1
        im = cv2.imread(str(p))
        if im is not None:
            h, w = im.shape[:2]
            resolutions[(w, h)] += 1
        lbl = split_dir_lbl / f"{p.stem}.txt"
        if lbl.exists():
            lines = [ln.strip() for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                empty_lbls += 1
            for ln in lines:
                parts = ln.split()
                cid = int(parts[0])
                cls_counts[NAMES.get(cid, str(cid))] += 1
                if len(parts) >= 5:
                    area = float(parts[3]) * float(parts[4])
                    bucket = "small" if area < 0.0025 else ("medium" if area < 0.0225 else "large")
                    bbox_sizes[bucket] += 1

    return {
        "images": len(imgs),
        "size_mb": round(total_bytes / (1024 * 1024), 2),
        "sources": dict(sources),
        "empty_labels": empty_lbls,
        "total_boxes": sum(cls_counts.values()),
        "class_boxes": dict(cls_counts),
        "bbox_size_dist": dict(bbox_sizes),
        "top_resolutions": [(f"{w}x{h}", c) for (w, h), c in resolutions.most_common(5)],
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    out = {}

    for sp in ("train", "val"):
        out[sp] = scan_yolo_split(root / "data" / "data_split" / "images" / sp, root / "data" / "data_split" / "labels" / sp)

    cal_imgs = [p for p in (root / "data" / "calibration").glob("*.*") if p.suffix.lower() in IMG_EXTS]
    cal_src = Counter(p.name.split("_")[0] for p in cal_imgs)
    out["calibration"] = {
        "images": len(cal_imgs),
        "size_mb": round(sum(p.stat().st_size for p in cal_imgs) / (1024 * 1024), 2),
        "sources": dict(cal_src),
    }

    ta_root = root / "data" / "test" / "test_a"
    ta_classes = {}
    ta_bytes = 0
    for d in sorted(p for p in ta_root.iterdir() if p.is_dir()):
        files = [p for p in d.glob("*.*") if p.suffix.lower() in IMG_EXTS]
        ta_classes[d.name] = len(files)
        ta_bytes += sum(p.stat().st_size for p in files)
    out["test_a"] = {"images": sum(ta_classes.values()), "size_mb": round(ta_bytes / (1024 * 1024), 2), "classes": ta_classes}

    tb_vids = list((root / "data" / "test" / "test_b").glob("*.avi"))
    tb_info = []
    for v in tb_vids:
        cap = cv2.VideoCapture(str(v))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        tb_info.append({
            "file": v.name,
            "size_mb": round(v.stat().st_size / (1024 * 1024), 2),
            "resolution": f"{w}x{h}",
            "fps": round(fps, 2),
            "frames": frames,
            "duration_sec": round(frames / fps, 1) if fps else 0,
        })
    out["test_b"] = tb_info

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
