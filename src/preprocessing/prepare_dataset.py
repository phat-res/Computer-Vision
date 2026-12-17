"""Filter unnecessary classes and build unified YOLO dataset in data/data_split/."""

import json
from pathlib import Path
import random
import shutil
import tarfile
import tempfile

import cv2

# Target classes: 0: person, 1: forklift, 2: helmet, 3: no_helmet, 4: vest
PPE_CLASS_MAP = {5: 0, 10: 1, 0: 2, 6: 3, 2: 4}
NV_CLASS_MAP = {"character": 0, "forklift": 1}
TARGET_NAMES = {0: "person", 1: "forklift", 2: "helmet", 3: "no_helmet", 4: "vest"}


def filter_and_copy_ppe(ppe_root: Path, out_root: Path) -> dict[str, int]:
    """Remap Construction-PPE labels to 5 target classes and copy to data_split."""
    stats = {}
    for split in ("train", "val"):
        img_src = ppe_root / "images" / split
        lbl_src = ppe_root / "labels" / split
        img_dst = out_root / "images" / split
        lbl_dst = out_root / "labels" / split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        count = 0
        for img_path in sorted(img_src.glob("*.*")):
            lbl_path = lbl_src / f"{img_path.stem}.txt"
            kept_lines = []
            if lbl_path.exists():
                for line in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if not parts:
                        continue
                    old_cls = int(parts[0])
                    if old_cls in PPE_CLASS_MAP:
                        kept_lines.append(f"{PPE_CLASS_MAP[old_cls]} {' '.join(parts[1:])}")

            shutil.copy2(img_path, img_dst / f"ppe_{img_path.name}")
            (lbl_dst / f"ppe_{img_path.stem}.txt").write_text(
                "\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8"
            )
            count += 1
        stats[f"ppe_{split}"] = count
    return stats


def add_safe_backgrounds(ws_root: Path, out_root: Path) -> dict[str, int]:
    """Copy Warehouse-Safety 'safe' images as empty-label background samples."""
    stats = {}
    for src_split, dst_split in (("train", "train"), ("test", "val")):
        safe_dir = ws_root / src_split / "safe"
        if not safe_dir.exists():
            continue
        img_dst = out_root / "images" / dst_split
        lbl_dst = out_root / "labels" / dst_split
        img_dst.mkdir(parents=True, exist_ok=True)
        lbl_dst.mkdir(parents=True, exist_ok=True)

        count = 0
        for img_path in sorted(safe_dir.glob("*.*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            shutil.copy2(img_path, img_dst / f"safe_{img_path.name}")
            (lbl_dst / f"safe_{img_path.stem}.txt").write_text("", encoding="utf-8")
            count += 1
        stats[f"safe_{dst_split}"] = count
    return stats


def extract_nvidia_warehouse(
    tar_path: Path, out_root: Path, max_clips: int = 30, frame_step: int = 30
) -> dict[str, int]:
    """Sample frames + 2D bboxes from NVIDIA Warehouse .tar, split 70/15/15 by run_id."""
    if not tar_path.exists():
        return {}

    for sp in ("train", "val", "test_a"):
        (out_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    stats = {"nv_train": 0, "nv_val": 0, "nv_test_a": 0}
    with tarfile.open(tar_path, "r") as tf:
        members = {m.name: m for m in tf if m.name.endswith((".rgb.mp4", ".object_detection.jsonl"))}
        stems = sorted(
            {n[: -len(".rgb.mp4")] for n in members if n.endswith(".rgb.mp4")}
            & {n[: -len(".object_detection.jsonl")] for n in members if n.endswith(".object_detection.jsonl")}
        )[:max_clips]

        # Group by run_id (part before '.ceiling_' or '.eye_') to prevent leakage
        runs = sorted({s.split(".")[0] for s in stems})
        n_tr = max(1, int(len(runs) * 0.70))
        n_va = max(1, int(len(runs) * 0.15))
        run_to_split = {
            r: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test_a")
            for i, r in enumerate(runs)
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            for stem in stems:
                split = run_to_split[stem.split(".")[0]]
                mp4_tmp = Path(tmpdir) / "clip.mp4"
                mp4_tmp.write_bytes(tf.extractfile(members[f"{stem}.rgb.mp4"]).read())
                jsonl_lines = tf.extractfile(members[f"{stem}.object_detection.jsonl"]).read().decode("utf-8").splitlines()

                cap = cv2.VideoCapture(str(mp4_tmp))
                idx = 0
                while cap.isOpened():
                    ret, frame = cap.read()
                    if not ret or idx >= len(jsonl_lines):
                        break
                    if idx % frame_step == 0:
                        h, w = frame.shape[:2]
                        objs = json.loads(jsonl_lines[idx]).get("agents", {})
                        yolo_lines = []
                        for ag in objs.values():
                            cls_name = ag.get("label", {}).get("class", "").lower()
                            if cls_name not in NV_CLASS_MAP:
                                continue
                            bb = ag.get("annotators", {}).get("bounding_box_2d_tight_fast")
                            if not bb:
                                continue
                            bw = max(0.0, (bb["x_max"] - bb["x_min"]) / w)
                            bh = max(0.0, (bb["y_max"] - bb["y_min"]) / h)
                            if bw <= 0 or bh <= 0:
                                continue
                            xc = (bb["x_min"] + bb["x_max"]) / (2.0 * w)
                            yc = (bb["y_min"] + bb["y_max"]) / (2.0 * h)
                            yolo_lines.append(f"{NV_CLASS_MAP[cls_name]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                        tag = f"nv_{stem.replace('.', '_')}_f{idx:05d}"
                        cv2.imwrite(str(out_root / "images" / split / f"{tag}.jpg"), frame)
                        (out_root / "labels" / split / f"{tag}.txt").write_text(
                            "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
                        )
                        stats[f"nv_{split}"] += 1
                    idx += 1
                cap.release()
    return stats


def build_calibration_set(out_root: Path, cal_root: Path, n: int = 300) -> int:
    """Sample n images from Train into data/calibration/ for INT8 PTQ."""
    cal_root.mkdir(parents=True, exist_ok=True)
    train_imgs = sorted((out_root / "images" / "train").glob("*.*"))
    rng = random.Random(42)
    sample = rng.sample(train_imgs, min(n, len(train_imgs)))
    for p in sample:
        shutil.copy2(p, cal_root / p.name)
    return len(sample)


def write_data_yaml(out_root: Path) -> None:
    """Write YOLOv11 data.yaml for data_split."""
    lines = [
        f"path: {out_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "test: images/test_a",
        f"nc: {len(TARGET_NAMES)}",
        "names:",
    ] + [f"  {k}: {v}" for k, v in TARGET_NAMES.items()]
    (out_root / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    ppe_root = root / "data" / "raw_data" / "construction-ppe" / "construction-ppe"
    ws_root = root / "data" / "raw_data" / "warehouse-safety"
    nv_tar = root / "data" / "raw_data" / "nvidia-warehouse" / "artifacts" / "forklift_human_nearmiss" / "nearmiss-artifacts-00000.tar"
    out_root = root / "data" / "data_split"
    cal_root = root / "data" / "calibration"

    stats = {}
    if ppe_root.exists():
        stats.update(filter_and_copy_ppe(ppe_root, out_root))
    if ws_root.exists():
        stats.update(add_safe_backgrounds(ws_root, out_root))
    if nv_tar.exists():
        stats.update(extract_nvidia_warehouse(nv_tar, out_root, max_clips=30, frame_step=30))
    stats["calibration"] = build_calibration_set(out_root, cal_root, n=300)
    write_data_yaml(out_root)

    for split in ("train", "val", "test_a"):
        n_img = len(list((out_root / "images" / split).glob("*.*")))
        n_lbl = len(list((out_root / "labels" / split).glob("*.txt")))
        assert n_img == n_lbl, f"Mismatch in {split}: {n_img} != {n_lbl}"
        print(f"{split}: {n_img} images, {n_lbl} labels")
    print("Details:", stats)
    print("Created:", out_root / "data.yaml")


if __name__ == "__main__":
    main()
