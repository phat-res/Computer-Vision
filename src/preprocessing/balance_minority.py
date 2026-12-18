"""Offline minority-class balancing into data/data_training/ per data_augmentation.md."""

from collections import Counter
from pathlib import Path
import random
import shutil

import cv2
import numpy as np

NAMES = {0: "person", 1: "forklift", 2: "helmet", 3: "no_helmet", 4: "vest"}
MIN_CLASSES = {1, 3}  # forklift, no_helmet
MAJ_CLASSES = {0, 2, 4}  # person, helmet, vest


def read_yolo_boxes(lbl_path: Path) -> list[tuple[int, float, float, float, float]]:
    """Read YOLO normalized boxes from .txt."""
    boxes = []
    if not lbl_path.exists():
        return boxes
    for ln in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = ln.strip().split()
        if len(parts) >= 5:
            boxes.append((int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return boxes


def score_image(boxes: list[tuple[int, float, float, float, float]], target_cls: int, alpha: float = 0.5) -> float:
    """Compute Balancing Efficiency Score(i) for target minority class."""
    n_target = sum(1 for b in boxes if b[0] == target_cls)
    if n_target == 0:
        return 0.0
    n_maj = sum(1 for b in boxes if b[0] in MAJ_CLASSES)
    return n_target / (1.0 + alpha * n_maj)


def augment_offline(
    img: np.ndarray,
    boxes: list[tuple[int, float, float, float, float]],
    rng: random.Random,
    min_vis: float = 0.40,
    min_area: float = 64.0,
) -> tuple[np.ndarray, list[tuple[int, float, float, float, float]]]:
    """Apply HorizontalFlip (p=0.5) + Affine (translate ±6%, scale 0.9-1.1, rotate ±4°) + BBox Sanity Gate."""
    h, w = img.shape[:2]
    # Convert normalized YOLO to pixel xyxy
    xyxy = []
    for cid, xc, yc, bw, bh in boxes:
        x1 = (xc - bw / 2.0) * w
        y1 = (yc - bh / 2.0) * h
        x2 = (xc + bw / 2.0) * w
        y2 = (yc + bh / 2.0) * h
        xyxy.append([cid, x1, y1, x2, y2, max(1.0, (x2 - x1) * (y2 - y1))])

    # 1. HorizontalFlip p=0.5
    if rng.random() < 0.5:
        img = cv2.flip(img, 1)
        for b in xyxy:
            b[1], b[3] = w - b[3], w - b[1]

    # 2. Affine: translate ±6%, scale 0.90..1.10, rotate ±4 deg
    angle = rng.uniform(-4.0, 4.0)
    scale = rng.uniform(0.90, 1.10)
    tx = rng.uniform(-0.06, 0.06) * w
    ty = rng.uniform(-0.06, 0.06) * h
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    img_aug = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))

    # 3. Transform boxes & apply BBox Sanity Gate
    out_boxes = []
    for cid, x1, y1, x2, y2, orig_area in xyxy:
        pts = np.array([[x1, y1, 1.0], [x2, y1, 1.0], [x2, y2, 1.0], [x1, y2, 1.0]])
        tpts = (M @ pts.T).T
        nx1 = float(np.clip(tpts[:, 0].min(), 0.0, w))
        ny1 = float(np.clip(tpts[:, 1].min(), 0.0, h))
        nx2 = float(np.clip(tpts[:, 0].max(), 0.0, w))
        ny2 = float(np.clip(tpts[:, 1].max(), 0.0, h))
        new_area = max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1)
        if new_area < min_area or (new_area / orig_area) < min_vis:
            continue
        out_boxes.append((cid, (nx1 + nx2) / (2.0 * w), (ny1 + ny2) / (2.0 * h), (nx2 - nx1) / w, (ny2 - ny1) / h))

    return img_aug, out_boxes


def main() -> None:
    root = Path(__file__).resolve().parent.parent.parent
    src_root = root / "data" / "data_split"
    dst_root = root / "data" / "data_training"
    rng = random.Random(42)

    # Copy base train & val
    for sp in ("train", "val"):
        (dst_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (dst_root / "labels" / sp).mkdir(parents=True, exist_ok=True)
        for p in (src_root / "images" / sp).glob("*.*"):
            shutil.copy2(p, dst_root / "images" / sp / p.name)
        for p in (src_root / "labels" / sp).glob("*.txt"):
            shutil.copy2(p, dst_root / "labels" / sp / p.name)

    # Score train images for forklift (1) and no_helmet (3)
    tr_imgs = sorted((src_root / "images" / "train").glob("*.*"))
    tr_lbls = src_root / "labels" / "train"
    fl_cands, nh_cands = [], []
    for p in tr_imgs:
        boxes = read_yolo_boxes(tr_lbls / f"{p.stem}.txt")
        s_fl = score_image(boxes, 1)
        s_nh = score_image(boxes, 3)
        if s_fl > 0:
            fl_cands.append((s_fl, p, boxes))
        if s_nh > 0:
            nh_cands.append((s_nh, p, boxes))

    fl_cands.sort(key=lambda x: x[0], reverse=True)
    nh_cands.sort(key=lambda x: x[0], reverse=True)

    for tag, cands, target_n in (("aug_fl", fl_cands, 350), ("aug_nh", nh_cands, 200)):
        selected = cands[:target_n]
        for idx, (_, img_path, boxes) in enumerate(selected):
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            img_aug, out_boxes = augment_offline(img, boxes, rng)
            stem = f"{tag}_{idx:04d}"
            cv2.imwrite(str(dst_root / "images" / "train" / f"{stem}.jpg"), img_aug)
            (dst_root / "labels" / "train" / f"{stem}.txt").write_text(
                "\n".join(f"{c} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}" for c, xc, yc, bw, bh in out_boxes)
                + ("\n" if out_boxes else ""),
                encoding="utf-8",
            )
        print(f"Generated {len(selected)} images for {tag}")

    # Write data.yaml
    yaml_lines = [
        f"path: {dst_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(NAMES)}",
        "names:",
    ] + [f"  {k}: {v}" for k, v in NAMES.items()]
    (dst_root / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    # Summary
    cls_cnt = Counter()
    tr_files = list((dst_root / "labels" / "train").glob("*.txt"))
    for lp in tr_files:
        for b in read_yolo_boxes(lp):
            cls_cnt[NAMES[b[0]]] += 1
    print(f"data_training train: {len(tr_files)} images, {sum(cls_cnt.values())} boxes -> {dict(cls_cnt)}")


if __name__ == "__main__":
    main()
