# Thống kê Chi tiết Toàn bộ Các Tập Dữ liệu — WareGuard Edge

> **Ngày cập nhật:** 2026-12-18  
> **Script trích xuất số liệu:** `src/preprocessing/dataset_stats.py`

---

## 1. Tổng quan Các Tập Dữ liệu Đã Chia

| Tập dữ liệu | Đường dẫn | Nguồn gốc | Số lượng | Dung lượng | Công dụng chính |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`train`** | `data/data_split/images/train/` | `Construction-PPE` + `NVIDIA Warehouse` + `Warehouse Safety (safe)` + `forklift-real` | **1,500 ảnh** | **585.43 MB** | Huấn luyện **YOLOv11n** (5 lớp) + học ảnh nền giảm False Positives |
| **`val`** | `data/data_split/images/val/` | `Construction-PPE` + `NVIDIA Warehouse` + `Warehouse Safety (safe)` + `forklift-real` | **432 ảnh** | **152.47 MB** | Đánh giá `mAP@50`, `mAP@50-95`, `Recall` từng lớp, chỉnh ngưỡng `conf`/`NMS` |
| **`calibration`** | `data/calibration/` | Rút ngẫu nhiên từ tập `train` (`seed=42`) | **300 ảnh** | **141.18 MB** | Hiệu chuẩn dải kích hoạt cho nén **Static PTQ INT8** (ONNX Runtime) |
| **`test_a`** | `data/test/test_a/` | `Warehouse Safety Hazard (test)` | **186 ảnh** | **23.87 MB** | Kiểm thử sự cố kho vận mở rộng (**YOLO-World**) & kiểm tra báo động giả |
| **`test_b`** | `data/test/test_b/` | `MEVA` (`school.G328`) + 3 clip `NVIDIA Warehouse` + `forklift_samples` (20 ảnh) | **4 video + 20 ảnh** | **~139 MB** | Kiểm thử **Golden Real-World (OOD)**: `FPS`, `Latency`, `ByteTrack`, `ROI` |

---

## 2. Thống kê Chi tiết Tập `train` & `val` (`data/data_split/`)

### 2.1. Phân bố theo nguồn dữ liệu & tỷ lệ

| Nguồn dữ liệu | `train` (1,500 ảnh) | `val` (432 ảnh) | Ghi chú |
| :--- | :---: | :---: | :--- |
| **`Construction-PPE`** (`ppe_`) | **800** (53.3%) | **200** (46.3%) | Ảnh thực tế, đã lọc 12 lớp → 5 lớp mục tiêu |
| **`forklift-real`** (`fl_`) | **295** (19.7%) | **84** (19.4%) | Ảnh thực tế vận hành xe nâng trong kho |
| **`NVIDIA Warehouse`** (`nv_`) | **200** (13.3%) | **100** (23.1%) | Ảnh trích 1 FPS từ `nearmiss-artifacts-00000.tar`, chia theo `run_id` |
| **`Warehouse Safety`** (`safe_`) | **205** (13.7%) | **48** (11.1%) | Ảnh nền kho an toàn (`.txt` rỗng `0 byte`) |
| **Số file nhãn rỗng (Background)** | **220** | **60** | Gồm ảnh `safe_` và một số frame không có đối tượng mục tiêu |

### 2.2. Số lượng Bounding Box theo từng Class

| Class ID | Tên lớp | `train` (Boxes) | Tỷ lệ `train` | `val` (Boxes) | Tỷ lệ `val` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | `person` | **2,444** | 38.0% | **644** | 39.6% |
| `1` | `forklift` | **594** | 9.2% | **169** | 10.4% |
| `2` | `helmet` | **1,282** | 19.9% | **294** | 18.1% |
| `3` | `no_helmet` | **634** | 9.9% | **179** | 11.0% |
| `4` | `vest` | **1,476** | 23.0% | **340** | 20.9% |
| **Tổng** | **5 lớp** | **6,430** | **100%** | **1,626** | **100%** |

### 2.3. Độ phân giải ảnh phổ biến (Top 5)

* **`train`:** `2048×1360` (294 ảnh), `1920×1080` (200 ảnh), `500×375` (130 ảnh), `1024×571` (117 ảnh), `2048×1152` (113 ảnh).
* **`val`:** `1920×1080` (100 ảnh), `2048×1360` (67 ảnh), `500×375` (33 ảnh), `2048×2048` (29 ảnh), `2048×1152` (28 ảnh).

### 2.4. Phân bố kích thước Bounding Box (theo diện tích chuẩn hóa ở mốc 640×640)

| Nhóm kích thước | Ngưỡng diện tích | `train` (6,430 boxes) | `val` (1,626 boxes) |
| :--- | :--- | :---: | :---: |
| **Small** | `< 32×32` (`area < 0.0025`) | **2,011** (31.3%) | **465** (28.6%) |
| **Medium** | `32×32 .. 96×96` (`0.0025 ≤ area < 0.0225`) | **1,819** (28.3%) | **482** (29.6%) |
| **Large** | `≥ 96×96` (`area ≥ 0.0225`) | **2,600** (40.4%) | **679** (41.8%) |

---

## 3. Thống kê Tập `calibration` (`data/calibration/`)

* **Tổng số ảnh:** **300 ảnh** (**141.18 MB**).
* **Phân bố nguồn:** `ppe_` **192 ảnh** (64.0%), `nv_` **57 ảnh** (19.0%), `safe_` **51 ảnh** (17.0%).
* **Công dụng:** Làm dữ liệu đầu vào cho `src/optimization/quantize_int8.py` để tính ngưỡng scale/zero-point khi nén model sang INT8.

---

## 4. Thống kê Tập `test` (`data/test/`)

### 4.1. `test_a` (`data/test/test_a/` — 186 ảnh, 23.87 MB)
* `safe`: **48 ảnh**, `obstacle`: **44 ảnh**, `spill`: **43 ảnh**, `forklift_violation`: **30 ảnh**, `improper_stacking`: **21 ảnh**.

### 4.2. `test_b` (`data/test/test_b/`)
* **MEVA CCTV (`2018-03-07.16-50-01.16-55-01.school.G328.r13.avi`):** `1920×1072`, `30.0 FPS`, `9,000 frames` (**90.09 MB**).
* **3 clip kho bãi (`NVIDIA Warehouse`):** `warehouse_1..3` (**49.39 MB**).
* **`forklift_samples/`:** **20 ảnh** mẫu thực tế từ `forklift-real`.
