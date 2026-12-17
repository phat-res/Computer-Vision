# Thống kê Chi tiết Toàn bộ Các Tập Dữ liệu — WareGuard Edge

> **Ngày cập nhật:** 2026-12-18  
> **Script trích xuất số liệu:** `src/preprocessing/dataset_stats.py`

---

## 1. Tổng quan Các Tập Dữ liệu Đã Chia

| Tập dữ liệu | Đường dẫn | Nguồn gốc | Số lượng | Dung lượng | Công dụng chính |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **`train`** | `data/data_split/images/train/` | `Construction-PPE` + `NVIDIA Warehouse` + `Warehouse Safety (safe)` | **1,205 ảnh** | **571.95 MB** | Huấn luyện **YOLOv11n** (5 lớp) + học ảnh nền giảm False Positives |
| **`val`** | `data/data_split/images/val/` | `Construction-PPE` + `NVIDIA Warehouse` + `Warehouse Safety (safe)` | **348 ảnh** | **148.72 MB** | Đánh giá `mAP@50`, `mAP@50-95`, `Recall` từng lớp, chỉnh ngưỡng `conf`/`NMS` |
| **`calibration`** | `data/calibration/` | Rút ngẫu nhiên từ tập `train` (`seed=42`) | **300 ảnh** | **141.18 MB** | Hiệu chuẩn dải kích hoạt cho nén **Static PTQ INT8** (ONNX Runtime) |
| **`test_a`** | `data/test/test_a/` | `Warehouse Safety Hazard (test)` | **186 ảnh** | **23.87 MB** | Kiểm thử sự cố kho vận mở rộng (**YOLO-World**) & kiểm tra báo động giả |
| **`test_b`** | `data/test/test_b/` | `MEVA` (`s3://mevadata-public-01`) | **1 video** (9,002 frames) | **137.26 MB** | Kiểm thử **Golden Real-World (OOD)**: `FPS`, `Latency`, `ByteTrack`, `ROI` |

---

## 2. Thống kê Chi tiết Tập `train` & `val` (`data/data_split/`)

### 2.1. Phân bố theo nguồn dữ liệu & tỷ lệ

| Nguồn dữ liệu | `train` (1,205 ảnh) | `val` (348 ảnh) | Ghi chú |
| :--- | :---: | :---: | :--- |
| **`Construction-PPE`** (`ppe_`) | **800** (66.4%) | **200** (57.5%) | Ảnh thực tế, đã lọc 12 lớp → 5 lớp mục tiêu |
| **`NVIDIA Warehouse`** (`nv_`) | **200** (16.6%) | **100** (28.7%) | Ảnh trích 1 FPS từ `nearmiss-artifacts-00000.tar`, chia theo `run_id` |
| **`Warehouse Safety`** (`safe_`) | **205** (17.0%) | **48** (13.8%) | Ảnh nền kho an toàn (`.txt` rỗng `0 byte`) |
| **Số file nhãn rỗng (Background)** | **219** | **60** | Gồm ảnh `safe_` và một số frame không có đối tượng mục tiêu |

### 2.2. Số lượng Bounding Box theo từng Class

| Class ID | Tên lớp | `train` (Boxes) | Tỷ lệ `train` | `val` (Boxes) | Tỷ lệ `val` |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | `person` | **2,148** | 36.9% | **569** | 39.1% |
| `1` | `forklift` | **275** | 4.7% | **73** | 5.0% |
| `2` | `helmet` | **1,282** | 22.0% | **294** | 20.2% |
| `3` | `no_helmet` | **634** | 10.9% | **179** | 12.3% |
| `4` | `vest` | **1,476** | 25.4% | **340** | 23.4% |
| **Tổng** | **5 lớp** | **5,815** | **100%** | **1,455** | **100%** |

### 2.3. Độ phân giải ảnh phổ biến (Top 5)

* **`train`:** `2048×1360` (294 ảnh), `1920×1080` (200 ảnh), `1024×571` (117 ảnh), `2048×1152` (113 ảnh), `1360×2048` (113 ảnh).
* **`val`:** `1920×1080` (100 ảnh), `2048×1360` (67 ảnh), `2048×2048` (29 ảnh), `2048×1152` (28 ảnh), `1360×2048` (28 ảnh).

---

## 3. Thống kê Tập `calibration` (`data/calibration/`)

* **Tổng số ảnh:** **300 ảnh** (**141.18 MB**).
* **Phân bố nguồn:** `ppe_` **192 ảnh** (64.0%), `nv_` **57 ảnh** (19.0%), `safe_` **51 ảnh** (17.0%).
* **Công dụng:** Làm dữ liệu đầu vào cho `src/optimization/quantize_int8.py` để tính ngưỡng scale/zero-point khi nén model sang INT8.

---

## 4. Thống kê Tập `test` (`data/test/`)

### 4.1. `test_a` (`data/test/test_a/` — 186 ảnh, 23.87 MB)
Phân bố theo 5 thư mục sự cố kho vận:
* `safe`: **48 ảnh**
* `obstacle`: **44 ảnh**
* `spill`: **43 ảnh**
* `forklift_violation`: **30 ảnh**
* `improper_stacking`: **21 ảnh**

### 4.2. `test_b` (`data/test/test_b/` — 137.26 MB)
* **File:** `2018-03-07.16-50-00.16-55-00.admin.G329.r13.avi`
* **Thông số:** `1920×1072`, `30.0 FPS`, `9,002 frames` (~**300.1 giây** / 5 phút).
