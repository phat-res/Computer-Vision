# Báo cáo Tổng hợp Dữ liệu — WareGuard Edge

> **Ngày lập:** 2026-12-17  
> **Thư mục dữ liệu:** `data/` (đã cấu hình bỏ qua trong `.gitignore`)

---

## 1. Tổng quan 4 Bộ Dữ liệu Hiện có

| STT | Bộ dữ liệu | Đường dẫn | Nguồn gốc | Vai trò trong dự án | Trạng thái nhãn |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **`Construction-PPE`** | `data/construction-ppe/construction-ppe/` | Ultralytics (`CC BY 4.0`) | Huấn luyện & kiểm thử **sim-to-real** cho người, xe nâng, đồ bảo hộ | **Đã có YOLO `.txt`** |
| 2 | **`NVIDIA Warehouse`** | `data/nvidia-warehouse/artifacts/forklift_human_nearmiss/nearmiss-artifacts-00000.tar` | `nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes` (`OpenMDW 1.1`) | Huấn luyện ca hiếm (`forklift_human_nearmiss`) đa góc nhìn CCTV | **Đã có 2D bbox JSONL** (cần convert sang `.txt`) |
| 3 | **`Warehouse Safety Hazard`** | `data/warehouse-safety/` | `sakthizz/warehouse-safety-hazard-dataset` (thay thế `NVIDIA Event-Videos`) | Bổ sung ảnh thực tế các sự cố kho vận & negative samples | **Đã có nhãn phân loại theo thư mục + JSONL** |
| 4 | **`Test B (MEVA)`** | `data/test-b-meva/` | AWS S3 `s3://mevadata-public-01/` (`CC BY 4.0`) | Tập **Golden Real-World (OOD)** đóng băng để đo `sim-to-real gap` | **Chưa có file nhãn** (mới có video `.avi`) |

---

## 2. Chi tiết Từng Bộ Dữ liệu

### 2.1. `Construction-PPE`
* **Đường dẫn:** `data/construction-ppe/construction-ppe/` (gồm `images/`, `labels/`, `data.yaml`, `manifest.jsonl`, `LICENSE.txt`)
* **Số lượng thực tế:**
  * `train`: **800 ảnh** / **800 file nhãn `.txt`**
  * `val`: **200 ảnh** / **200 file nhãn `.txt`**
* **12 lớp gốc trong `data.yaml`:**
  `0: helmet`, `1: gloves`, `2: vest`, `3: boots`, `4: goggles`, `5: Person`, `6: no_helmet`, `7: no_goggle`, `8: no_gloves`, `9: no_boots`, `10: forklift`, `11: no_vest`
* **Đồng bộ với 5 lớp mục tiêu dự án:**
  * `5 (Person)` → `person`
  * `10 (forklift)` → `forklift`
  * `0 (helmet)` → `helmet`
  * `6 (no_helmet)` → `no_helmet`
  * `2 (vest)` → `vest`
  * *(7 lớp còn lại cần lọc bỏ khi build split)*

### 2.2. `NVIDIA Warehouse` (`nearmiss-artifacts-00000.tar`)
* **Đường dẫn:**
  * `data/nvidia-warehouse/artifacts/forklift_human_nearmiss/nearmiss-artifacts-00000.tar` (**79.18 GB**)
  * `data/nvidia-warehouse/metadata/clips.parquet`, `runs.parquet`
* **Thành phần bên trong shard `.tar`:**
  * Video RGB đa góc nhìn: `*.ceiling_00..04.rgb.mp4`, `*.eye_00..04.rgb.mp4`
  * Nhãn 2D/3D bbox: `*.object_detection.jsonl` (mỗi dòng 1 frame, chứa `agents` → `label.class` và `annotators.bounding_box_2d_tight_fast`)
  * Dữ liệu phụ trợ: `*.instance_id_segmentation.npz`, `*.segmentation.mp4`, `*.depth.mp4`, `*.camera_params.jsonl`
* **Lưu ý đồng bộ:** Không nên giải nén toàn bộ 79.18 GB; cần đọc trực tiếp từ `.tar` để trích mẫu **2,000–4,000 frame** và convert `bounding_box_2d_tight_fast` sang YOLO `.txt`.

### 2.3. `Warehouse Safety Hazard` (Thay thế `NVIDIA Event-Videos`)
* **Đường dẫn:** `data/warehouse-safety/` (**921 file**, đã xóa `data/nvidia-event-videos/`)
* **Cấu trúc:** Chia sẵn `train/` và `test/`, kèm `metadata.csv`, `train.jsonl`, `test.jsonl`.
* **5 nhóm lớp sự cố kho vận:**
  * `forklift_violation`
  * `improper_stacking`
  * `obstacle`
  * `safe` (dùng làm negative/background samples cho YOLOv11n)
  * `spill`

### 2.4. `Test B (MEVA)`
* **Đường dẫn:** `data/test-b-meva/2018-03-07.16-50-00.16-55-00.admin.G329.r13.avi` (**137.26 MB**)
* **Ghi chú:** Là clip CCTV ngoài trời thực tế (OOD). Nếu cần đánh giá `mAP` hoặc `Event Recall` sát bối cảnh kho vận, cần tải thêm file `.yml` từ `examples/annotations/` trên S3 hoặc bổ sung video tự quay trong kho.

---

## 3. Khuyến nghị Bước Tiếp theo (Tuần 1)
1. Tạo `configs/classes.yaml` chuẩn hóa 5 lớp mục tiêu (`person`, `forklift`, `helmet`, `no_helmet`, `vest`).
2. Viết `data/scripts/build_splits.py` để:
   * Lọc & ánh xạ `Construction-PPE` (800 train / 200 val).
   * Trích mẫu frame + convert nhãn YOLO `.txt` từ `nearmiss-artifacts-00000.tar` (chia theo `run_id` 70% Train / 15% Val / 15% Test A để chống data leakage).
   * Rút ngẫu nhiên có phân tầng **200–500 ảnh** từ Train vào `data/calibration/` phục vụ PTQ INT8.
3. Train baseline **YOLOv11n** và đo `mAP@50` / `Recall` từng lớp (đặc biệt `helmet`, `no_helmet`).
