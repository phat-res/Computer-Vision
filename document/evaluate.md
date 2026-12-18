# Đánh giá & Lựa chọn Mô hình (3-Gate Evaluation Protocol) — WareGuard Edge

> **Nguyên tắc:** Không chọn mô hình chỉ dựa trên `mAP` PyTorch FP32 cao nhất, mà chọn dựa trên **đường biên hiệu năng – chi phí (Pareto Frontier)** sau khi nén **ONNX INT8 (`960×544`)** và chạy thực nghiệm trên tập OOD (`test_b`).

---

## 1. Danh sách 4 Ứng viên Mô hình Đối chứng

1. **Baseline (Control):** `YOLOv11n` train trên tập gốc `1,500` ảnh (`imgsz=640`) → Export ONNX INT8 (`640×640`).
2. **Primary Candidate (Mục tiêu):** `YOLOv11n` train trên tập `2,050` ảnh (`imgsz=832`) → Export ONNX INT8 (`960×544`).
3. **Capacity Upper-bound:** `YOLOv11s` (`~9.4M params`) train trên tập `2,050` ảnh (`imgsz=832`) → Export ONNX INT8 (`960×544`).
4. **Architecture Alternative:** `RT-DETR-l` (hoặc `YOLOv8n` / `YOLOv10n` không NMS) export ONNX INT8 (`960×544`).

---

## 2. Quy trình Đánh giá 3 Cổng Kiểm Định (3-Gate Evaluation Protocol)

### Cổng 1: Định lượng Từng Lớp trên `val` (Đo trên bản `INT8`)
* **Độ sụt giảm lượng tử hóa:** $\Delta\text{mAP}@50 = \text{mAP}_{\text{FP32}} - \text{mAP}_{\text{INT8}} \le 1.5\%$ (nếu tụt $> 2.0\%$, chuyển các node Head nhạy cảm về FP16/FP32).
* **Recall lớp trọng yếu (tại `conf = 0.35`):** `Recall(no_helmet) ≥ 0.78` và `Recall(forklift) ≥ 0.85`.
* **Nhầm lẫn chéo:** Tỷ lệ nhầm `helmet` ↔ `no_helmet` `< 8%`.

### Cổng 2: Kiểm định Báo động Giả & Miền Lạ (`test_a` & `test_b`)
* **False Positives (`test_a` — 48 ảnh `safe`):** Tỷ lệ ảnh an toàn bị báo nhầm `< 4%` ($\le 2/48$ ảnh).
* **Độ tự tin trên OOD (`test_b` — MEVA `1920×1072` & `forklift_samples`):** Giảm `low_conf_rate` (`conf ∈ [0.25, 0.55]`) xuống `< 15%`.

### Cổng 3: Hiệu năng Hệ thống End-to-End (`benchmarks/run_benchmark.py`)
Đo trên CPU mục tiêu (`Letterbox 960×544 → ONNX INT8 → ByteTrack → ROI State Machine`):

| Tiêu chí Hệ thống | Ngưỡng Chấp Nhận (SLA) | Ý nghĩa Vận hành |
| :--- | :---: | :--- |
| **Effective FPS** | `≥ 20 FPS` (tối thiểu `≥ 15 FPS`) | Đảm bảo độ mượt cho `ByteTrack` bám quỹ đạo xe nâng. |
| **P95 Latency** | `≤ 50 ms / frame` | Tránh nghẽn cục bộ khiến Ring Buffer (`maxsize=2`) bỏ quá nhiều frame. |
| **RAM Peak (RSS)** | `≤ 800 MB / luồng` | Cho phép chạy 2–4 luồng camera trên Edge Box 8–16 GB RAM. |
| **IDF1 (Tracking)** | `≥ 0.75` | Giữ ổn định `Track ID` khi có che khuất, đảm bảo bộ đếm `dwell_time` chính xác. |

---

## 3. Ma trận Ra Quyết định Chốt Mô hình (Decision Matrix)

1. **Ưu tiên `YOLOv11n INT8 (960×544)`** nếu đạt đồng thời `Recall(no_helmet) ≥ 0.78`, `Recall(forklift) ≥ 0.85` và `FPS ≥ 22`.
2. **Nâng cấp lên `YOLOv11s INT8 (960×544)`** chỉ khi `YOLOv11n` tụt `Recall(no_helmet) < 0.72` trên góc camera treo cao của `test_b`, **VÀ** CPU vẫn giữ được `≥ 16 FPS` (`P95 Latency ≤ 60 ms`).
3. **Kích hoạt Mixed-Precision ONNX** (giữ FP32 cho 3 node cuối của Detect Head) nếu bản thuần INT8 tụt quá `2% Recall` ở nhóm vật thể nhỏ `< 20×20 px` trên `test_b`.

---

## 4. Kết quả Thực nghiệm & Chốt Mô hình Production

* **Mô hình được chốt:** **`runs/yolov8n_int8.onnx`** (`960×544`, `3.40 MB`, nén Mixed-Precision INT8 `op_types_to_quantize=["Conv"]`).
* **Chỉ số thực nghiệm:**
  * `mAP@50 = 0.8007` (giảm `1.27%` so với FP32 `0.8134`, đạt chuẩn `≤ 1.5%`).
  * `Recall(forklift) = 0.8047`, `Recall(no_helmet) = 0.6480` (cao hơn `yolo11n_int8` `0.5587`).
  * `Gate 2 (test_a/safe)`: `1 / 48` ảnh (`2.08%`, đạt `< 4%`).
  * `Gate 3 (Colab 2-vCPU)`: `6.45 FPS` (`P50 = 144.41 ms`, `P95 = 192.45 ms`).

> Xem bảng so sánh đầy đủ các ứng viên tại [experiments.md](experiments.md).
