# Báo cáo Thử nghiệm & So sánh Mô hình — WareGuard Edge

> **Tập dữ liệu:** `data/data_training/data.yaml` (`2,050` train / `432` val, `imgsz=832`, `AdamW lr0=0.0015`, `cls=0.65`, `close_mosaic=15`)  
> **Đánh giá & Nén INT8:** `960×544`, `op_types_to_quantize=["Conv"]`, `data/calibration/` (`355` ảnh)

---

## 1. Bảng So sánh Kết quả (FP32 vs INT8)

| Mô hình | Precision | Size (MB) | `mAP@50` | `mAP@50-95` | `Recall(forklift)` | `Recall(no_helmet)` | `FP (safe)` | FPS (Colab 2-vCPU) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `yolo11n` (`best.pt`) | FP32 | 5.27 | 0.8250 | 0.6255 | 0.8580 | 0.6927 | 0 / 48 (0%) | — |
| `yolo11n_int8.onnx` | INT8 | 2.98 | 0.7816 | 0.5896 | 0.8225 | 0.5587 | 0 / 48 (0%) | 6.56 |
| `yolo11s` (`best.pt`) | FP32 | 90.48 | 0.8278 | 0.6292 | 0.8107 | 0.6804 | 0 / 48 (0%) | — |
| `yolo11s_int8.onnx` | INT8 | 9.50 | 0.8169 | 0.6181 | 0.8639 | 0.6480 | 0 / 48 (0%) | 2.93 |
| `yolov8n` (`best.pt`) | FP32 | 6.21 | 0.8134 | 0.6007 | 0.7929 | 0.6648 | 1 / 48 (2.08%) | — |
| **`yolov8n_int8.onnx`** | **INT8** | **3.40** | **0.8007** | **0.5988** | **0.8047** | **0.6480** | **1 / 48 (2.08%)** | **6.45** |

---

## 2. Kết luận Chốt Mô hình Production

* **Chốt:** **`runs/yolov8n_int8.onnx`** (`3.40 MB`, `960×544`).
* **Lý do:**
  1. Giữ độ sụt giảm lượng tử hóa thấp (**-1.27% `mAP@50`**, đạt ngưỡng `≤ 1.5%`).
  2. Giữ `Recall(no_helmet) = 0.6480` (vượt trội so với `yolo11n_int8` `0.5587`).
  3. Tốc độ suy luận nhanh tương đương `yolo11n_int8` (nhanh hơn **2.2×** so với `yolo11s_int8`), phù hợp triển khai CPU phổ thông.
