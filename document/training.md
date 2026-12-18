# Cấu hình Input Image cho Huấn luyện & Suy luận — WareGuard Edge

> **Tài liệu tham chiếu số liệu:** [thong_ke_du_lieu_chi_tiet.md](thong_ke_du_lieu_chi_tiet.md)

---

## 1. Chẩn đoán từ Phân bố Kích thước Bounding Box

* **Tỷ lệ vật thể nhỏ cao:** Ở mốc tham chiếu `640×640`, tập `train` có **2,011 / 6,430 boxes (31.3%)** và tập `val` có **465 / 1,626 boxes (28.6%)** thuộc nhóm **Small** (`< 32×32 px`).
* **Tập trung vào lớp bảo hộ nhỏ:** Hai lớp `helmet` (1,282 boxes) và `no_helmet` (634 boxes) chiếm **1,916 boxes (29.8% tập train)** — khớp gần như tuyệt đối với tỷ lệ 31.3% Small box.
* **Suy giảm do Letterbox `640×640`:** Đa số ảnh gốc có tỷ lệ rộng (`1920×1080`, `2048×1360`, `2048×1152`). Khi letterbox về `640×640`, vùng ảnh thực chỉ chiếm ~56% khung hình (`640×360`), phần còn lại là viền xám padding. Một box `< 32×32` ở mốc `640×640` thực chất chỉ tương đương **~18×18 px** trên ảnh 16:9.
* **Rủi ro khi nén INT8:** Qua backbone `YOLOv11n` và lượng tử hóa **Static PTQ INT8**, các box dưới `20×20 px` dễ mất độ tương phản cạnh, làm tụt `Recall` của `helmet` / `no_helmet` và gây báo động giả hàng loạt.

---

## 2. Chốt Cấu hình `imgsz` theo 2 Pha

### Pha 1: Huấn luyện (Training) — `imgsz=832`
* **Cải thiện nhóm Small (31.3%):** Tăng cạnh từ `640` lên `832` giúp tăng diện tích điểm ảnh thêm **~1.69 lần** ($(832/640)^2$), kéo phần lớn các box giáp ranh `24×24 – 31×31 px` vượt qua ngưỡng `32×32 px` để feature map tầng **P3 (`stride=8`)** bắt đặc trưng rõ nét.
* **Điểm cân bằng tối ưu:** Tập `train` có 130 ảnh độ phân giải thấp `500×375`; đẩy lên `1024` hoặc `1280` sẽ phóng đại nhiễu nội suy và làm chậm hội tụ trên tập 1,500 ảnh. Mức **`832`** (bội số của 32) cân bằng sạch nhất cho cả ảnh `500×375` lẫn `2048×1360`.

### Pha 2: Export ONNX & INT8 Inference (Production) — `960 × 544` (Chữ nhật cố định)
* **Khớp tỷ lệ khung hình CCTV:** Toàn bộ luồng CCTV chuẩn trong `test_b` (MEVA `1920×1072`, NVIDIA Warehouse) đều có tỷ lệ `~16:9`.
* **Giải cứu Small BBox:** Ở `960×544`, chiều ngang tăng 50% so với `640` (diện tích pixel thực tế của vật thể tăng **2.25 lần** so với letterbox `640×640`), đưa hầu hết box `helmet` / `no_helmet` lên vùng **Medium** an toàn trước khi nén INT8.
* **Giữ ngân sách CPU (`≥ 15–20 FPS`):** Input chữ nhật `960×544` chỉ có **522,240 pixels** — tiết kiệm **43.3%** chi phí tính toán so với hình vuông `960×960` (921,600 pixels) và chỉ nhỉnh hơn `640×640` khoảng **27%**, giúp `YOLOv11n INT8` duy trì **20–28 FPS** trên CPU phổ thông.

---

## 3. Lưu ý Kỹ thuật Bắt buộc khi Triển khai

1. **Đồng bộ tiền xử lý `calibration`:** Trong `src/optimization/quantize_int8.py`, hàm đọc ảnh từ `data/calibration/` bắt buộc phải letterbox về đúng **`(960, 544)`** khớp với input tensor của file ONNX (không để mặc định `640×640`).
2. **Bổ sung nguồn `fl_` vào `calibration`:** Tập `data/calibration/` hiện có 300 ảnh (`ppe_`: 192, `nv_`: 57, `safe_`: 51) nhưng chưa có mẫu `fl_` (`forklift-real`, chiếm 19.7% tập `train`). Trước khi chạy PTQ INT8, cần bổ sung thêm **50–60 ảnh `fl_`** (nâng lên ~350 ảnh) để dải kích hoạt (*activation range*) của lớp `forklift` không bị lệch.
3. **Cập nhật cấu hình & tài liệu:** Đổi thông số `Letterbox 640` trong `configs/model_config.yaml` và sơ đồ kiến trúc sang **`Letterbox 960×544`**.

---

## 4. Chiến lược Cấu hình Training Sau Offline Augmentation (`data/data_training/`, 2,050 ảnh)

### 4.1. Hyperparameter & Lịch trình Hội tụ (Ultralytics YOLOv11n)

| Nhóm tham số | Tham số cốt lõi | Giá trị đề xuất | Cơ sở kỹ thuật |
| :--- | :--- | :---: | :--- |
| **Độ phân giải** | `imgsz` | `832` | Bảo toàn điểm ảnh cho 31.3% Small BBox trên P3 (`stride=8`), an toàn cho ảnh `500×375`. |
| **Số vòng lặp** | `epochs` / `patience` | `120` / `25` | Tập train tăng lên `2,050` ảnh; `patience=25` ngắt sớm nếu bắt đầu học thuộc ảnh `aug_*`. |
| **Batch & LR** | `batch` / `optimizer` / `lr0` / `lrf` | `16` (hoặc `32`) / `AdamW` / `0.0015` / `0.01` | `AdamW` + Cosine Decay cập nhật mượt, hạn chế gai biên độ (*outlier weights*) khi nén INT8. |
| **Chống Overfit** | `weight_decay` / `dropout` | `0.0005` / `0.0` | Không bật `dropout` trên kiến trúc nano (`2.6M params`) để tránh giảm `Recall` lớp nhỏ. |
| **Cân bằng Loss** | `box` / `cls` / `dfl` | `7.5` / `0.65` / `1.5` | Tăng nhẹ `cls` lên `0.65` để phân biệt rạch ròi `helmet` vs `no_helmet` ở kích thước `< 24×24 px`. |

### 4.2. Online Augmentation & Lịch trình Tắt Nhiễu (`close_mosaic=15`)
* **Đồng bộ Batch & Mosaic (`mosaic=0.8`, `close_mosaic=15`):** 105 epoch đầu dùng Mosaic 4 ảnh ở `imgsz=832`; 15 epoch cuối tắt Mosaic và tắt các biến đổi làm mờ nặng (`MotionBlur`, `ImageCompression`) để tinh chỉnh tọa độ BBox sắc nét trước khi chốt `best.pt`.
* **Khóa phép trộn gây nhiễu nhãn:** `mixup=0.0`, `copy_paste=0.0`, `flipud=0.0`.
* **Tiêm nhiễu CCTV (`Albumentations`):** Truyền `bbox_params` với `min_visibility=0.40` để tự động loại nhãn nếu `CoarseDropout` che khuất hoàn toàn một chiếc `helmet` nhỏ.

> **Xem tiếp:** Quy trình chọn mô hình, 3 cổng kiểm định & ma trận quyết định tại [evaluate.md](evaluate.md).
