# Chiến lược Chọn Image Size & Tăng cường Dữ liệu Định lượng — WareGuard Edge

> **Phiên bản:** 1.0  
> **Đối tượng áp dụng:** Pipeline huấn luyện `YOLOv11n` & Tối ưu suy luận `ONNX Runtime (Static PTQ INT8)` trên CPU  
> **Dữ liệu tham chiếu:** [thong_ke_du_lieu_chi_tiet.md](thong_ke_du_lieu_chi_tiet.md) (`1,500` ảnh train, `6,430` boxes, `432` ảnh val, `test_b` OOD `1920×1072`)

---

## Phần 1: Kỹ thuật Chọn Image Size (`imgsz`) Thực chiến

### 1.1. Nguyên lý Cân bằng 3 Đầu (3-Way Trade-off) trên Edge CPU

Trong bài toán Computer Vision triển khai trên phần cứng giới hạn (CPU phổ thông, mục tiêu `≥ 15–20 FPS`), việc lựa chọn độ phân giải đầu vào (`imgsz`) là bài toán tối ưu đồng thời 3 ràng buộc:

1. **Ngưỡng phân giải đặc trưng của lớp nhỏ (Small Object Feature Floor):** Đảm bảo các đối tượng nhỏ nhất sau khi thu nhỏ và đi qua lớp trích xuất đặc trưng đầu tiên (`P3` với $\text{stride} = 8$) vẫn giữ đủ số lượng pixel để không bị triệt tiêu tín hiệu khi lượng tử hóa `PTQ INT8`.
2. **Bảo toàn tỷ lệ khung hình thực tế (Aspect Ratio Alignment):** Giảm thiểu diện tích viền đệm (`padding`) vô ích khi chuyển đổi từ khung hình camera giám sát (`16:9` / `3:2`) sang tensor đầu vào.
3. **Ngân sách tính toán (FLOPs & Latency Budget):** Khống chế tổng số điểm ảnh xử lý mỗi frame để độ trễ phân vị 95 (`P95 Latency`) nằm dưới ngưỡng `50–65 ms`.

---

### 1.2. Công thức Định lượng Kích thước Hiệu dụng & Chi phí Tính toán

#### Công thức 1: Kích thước vật thể hiệu dụng sau Letterbox
Khi đưa một ảnh gốc kích thước $(W_{\text{orig}}, H_{\text{orig}})$ vào mô hình có kích thước đầu vào $(W_{\text{in}}, H_{\text{in}})$, hệ số thu phóng (scale factor) $s$ được xác định bởi:

$$s = \min\left(\frac{W_{\text{in}}}{W_{\text{orig}}}, \frac{H_{\text{in}}}{H_{\text{orig}}}\right)$$

Kích thước thực tế của một vật thể có kích thước gốc $(w_{\text{obj}}, h_{\text{obj}})$ trên tensor đầu vào là:

$$w_{\text{eff}} = w_{\text{obj}} \cdot s, \quad h_{\text{eff}} = h_{\text{obj}} \cdot s$$

**Quy tắc:** Để `YOLOv11n` sau khi nén `Static PTQ INT8` giữ được `Recall` ổn định, kích thước hiệu dụng của nhóm 10% vật thể nhỏ nhất (P10) phải thỏa mãn:

$$\min(w_{\text{eff}}, h_{\text{eff}}) \ge 18\text{ px} \quad (\text{tương đương } \ge 2.25 \times 2.25 \text{ ô trên feature map } P_3)$$

#### Công thức 2: Tỷ lệ hiệu suất điểm ảnh (Active Pixel Ratio) & Hệ số chi phí FLOPs
Tỷ lệ diện tích chứa thông tin thực (không tính viền xám padding) trên tensor đầu vào:

$$\eta_{\text{active}} = \frac{(W_{\text{orig}} \cdot s) \times (H_{\text{orig}} \cdot s)}{W_{\text{in}} \times H_{\text{in}}}$$

Hệ số tăng chi phí tính toán tương đối so với mốc chuẩn vuông $640 \times 640$:

$$C_{\text{FLOPs}} \approx \frac{W_{\text{in}} \times H_{\text{in}}}{640 \times 640}$$

---

### 1.3. Áp dụng Tính toán Thực tế cho Dự án WareGuard Edge

* **Phân bố độ phân giải gốc:** Đa số là khung hình ngang tỷ lệ rộng như `1920×1080` (`16:9`), `2048×1360` (`3:2`), `2048×1152` (`16:9`), và video `MEVA` `1920×1072` (`~16:9`), cùng `130` ảnh `500×375` trong tập `train`.
* **Mật độ vật thể nhỏ cao:** Ở mốc `640×640`, có **2,011 / 6,430 boxes (`31.3%`)** ở `train` và **465 / 1,626 boxes (`28.6%`)** ở `val` thuộc nhóm **Small (`< 32×32 px`)** — tập trung chủ yếu vào `helmet` (`1,282` boxes) và `no_helmet` (`634` boxes).

#### Bảng Tổng hợp Quyết định Image Size

| Giai đoạn Pipeline | Kích thước (`W × H`) | Tỷ lệ ảnh thực ($\eta_{\text{active}}$) | Chi phí FLOPs | Lý do kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **Training (`YOLOv11n`)** | `832 × 832` (Vuông) | `56.25%` (với 16:9) | `1.69x` | Tận dụng `Mosaic` 4 ảnh đa góc nhìn; an toàn cho cả ảnh `500×375` lẫn `2048×1360`. |
| **Calibration (`PTQ INT8`)** | `960 × 544` (Chữ nhật) | `99.26%` | `1.275x` | Đồng bộ 100% kích thước và tiền xử lý letterbox với file ONNX xuất ra. |
| **Inference (Production)** | `960 × 544` (Chữ nhật) | `99.26%` | `1.275x` | Khớp tỷ lệ `16:9` của camera CCTV (`test_b`), giải cứu `31.3%` Small BBox và giữ SLA `≥ 20 FPS`. |

---

## Phần 2: Hoạch định Tăng cường Dữ liệu Định lượng theo Từng Class

### 2.1. Các Quy tắc Ràng buộc

1. **Ngưỡng Sàn Hội Tụ (`Minimum Instance Floor`):** Mỗi lớp cần tối thiểu **$1,000\text{ boxes}$** (tỷ trọng **$\ge 13\%$**) trên tập `train` để trọng số hội tụ ổn định khi lượng tử hóa `PTQ INT8`.
2. **Trần Nhân Bản (`Max Oversampling Cap ≤ 2.5x`):** Một ảnh gốc không xuất hiện quá `2.0 – 2.5 lần` trong bước Offline Pre-augmentation để tránh học thuộc nền (*background memorization*).
3. **Bảo Toàn Tỷ Lệ Ảnh Nền (`Background Prior ∈ [10%, 15%]`):** Duy trì tỷ lệ ảnh nền `safe_` trên `10%` tổng số ảnh `train` để kiểm soát báo động giả (*False Positives*).
4. **Tách Bạch "Cân Bằng Offline" và "Tiêm Nhiễu Online":**
   * **Offline:** Nhân bản các lớp thiếu hụt bằng biến đổi hình học bảo toàn chất lượng ảnh (lật ngang, dịch chuyển nhẹ), lưu với tiền tố `aug_`.
   * **Online (Training time):** Tiêm nhiễu vật lý CCTV (`MotionBlur`, `H.264 Compression`, `ISONoise`, `RandomGamma`, `CoarseDropout`) động trên RAM ở từng epoch.

---

### 2.2. Công thức Tính Toán Ngân sách Tăng cường

#### Công thức 3: Điểm Hiệu quả Tuyển chọn Ảnh Ứng viên
$$\text{Score}(i) = \frac{\sum_{c \in C_{\text{min}}} n_{i,c}}{1 + \alpha \sum_{k \in C_{\text{maj}}} n_{i,k}}$$

* $C_{\text{min}}$: Nhóm lớp thiểu số (`forklift`, `no_helmet`).
* $C_{\text{maj}}$: Nhóm lớp đa số (`person`, `vest`, `helmet`).
* $\alpha = 0.5$: Hệ số phạt mức độ kéo theo lớp đa số.

#### Công thức 4: Số lượng Ảnh cần tăng thêm cho Lớp $c$
$$N_{\text{add}}(c) = \min\left( \frac{B_{\text{target}}(c) - B_{\text{current}}(c)}{\bar{d}_{\text{filtered}}(c)}, \; |S_c| \cdot (K_{\text{max}} - 1) \right)$$

* $B_{\text{target}}(c) \approx 1,080\text{ boxes}$, $K_{\text{max}} = 2.0$ (tối đa `1` bản sao/ảnh ứng viên).

#### Công thức 5: Kiểm tra Ràng buộc Ảnh Nền
$$R_{\text{bg}} = \frac{N_{\text{bg}}}{N_{\text{train\_new}}} \ge 0.10 \iff N_{\text{train\_new}} \le \frac{N_{\text{bg}}}{0.10}$$

---

### 2.3. Kết quả Tính Toán trên Dữ liệu WareGuard Edge (`1,500` ảnh train, `220` ảnh nền)

* **Ngân sách tối đa:** $N_{\text{train\_max}} = \frac{220}{0.10} = 2,200 \text{ ảnh} \implies \sum N_{\text{add}}(c) \le 700 \text{ ảnh}$.
* **Lớp `forklift` (hiện `594` boxes):** Chọn $|S_{\text{forklift}}| = 350$ ảnh ($\bar{d} = 1.38$) $\implies N_{\text{add}}(\text{forklift}) = \mathbf{350 \text{ ảnh}}$ (`+483` boxes → tổng `~1,077` boxes).
* **Lớp `no_helmet` (hiện `634` boxes):** Chọn Top $|S_{\text{no\_helmet}}| = 200$ ảnh ($\bar{d} = 2.25$) $\implies N_{\text{add}}(\text{no\_helmet}) = \mathbf{200 \text{ ảnh}}$ (`+450` boxes → tổng `~1,084` boxes).
* **Tổng tập `train` mới:** $1,500 + 350 + 200 = \mathbf{2,050 \text{ ảnh}}$ ($R_{\text{bg}} = \frac{220}{2,050} = \mathbf{10.73\%} \ge 10\%$, đạt chuẩn).

| Class ID | Tên lớp | Trước tăng cường | Ảnh thêm (`aug_`) | Sau tăng cường (Ước tính) | Trạng thái |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `0` | `person` | 2,444 (38.0%) | *(Kéo theo)* | ~2,984 (36.1%) | Kìm hãm thành công |
| `1` | `forklift` | 594 (**9.2%**) | **+350 ảnh** | **~1,077 (13.0%)** | **Đạt sàn ≥ 1,000** |
| `2` | `helmet` | 1,282 (19.9%) | *(Kéo theo)* | ~1,472 (17.8%) | Ổn định |
| `3` | `no_helmet` | 634 (**9.9%**) | **+200 ảnh** | **~1,084 (13.1%)** | **Đạt sàn ≥ 1,000** |
| `4` | `vest` | 1,476 (23.0%) | *(Kéo theo)* | ~1,656 (20.0%) | Ổn định |
| — | *Ảnh nền (`safe_`)* | *220 ảnh (14.7%)* | *0 ảnh* | *220 ảnh (10.7%)* | **Đạt vùng [10%, 15%]** |
| **Tổng** | **5 lớp** | **6,430 boxes** | **+550 ảnh** | **~8,273 boxes** | **Sẵn sàng train** |

---

## Phần 3: Quy trình Triển khai Chuẩn Production (4 Bước & 2 Tầng Transform)

```text
[1,500 ảnh gốc]
      │
      ▼  (1) Tuyển chọn ảnh ứng viên theo Score(i) & Lọc ảnh nền safe_
[350 ảnh fl + 200 ảnh nh]
      │
      ▼  (2) OFFLINE PRE-AUGMENTATION (Chỉ biến đổi hình học bảo toàn chất lượng)
[550 ảnh aug_* mới] ──► [3] BBox Sanity Gate (Lọc box bị cắt cụt / quá nhỏ)
      │
      ▼  (4) Gộp tập train mới: 2,050 ảnh (~8,273 boxes)
      │
      ▼  (5) ONLINE AUGMENTATION (Tiêm nhiễu vật lý CCTV động trên RAM mỗi epoch)
[Huấn luyện YOLOv11n imgsz=832] ──► [Calibration 960×544] ──► [ONNX INT8]
```

### 3.1. Tách bạch 2 Pha Biến đổi
* **Pha Offline (Cân bằng class):** Chạy 1 lần sinh 550 ảnh `aug_fl_*.jpg`, `aug_nh_*.jpg`. Tuyệt đối không tiêm nhiễu mờ/nén JPEG ở bước này để tránh *noise overfitting*.
* **Pha Online (Khái quát hóa miền CCTV):** Tiêm nhiễu động trên RAM ở từng batch/epoch khi train `YOLOv11n` (`imgsz=832`).

### 3.2. Chi tiết Tham số 2 Tầng Transform

**Tầng A — Offline Pre-Augmentation (`src/preprocessing/balance_minority.py`):**
* `HorizontalFlip(p=0.5)`: Đối xứng trái/phải tự nhiên cho xe nâng và người.
* `Affine / ShiftScaleRotate`: `translate_percent=(-0.06, 0.06)`, `scale=(0.90, 1.10)`, `rotate=(-4, 4)`, `border_mode=cv2.BORDER_CONSTANT`.
* `RandomCrop` (có điều kiện): `height/width = 0.85` **chỉ áp dụng cho ảnh ≥ 1920×1080** (cấm dùng cho 130 ảnh `500×375`).
* **Cấm tuyệt đối (cả Offline & Online):** `VerticalFlip` (`flipud=0.0`) và `MixUp` (`mixup=0.0`).

**Tầng B — Online Domain Augmentation (Albumentations + Ultralytics):**
* **Nén RTSP/NVR:** `ImageCompression(quality_range=(45, 85), p=0.4)`
* **Mờ chuyển động:** `MotionBlur(blur_limit=(3, 7), p=0.25)`
* **Ngược sáng / ca đêm:** `RandomBrightnessContrast(0.2, 0.2, p=0.4)` + `RandomGamma(gamma_limit=(75, 130), p=0.3)`
* **Nhiễu cảm biến thiếu sáng:** `ISONoise(color_shift=(0.01, 0.03), intensity=(0.1, 0.3), p=0.2)`
* **Che khuất kệ/cột:** `CoarseDropout(num_holes_range=(1, 3), hole_height_range=(16, 48), hole_width_range=(16, 48), p=0.25)`
* **Ultralytics:** `mosaic=0.8`, `close_mosaic=15`, `hsv_h=0.01`, `hsv_s=0.4`, `hsv_v=0.3`.

### 3.3. 4 Quy tắc Chẩn đoán & Kiểm định Tham số
1. **Ma trận Rủi ro Miền (Domain Gap Matrix):** Khóa `rotate ∈ [-4°, +4°]` (camera gắn cố định), `hsv_h ≤ 0.015` (giữ đúng màu `vest`/`helmet`).
2. **Ngưỡng Sống Sót BBox Nhỏ:** Đảm bảo $A_{\text{after}} \ge 16 \times 16 = 256\text{ px}^2$ tại `imgsz=832` (chặn dưới `scale_min = 0.90`).
3. **BBox Sanity Gate:** `min_visibility = 0.40`, `min_area = 64` (hoặc `w_norm * W_in >= 14 px`), chạy lại `dataset_stats.py` xác nhận `forklift`/`no_helmet` $\ge 13.0\%$ và `safe_` $\ge 10\%$.
4. **Ablation & PTQ INT8 Gate:** Kiểm tra trực tiếp trên `model_int8.onnx` (`960×544`): tăng `Recall` của `forklift`/`no_helmet`, không tăng False Positives trên `48` ảnh `safe` (`test_a`), và giảm `low_conf_rate` trên `test_b` (`MEVA`).
