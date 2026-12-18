# Chiến lược Chọn Model, Image Size & Tăng cường Dữ liệu Định lượng — WareGuard Edge

> **Phiên bản:** 1.1  
> **Đối tượng áp dụng:** Pipeline lựa chọn kiến trúc, huấn luyện `YOLOv11n` & Tối ưu suy luận `ONNX Runtime (Static PTQ INT8)` trên CPU  
> **Dữ liệu tham chiếu:** `thong_ke_du_lieu_chi_tiet_2.md` (`1,500` ảnh train, `6,430` boxes, `432` ảnh val, `test_b` OOD `1920×1072`)

---

## Phần 1: Phương pháp Lựa chọn Kiến trúc Model Thực chiến

Trong các dự án Computer Vision triển khai thực tế, việc chọn model không bắt đầu từ bảng xếp hạng `mAP` cao nhất mà đi ngược từ **các ràng buộc cứng của môi trường Production về giai đoạn Training**.

### 1.1. Bốn Ràng buộc Cứng Định hình Kiến trúc (Hard Constraints)

1. **Phần cứng & Runtime suy luận:** Chạy trên CPU phổ thông với `ONNX Runtime (Static PTQ INT8)`, mục tiêu `≥ 15–20 FPS` (`P95 Latency ≤ 50–65 ms`). Ràng buộc này loại bỏ ngay các kiến trúc nặng (`RT-DETR-L`, `YOLOv8l/x`, `Faster R-CNN`) và khóa ngân sách tham số ở nhóm **Nano / Tiny (`~2.5M – 5M params`)**.
2. **Độ phân giải & Tỷ lệ vật thể nhỏ (Small Object Ratio):** Tập dữ liệu có tới **31.3% bounding box là Small (`< 32×32 px`)** tập trung ở `helmet` và `no_helmet`, chạy ở kích thước chữ nhật `960×544`. Model bắt buộc phải có kiến trúc kim tự tháp đặc trưng (`FPN/PANet`) khai thác tốt tầng **`P3` (`stride = 8`)** và không sử dụng các lớp Attention quá nhạy cảm với sai số làm tròn khi nén `PTQ INT8`.
3. **Quy mô dữ liệu huấn luyện (Dataset Scale):** Với tập `train` quy mô vừa (`1,500` ảnh gốc, `2,050` ảnh sau cân bằng), các họ mạng **CNN có Inductive Bias mạnh** (như YOLO) hội tụ nhanh và ổn định hơn hẳn so với các kiến trúc Transformer thuần (`DETR`, `RT-DETR`) vốn đòi hỏi hàng chục nghìn ảnh để tự học quan hệ không gian.
4. **Giấy phép thương mại (License Compliance):** Ultralytics (`YOLOv8/v11`) sử dụng giấy phép `AGPL-3.0` (phù hợp nghiên cứu, nội bộ hoặc mã nguồn mở). Nếu cần đóng gói thương mại kín mã nguồn, có thể chuyển đổi sang nhánh `YOLOX` hoặc `RT-DETR` (`Apache 2.0`).

### 1.2. Ma trận So sánh Ứng viên Kiến trúc

| Tiêu chí | **YOLOv11n** *(Ứng viên chính)* | **YOLOv8n** *(Baseline đối chứng)* | **YOLOX-Tiny / Nano** *(Mở nguồn Apache 2.0)* | **RT-DETR-R18** *(Transformer lai)* |
| :--- | :--- | :--- | :--- | :--- |
| **Tham số / FLOPs (640)** | ~2.6M / ~6.5 GFLOPs | ~3.2M / ~8.7 GFLOPs | ~0.9M–5.0M / ~1.1–6.5G | ~20M / ~60 GFLOPs |
| **Tốc độ CPU (ONNX INT8)** | **Rất nhanh (20–28 FPS @ 960×544)** | Nhanh (18–24 FPS) | Rất nhanh (25–32 FPS) | Chậm trên CPU (`< 8 FPS`) |
| **Bắt vật thể nhỏ (`helmet`)** | Tốt (`C3k2` + `C2PSA` tăng tập trung không gian) | Khá | Trung bình (Anchor-free đời đầu) | Tốt nhưng tốn RAM/Compute |
| **Độ ổn định khi PTQ INT8** | Cao (`Conv + SiLU` chuẩn hóa tốt) | Cao | Rất cao (`ReLU` thân thiện INT8) | Dễ tụt `mAP` ở lớp Attention |
| **Hệ sinh thái Export** | Xuất ONNX tĩnh / OpenVINO / TensorRT 1 dòng | Xuất ONNX mượt | Cần tự viết pipeline export | Xuất ONNX phức tạp hơn |

### 1.3. Chiến lược Kiến trúc Hai Tầng (Two-Tier Model Strategy)

Thay vì ép một mô hình duy nhất gánh toàn bộ mọi loại sự cố kho vận, hệ thống tách bạch rõ hai vai trò:
* **Primary Production Detector (`YOLOv11n INT8`):** Chạy liên tục 24/7 trên CPU chính, chuyên trách **5 lớp cốt lõi** (`person`, `forklift`, `helmet`, `no_helmet`, `vest`) với độ trễ cực thấp.
* **Zero-shot / Auto-labeling Auxiliary (`YOLO-World`):** Chạy bất đồng bộ hoặc offline để phát hiện các sự cố mở rộng trong `test_a` (`spill` - tràn chất lỏng, `obstacle` - vật cản, `improper_stacking`) và tạo nhãn giả (*pseudo-labels*) phục vụ vòng lặp Active Learning.

### 1.4. Quy tắc Nâng cấp / Hạ cấp Kích thước Model (Scaling Gate)

* **Giữ nguyên `YOLOv11n` (`960×544 INT8`):** Khi đạt `P95 Latency ≤ 50 ms` (`≥ 20 FPS`) và `Recall` của `helmet` / `no_helmet` đạt ngưỡng vận hành sau khi kết hợp logic `dwell_time` 3 giây của ROI State Machine.
* **Nâng lên `YOLOv11s` (giảm input về `832×480` hoặc `768×448 INT8`):** Chỉ kích hoạt khi `YOLOv11n` bị hiện tượng *underfitting* (bỏ sót nhiều mũ bảo hộ ở xa ngay cả ở độ chính xác `FP32`) **VÀ** phần cứng CPU triển khai còn dư ngân sách tính toán (hoặc có hỗ trợ tăng tốc OpenVINO).

---

## Phần 2: Kỹ thuật Chọn Image Size (`imgsz`) Thực chiến

### 2.1. Nguyên lý Cân bằng 3 Đầu (3-Way Trade-off) trên Edge CPU

Việc lựa chọn độ phân giải đầu vào (`imgsz`) là bài toán tối ưu đồng thời 3 ràng buộc:

1. **Ngưỡng phân giải đặc trưng của lớp nhỏ (Small Object Feature Floor):** Đảm bảo các đối tượng nhỏ nhất sau khi thu nhỏ và đi qua tầng trích xuất đặc trưng đầu tiên (`P3` với $\text{stride} = 8$) vẫn giữ đủ số lượng pixel để không bị triệt tiêu tín hiệu khi lượng tử hóa `PTQ INT8`.
2. **Bảo toàn tỷ lệ khung hình thực tế (Aspect Ratio Alignment):** Giảm thiểu diện tích viền đệm (`padding`) vô ích khi chuyển đổi từ khung hình camera giám sát (`16:9` / `3:2`) sang tensor đầu vào.
3. **Ngân sách tính toán (FLOPs & Latency Budget):** Khống chế tổng số điểm ảnh xử lý mỗi frame để độ trễ phân vị 95 (`P95 Latency`) nằm dưới ngưỡng `50–65 ms`.

### 2.2. Công thức Định lượng Kích thước Hiệu dụng & Chi phí Tính toán

#### Công thức 1: Kích thước vật thể hiệu dụng sau Letterbox
Khi đưa một ảnh gốc kích thước $(W_{\text{orig}}, H_{\text{orig}})$ vào mô hình có kích thước đầu vào $(W_{\text{in}}, H_{\text{in}})$, hệ số thu phóng (scale factor) $s$ được xác định bởi:

$$s = \min\left(\frac{W_{\text{in}}}{W_{\text{orig}}}, \frac{H_{\text{in}}}{H_{\text{orig}}}\right)$$

Kích thước thực tế của một vật thể có kích thước gốc $(w_{\text{obj}}, h_{\text{obj}})$ trên tensor đầu vào là:

$$w_{\text{eff}} = w_{\text{obj}} \cdot s, \quad h_{\text{eff}} = h_{\text{obj}} \cdot s$$

**Quy tắc ngón tay cái (Senior Rule of Thumb):** Để `YOLOv11n` sau khi nén `Static PTQ INT8` giữ được `Recall` ổn định, kích thước hiệu dụng của nhóm 10% vật thể nhỏ nhất (P10) phải thỏa mãn:

$$\min(w_{\text{eff}}, h_{\text{eff}}) \ge 18\text{ px} \quad (\text{tương đương } \ge 2.25 \times 2.25 \text{ ô trên feature map } P_3)$$

#### Công thức 2: Tỷ lệ hiệu suất điểm ảnh (Active Pixel Ratio) & Hệ số chi phí FLOPs
Tỷ lệ diện tích chứa thông tin thực (không tính viền xám padding) trên tensor đầu vào:

$$\eta_{\text{active}} = \frac{(W_{\text{orig}} \cdot s) \times (H_{\text{orig}} \cdot s)}{W_{\text{in}} \times H_{\text{in}}}$$

Hệ số tăng chi phí tính toán tương đối so với mốc chuẩn vuông $640 \times 640$:

$$C_{\text{FLOPs}} \approx \frac{W_{\text{in}} \times H_{\text{in}}}{640 \times 640}$$

### 2.3. Áp dụng Tính toán Thực tế cho Dự án WareGuard Edge

Từ báo cáo thống kê `thong_ke_du_lieu_chi_tiet_2.md`, ta có 3 dữ kiện thực nghiệm quan trọng:
* **Phân bố độ phân giải gốc:** Đa số là khung hình ngang tỷ lệ rộng như `1920×1080` (`16:9`), `2048×1360` (`3:2`), `2048×1152` (`16:9`), và video kiểm thử thực tế `MEVA` có kích thước `1920×1072` (`~16:9`). Bên cạnh đó có `130` ảnh `500×375` trong tập `train`.
* **Mật độ vật thể nhỏ cực cao:** Ở mốc tham chiếu `640×640`, có tới **2,011 / 6,430 boxes (`31.3%`)** ở `train` và **465 / 1,626 boxes (`28.6%`)** ở `val` thuộc nhóm **Small (`< 32×32 px`)** — tập trung chủ yếu vào hai lớp `helmet` (`1,282` boxes) và `no_helmet` (`634` boxes).

#### Ví dụ minh họa cụ thể trên một chiếc mũ bảo hộ (`helmet`):
Giả sử một công nhân đứng cách xa camera CCTV `1920×1080`, chiếc mũ bảo hộ trên ảnh gốc có kích thước **$45 \times 45\text{ px}$**:

1. **Trường hợp 1 — Dùng chuẩn vuông `640×640`:**
   * $s = \min(640/1920, 640/1080) = 0.333$.
   * Vùng ảnh thực chỉ chiếm $640 \times 360\text{ px}$ ($\eta_{\text{active}} = \frac{640 \times 360}{640 \times 640} = \mathbf{56.25\%}$ — lãng phí `43.75%` phép tính vào viền xám).
   * Kích thước mũ hiệu dụng: $w_{\text{eff}} = 45 \times 0.333 = \mathbf{15\text{ px}} < 18\text{ px}$ (**Không đạt ngưỡng an toàn**, mất chi tiết khi nén INT8).

2. **Trường hợp 2 — Dùng chuẩn vuông `832×832` (Cho giai đoạn Train):**
   * $s = 832 / 1920 = 0.433$.
   * Kích thước mũ hiệu dụng: $w_{\text{eff}} = 45 \times 0.433 = \mathbf{19.5\text{ px}} \ge 18\text{ px}$ (**Đạt ngưỡng**).
   * Diện tích điểm ảnh của vật thể tăng gấp **1.69 lần** so với `640`, kéo phần lớn nhóm `31.3%` Small BBox vượt qua vùng nguy hiểm mà không làm vỡ nét nhóm `130` ảnh độ phân giải thấp `500×375`.

3. **Trường hợp 3 — Dùng chuẩn chữ nhật tĩnh `960×544` (Cho giai đoạn Export ONNX & INT8 Production):**
   * $s = \min(960/1920, 544/1080) = 0.50$.
   * Vùng ảnh thực chiếm $960 \times 540\text{ px}$ ($\eta_{\text{active}} = \frac{960 \times 540}{960 \times 544} = \mathbf{99.26\%}$ — gần như triệt tiêu hoàn toàn viền padding thừa).
   * Kích thước mũ hiệu dụng: $w_{\text{eff}} = 45 \times 0.50 = \mathbf{22.5\text{ px}}$ (tăng gấp **2.25 lần** diện tích pixel so với `640×640`).
   * Chi phí tính toán: $C_{\text{FLOPs}} = \frac{960 \times 544}{640 \times 640} = \mathbf{1.275\text{x}}$ (tiết kiệm **43.3% FLOPs** so với ảnh vuông `960×960`, đảm bảo chạy mượt `20–28 FPS` với `YOLOv11n INT8` trên CPU).

#### Bảng Tổng hợp Quyết định Image Size

| Giai đoạn Pipeline | Kích thước (`W × H`) | Tỷ lệ ảnh thực ($\eta_{\text{active}}$) | Chi phí FLOPs | Lý do kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **Training (`YOLOv11n`)** | `832 × 832` (Vuông) | `56.25%` (với 16:9) | `1.69x` | Tận dụng tối đa `Mosaic` 4 ảnh đa góc nhìn; an toàn cho cả ảnh `500×375` lẫn `2048×1360`. |
| **Calibration (`PTQ INT8`)** | `960 × 544` (Chữ nhật) | `99.26%` | `1.275x` | Bắt buộc đồng bộ 100% kích thước và tiền xử lý letterbox với file ONNX xuất ra. |
| **Inference (Production)** | `960 × 544` (Chữ nhật) | `99.26%` | `1.275x` | Khớp tỷ lệ `16:9` của camera CCTV (`test_b`), giải cứu `31.3%` Small BBox và giữ vững SLA `≥ 20 FPS`. |

---

## Phần 3: Ước lượng Ngân sách Dữ liệu Dựa trên Model & Hoạch định Tăng cường Định lượng

### 3.1. Cơ sở Định lượng Số lượng Dữ liệu từ Kiến trúc Model

Số lượng mẫu tối thiểu cần chuẩn bị không lấy ngẫu nhiên mà phụ thuộc trực tiếp vào **dung lượng tham số (capacity)** và **kỹ thuật nén lượng tử hóa (PTQ INT8)** của mô hình đã chọn:

| Nhóm Kiến trúc Model | Tham số điển hình | Mức độ Inductive Bias | Ngưỡng sàn tối thiểu / 1 class (FP32) | Ngưỡng sàn bắt buộc nếu nén **PTQ INT8** |
| :--- | :---: | :---: | :---: | :---: |
| **CNN Siêu nhẹ (Nano/Tiny)** (`YOLOv11n`, `YOLOv8n`) | `~2.5M – 3.5M` | Rất cao (mạnh đặc trưng cục bộ) | `~500 – 800 boxes` | **`≥ 1,000 boxes / class`** |
| **CNN Trung bình (Small/Medium)** (`YOLOv11s/m`) | `~9M – 25M` | Cao | `~1,000 – 1,500 boxes` | `≥ 1,500 boxes / class` |
| **Hybrid / Transformer nhẹ** (`RT-DETR-R18/R34`) | `~20M – 35M` | Thấp (cần tự học quan hệ toàn cục) | `~2,500 – 4,000 boxes` | `≥ 4,000 boxes / class` |

* **Cơ chế chống sụp đổ kích hoạt (`Activation Collapse`):** `YOLOv11n` có số kênh hẹp (`~2.6M` params). Khi nén sang `Static PTQ INT8`, dải giá trị kích hoạt bị ép về `256` mức nguyên (`[-128, 127]`). Nếu một lớp có ít hơn `1,000 boxes` (tỷ trọng `< 13%`), biên độ kích hoạt của các filter lớp đó dễ bị làm tròn về `0` sau lượng tử hóa.
* **Hệ số hiệu chỉnh vật thể nhỏ (`Small Object Multiplier`):** Với các lớp có tỷ lệ Small box `> 25%` (`helmet`, `no_helmet`), tín hiệu gradient ở tầng `P3` yếu hơn tầng `P4/P5`, do đó cần đẩy ngưỡng mục tiêu từ `1,000` lên mức **`~1,080 boxes / class`**.
* **Định mức tập Hiệu chuẩn (`PTQ Calibration Set`):** Với `YOLOv11n`, thuật toán đo phân bố `MinMax / KL-Divergence` cần **`300 – 500 ảnh gốc`** (không chứa ảnh `aug_`, phủ đủ 5 lớp và ảnh nền) để hội tụ dải scale/zero-point ổn định.

### 3.2. Các Quy tắc Ràng buộc Khi Tăng cường Dữ liệu (Enterprise Rules)

1. **Ngưỡng Sàn Hội Tụ (`Minimum Instance Floor`):** Mỗi lớp phải đạt tối thiểu **$1,000\text{ boxes}$** (tỷ trọng **$\ge 13\%$**) trên tập `train` sau tăng cường.
2. **Trần Nhân Bản (`Max Oversampling Cap ≤ 2.5x`):** Một ảnh gốc chỉ được tạo tối đa `1.0 – 1.5` bản sao biến đổi hình học sạch trong bước Offline Pre-augmentation (tổng số lần xuất hiện $K_{\text{max}} \le 2.0 - 2.5$) để tránh học thuộc nền (*background memorization*) gây giảm hiệu năng trên tập OOD (`test_b`).
3. **Bảo Toàn Tỷ Lệ Ảnh Nền (`Background Prior ∈ [10%, 15%]`):** Duy trì tỷ lệ ảnh rỗng (`safe_`) trên `10%` tổng số ảnh `train` để kiểm soát báo động giả (*False Positives*).
4. **Tách Bạch "Cân Bằng Offline" và "Tiêm Nhiễu Online":**
   * **Offline:** Nhân bản các lớp thiếu hụt bằng biến đổi hình học bảo toàn chất lượng ảnh (lật ngang, dịch chuyển nhẹ) và lưu với tiền tố `aug_`.
   * **Online (Training time):** Tiêm nhiễu vật lý CCTV (`MotionBlur`, `H.264 Compression`, `ISONoise`, `RandomGamma`, `CoarseDropout`) động trên RAM ở từng epoch.

### 3.3. Hệ thống Công thức Tính Toán Số lượng Ảnh Cần Chuẩn bị

#### Công thức 3: Quy đổi từ Ngưỡng Box của Model sang Tổng Số Ảnh Tối thiểu
$$N_{\text{images\_req}}(c) = \left\lceil \frac{B_{\text{target}}(c)}{\bar{d}(c)} \right\rceil$$

#### Công thức 4: Điểm Hiệu quả Tuyển chọn Ảnh Ứng viên (Balancing Efficiency Score)
Để hạn chế việc nhân bản lớp hiếm kéo theo quá nhiều lớp đa số (`person`), từng ảnh $i$ trong tập `train` được chấm điểm:

$$\text{Score}(i) = \frac{\sum_{c \in C_{\text{min}}} n_{i,c}}{1 + \alpha \sum_{k \in C_{\text{maj}}} n_{i,k}}$$

Trong đó: $C_{\text{min}} = \{\text{forklift}, \text{no\_helmet}\}$, $C_{\text{maj}} = \{\text{person}, \text{vest}, \text{helmet}\}$, $n_{i,c}$ là số box của lớp $c$ trong ảnh $i$, và $\alpha = 0.5$ là hệ số phạt.

#### Công thức 5: Số lượng Ảnh cần tăng thêm Offline cho Lớp $c$
Sau khi lọc ra tập ứng viên $S_c$ gồm các ảnh có $\text{Score}(i)$ cao nhất với mật độ trung bình $\bar{d}_{\text{filtered}}(c)$, số ảnh cần sinh thêm $N_{\text{add}}(c)$ được xác định bởi:

$$N_{\text{add}}(c) = \min\left( \frac{B_{\text{target}}(c) - B_{\text{current}}(c)}{\bar{d}_{\text{filtered}}(c)}, \; |S_c| \cdot (K_{\text{max}} - 1) \right)$$

#### Công thức 6: Kiểm tra Ràng buộc Ảnh Nền (Background Prior Check)
Gọi $N_{\text{bg}}$ là số ảnh nền rỗng hiện có và $N_{\text{train\_new}} = N_{\text{train\_orig}} + \sum N_{\text{add}}(c)$ là tổng số ảnh tập `train` sau tăng cường:

$$R_{\text{bg}} = \frac{N_{\text{bg}}}{N_{\text{train\_new}}} \ge 0.10 \iff N_{\text{train\_new}} \le \frac{N_{\text{bg}}}{0.10}$$

### 3.4. Kết quả Tính Toán Số lượng Ảnh Sau Tăng cường Offline cho WareGuard Edge

Dựa trên thống kê tập `train` gốc ($N_{\text{train\_orig}} = 1,500$ ảnh, tổng $6,430$ boxes, $N_{\text{bg}} = 220$ ảnh) và mục tiêu của `YOLOv11n INT8` ($B_{\text{target}} = 1,080\text{ boxes/class}$, $K_{\text{max}} = 2.0$):

1. **Giới hạn trần tổng số ảnh tập `train` theo ràng buộc nền (Công thức 6):**
   $$N_{\text{train\_max}} = \frac{220}{0.10} = 2,200 \text{ ảnh} \implies \sum N_{\text{add}}(c) \le 700 \text{ ảnh}$$

2. **Số lượng ảnh cần chuẩn bị cho lớp `forklift` (`Class 1` — hiện có `594` boxes):**
   * Theo Công thức 3, với mật độ $\bar{d}_{\text{filtered}}(\text{forklift}) = 1.38\text{ box/ảnh}$, model cần tổng cộng $\lceil 1,080 / 1.38 \rceil = \mathbf{783\text{ ảnh}}$ chứa xe nâng.
   * Tập ứng viên $S_{\text{forklift}}$ gồm toàn bộ `295` ảnh `fl_` + `55` ảnh có xe nâng từ `nv_`/`ppe_` $\implies |S_{\text{forklift}}| = 350\text{ ảnh}$.
   * Áp dụng Công thức 5:
     $$N_{\text{add}}(\text{forklift}) = \min\left(\frac{1,080 - 594}{1.38}, \; 350 \times (2.0 - 1)\right) = \min(352.1, \; 350) = \mathbf{350 \text{ ảnh}}$$
   * *Kết quả:* Sinh thêm **`350` ảnh** (`aug_fl_*`), nâng tổng số ảnh có `forklift` lên **`700` ảnh** với **`~1,077` boxes** (`13.0%`).

3. **Số lượng ảnh cần chuẩn bị cho lớp `no_helmet` (`Class 3` — hiện có `634` boxes):**
   * Theo Công thức 3, với mật độ $\bar{d}_{\text{filtered}}(\text{no\_helmet}) = 2.25\text{ box/ảnh}$, model cần tổng cộng $\lceil 1,080 / 2.25 \rceil = \mathbf{480\text{ ảnh}}$ mật độ cao chứa `no_helmet`.
   * Dùng Công thức 4 lọc ra **Top $|S_{\text{no\_helmet}}| = 200\text{ ảnh}$** có mật độ `no_helmet` cao nhất và ít `person` đi kèm nhất.
   * Áp dụng Công thức 5:
     $$N_{\text{add}}(\text{no\_helmet}) = \min\left(\frac{1,080 - 634}{2.25}, \; 200 \times (2.0 - 1)\right) = \min(198.2, \; 200) = \mathbf{198 \text{ ảnh}} \approx \mathbf{200 \text{ ảnh}}$$
   * *Kết quả:* Sinh thêm **`200` ảnh** (`aug_nh_*`), bổ sung **`~450` boxes**, nâng tổng lên **`~1,084` boxes** (`13.1%`).

4. **Tổng hợp quy mô dữ liệu cần chuẩn bị cuối cùng:**
   * **Tập `train` sau tăng cường offline:** $1,500 + 350 + 200 = \mathbf{2,050 \text{ ảnh}}$ (`~8,273` boxes), tỷ lệ ảnh nền đạt $R_{\text{bg}} = \frac{220}{2,050} = \mathbf{10.73\%} \ge 10\%$ (đạt chuẩn).
   * **Tập `val` đóng băng:** **`432` ảnh** gốc (`1,626` boxes).
   * **Tập `calibration` (PTQ INT8):** **`350` ảnh** gốc (`300` ảnh hiện có + bổ sung `50` ảnh gốc `fl_` để cân bằng dải kích hoạt xe nâng).

#### Bảng Đối Chiếu Tập `train` Trước và Sau Hoạch Định

| Class ID | Tên lớp | Trước tăng cường (Boxes / %) | Ảnh thêm mới (`aug_`) | Box tăng thêm (Ước tính) | Sau tăng cường (Boxes / %) | Trạng thái đạt chuẩn |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `0` | `person` | 2,444 (38.0%) | *(Kéo theo)* | ~+540 | ~2,984 (36.1%) | Kìm hãm thành công |
| `1` | `forklift` | 594 (**9.2%**) | **+350 ảnh** | **+483** | **~1,077 (13.0%)** | **Đạt sàn ≥ 1,000** |
| `2` | `helmet` | 1,282 (19.9%) | *(Kéo theo)* | ~+190 | ~1,472 (17.8%) | Ổn định |
| `3` | `no_helmet` | 634 (**9.9%**) | **+200 ảnh** | **+450** | **~1,084 (13.1%)** | **Đạt sàn ≥ 1,000** |
| `4` | `vest` | 1,476 (23.0%) | *(Kéo theo)* | ~+180 | ~1,656 (20.0%) | Ổn định |
| — | *Ảnh nền (`safe_`)* | *220 ảnh (14.7%)* | *0 ảnh* | *0* | *220 ảnh (10.7%)* | **Đạt vùng [10%, 15%]** |
| **Tổng** | **5 lớp** | **6,430 boxes** | **+550 ảnh** | **~+1,843 boxes** | **~8,273 boxes** | **2,050 ảnh sẵn sàng** |

---

## Phần 4: Quy trình Triển khai Chuẩn MLOps (6 Bước)

### Bước 1: Đóng băng Tập Đánh giá & Hiệu chuẩn (`Zero Leakage`)
* Giữ nguyên bản toàn bộ `val` (`432` ảnh), `test_a` (`186` ảnh), `test_b` (`4` video + `20` ảnh) và `calibration` (`300` ảnh gốc + bổ sung `50` ảnh gốc `fl_` = `350` ảnh).
* Tuyệt đối không đưa bất kỳ ảnh tiền tố `aug_` nào vào tập `val` hay `calibration`.

### Bước 2: Chạy Script Cân bằng Lớp Offline (`src/preprocessing/balance_minority.py`)
* Tính $\text{Score}(i)$ theo Công thức 4 cho toàn bộ `1,500` ảnh tập `train`.
* Xuất ra `350` ảnh biến đổi cho `forklift` và `200` ảnh biến đổi cho `no_helmet` (tổng cộng `2,050` ảnh `train`) bằng các phép biến đổi **bảo toàn chất lượng ảnh**:
  * Lật ngang (`HorizontalFlip`, `p=0.5`).
  * Dịch chuyển & thu phóng nhẹ (`ShiftScaleRotate`: `shift_limit=0.06`, `scale_limit=0.1`, `rotate_limit=4`, `border_mode=cv2.BORDER_CONSTANT`).
* Lưu file với tiền tố rõ ràng (`aug_fl_xxxx.jpg`, `aug_nh_xxxx.jpg`).

### Bước 3: Cổng Kiểm định Nhãn Tự động (`BBox Sanity Gate`)
* Áp dụng bộ lọc `BboxParams(format='yolo', min_visibility=0.40, min_area=64)` để tự động loại bỏ các nhãn bị cắt xén quá `60%` diện tích hoặc bị thu nhỏ dưới `8×8 px`.
* Chạy lại `src/preprocessing/dataset_stats.py` để xác nhận biểu đồ phân bố lớp khớp với bảng hoạch định.

### Bước 4: Cấu hình Tiêm Nhiễu Vật lý CCTV Online (`Albumentations` + `YOLOv11n`)
Trong quá trình huấn luyện ở độ phân giải `imgsz=832`, kích hoạt pipeline nhiễu động trên RAM để thu hẹp *sim-to-real gap*:
* **Nén video RTSP/H.264:** `ImageCompression(quality_range=(45, 85), p=0.35)`
* **Mờ chuyển động xe nâng:** `MotionBlur(blur_limit=(3, 7), p=0.25)`
* **Biến thiên ánh sáng ngày/đêm:** `RandomBrightnessContrast(0.25, 0.25, p=0.4)` + `RandomGamma((75, 130), p=0.3)`
* **Nhiễu cảm biến camera:** `ISONoise(p=0.25)`
* **Che khuất bởi kệ hàng/cột kho:** `CoarseDropout(max_holes=4, max_height=0.12, max_width=0.12, p=0.3)`
* **Tham số hình học YOLOv11:** `mosaic=0.8`, `close_mosaic=15`, `scale=0.4`, `degrees=5.0`, `flipud=0.0` (cấm lật ngược trần nhà), `mixup=0.0` (giữ sắc nét biên cạnh cho `PTQ INT8`), `hsv_h=0.01` (giữ đúng màu áo phản quang `vest` và mũ `helmet`).

### Bước 5: Kiểm chứng Định lượng & Đường Cong Học Tập (`Ablation & Quality Gate`)
So sánh trực tiếp mô hình trước và sau khi áp dụng chiến lược trên tập OOD `test_b` (`MEVA` + `NVIDIA Warehouse` clips) và `test_a` (`48` ảnh `safe`):
1. **Tiêu chí đạt chất lượng & độ bão hòa:** `Recall` của lớp `forklift` và `no_helmet` sau khi quantize `INT8` tăng rõ rệt so với baseline `640` chưa cân bằng, đồng thời kiểm tra độ dốc đường cong học tập (`Learning Curve`) xem lớp nào còn thiếu dữ liệu cho vòng lặp Active Learning tiếp theo.
2. **Tiêu chí an toàn báo động giả:** Số lượng cảnh báo nhầm trên `48` ảnh `safe` của `test_a` không tăng vượt ngưỡng cho phép.
3. **Tiêu chí tốc độ:** File ONNX tĩnh kích thước `960×544` (`INT8`) đạt `P95 Latency ≤ 50 ms` (`≥ 20 FPS`) trên CPU triển khai.