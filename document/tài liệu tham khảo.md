# WareGuard Edge — Tài liệu Đặc tả Dự án & Kiến trúc MLOps

> **Hệ thống giám sát an toàn kho vận và cảnh báo va chạm xe nâng thời gian thực trên CPU phổ thông**\
> **Stack chính:** YOLOv / YOLO-World · ByteTrack · Polygon ROI State Machine · ONNX Runtime (INT8 PTQ) · FastAPI + WebSocket · Streamlit · Active Learning Loop

---

## 1. Tổng quan & Tư duy Sản phẩm (Product & Business Thesis)

### 1.1. Bài toán thực tế

Các kho vận, nhà máy sản xuất và cảng logistics thường đã trang bị sẵn hàng chục camera CCTV nhưng gặp 3 rào cản lớn khi triển khai AI:

* **Chi phí phần cứng cao:** Chạy các mô hình Computer Vision nặng trên GPU rời cho từng điểm giám sát gây đội chi phí đầu tư (CAPEX) và vận hành (OPEX).
* **Mệt mỏi cảnh báo (Alert Fatigue):** Hệ thống chỉ vẽ bounding box từng frame thường bắn thông báo lặp lại liên tục, khiến nhân sự vận hành tắt thông báo hoặc bỏ qua sự cố thật.
* **Khoảng cách miền dữ liệu (Domain Gap & Drift):** Mô hình huấn luyện trên dữ liệu sạch dễ sụt giảm hiệu năng khi gặp góc quay CCTV treo cao, ngược sáng, mờ chuyển động (motion blur), che khuất hoặc thay đổi ca ngày/đêm.

### 1.2. Định nghĩa sản phẩm & Mục tiêu SLA

**WareGuard Edge** biến luồng video/camera thành **cảnh báo sự kiện có ngữ cảnh** kèm clip bằng chứng và cơ chế tự cải thiện dữ liệu:

| Hạng mục | Chỉ tiêu thiết kế (Target SLA) | Ý nghĩa kinh doanh |
| :--- | :--- | :--- |
| **Phần cứng mục tiêu** | CPU phổ thông (không bắt buộc GPU rời) | Tận dụng máy trạm/edge box có sẵn, giảm chi phí triển khai |
| **Tốc độ xử lý** | `≥ 15–20 FPS` sau tối ưu ONNX INT8 | Phản hồi gần thời gian thực trên luồng camera giám sát |
| **Cơ chế cảnh báo** | ROI + `dwell_time` + `cooldown = 30s` | Giảm spam cảnh báo lặp trên cùng một đối tượng (`Track ID`) |
| **Bằng chứng sự kiện** | Clip ngắn 10s (`5s trước + 5s sau`) + Event JSON | Hỗ trợ kiểm toán an toàn HSE, xử lý khiếu nại và bảo hiểm |
| **Vòng lặp dữ liệu** | Tự động lọc ca khó đẩy về `review_queue` | Rút ngắn chi phí gán nhãn thủ công, xử lý sớm domain drift |

### 1.3. Khách hàng & KPI đo lường

* **Đối tượng sử dụng:** Quản lý an toàn lao động (HSE), quản lý vận hành kho, doanh nghiệp 3PL/logistics, nhà máy lắp ráp.
* **Các bài toán kinh doanh lõi:**
  1. Kiểm soát tuân thủ đồ bảo hộ (`helmet`, `no_helmet`, `vest`) tại khu vực bắt buộc.
  2. Cảnh báo nguy cơ va chạm giữa người đi bộ và xe nâng (`forklift_human_nearmiss`) trong vùng giao cắt.
  3. Theo dõi sự kiện bất thường trong kho (va chạm kệ, tràn chất lỏng, vật cản lối đi).
* **KPI nghiệm thu:**
  * **Kỹ thuật:** `mAP@50`, `mAP@50–95`, `Event Recall`, `IDF1` (tracking), `effective_fps`, `P50/P95 latency (ms)`, `RAM RSS (MB)`.
  * **Vận hành/Kinh doanh:** `False Alarms / ca`, thời gian phát hiện sự cố (`MTTD`), chi phí phần cứng mỗi luồng camera.

---

## 2. Kiến trúc Hệ thống & Cơ chế Vận hành

Xem sơ đồ vector đầy đủ tại: `wareguard_edge_architecture.svg`

```mermaid
flowchart LR
    subgraph IN["1. Ingestion Layer"]
        CAM["RTSP / NVR / MP4 / Webcam"]
        DEC["Reader Thread (Ring Buffer maxsize=2)"]
    end

    subgraph CORE["2. Edge Inference & Event Engine (CPU)"]
        PRE["Preprocess (Letterbox 640 + Normalize)"]
        DET["ONNX Runtime (YOLOv11n INT8 / YOLO-World)"]
        TRK["ByteTrack (Giữ Track ID qua che khuất)"]
        ROI["Polygon ROI & Temporal State Machine"]
    end

    subgraph OUT["3. Serving, Alerting & UI"]
        API["FastAPI + WebSocket Server"]
        UI["Dashboard (Live / Benchmark / Review Queue)"]
        ALT["Alert Dispatcher (Webhook / Telegram / Zalo)"]
        DB[("SQLite / PostgreSQL + Event Clips")]
    end

    subgraph AL["4. Data-Centric Active Learning Loop"]
        MIN["Hard-case Miner (Low-conf / ID Switch)"]
        DED["Deduplication Gate (pHash / Embedding)"]
        Q[("Review Queue (Ảnh + Pseudo-labels)")]
        LAB["Gán nhãn lại (CVAT / UI)"]
        RET["Retrain -> Export ONNX -> PTQ INT8"]
        REG[("Model Registry & Quality Gate")]
    end

    CAM --> DEC --> PRE --> DET --> TRK --> ROI
    ROI --> API --> UI
    ROI --> DB
    ROI --> ALT
    DET -.-> MIN
    TRK -.-> MIN
    MIN --> DED --> Q --> LAB --> RET --> REG
    REG -.->|"Zero-downtime model swap"| DET
```

### 2.1. Xử lý luồng video thời gian thực trên CPU (Producer–Consumer)

Để tránh tình trạng hàng đợi frame phình to gây trễ hàng chục giây khi tốc độ camera cao hơn tốc độ suy luận CPU:

1. **Reader Thread (Producer):** Đọc frame liên tục và ghi đè vào **Ring Buffer (`maxsize = 2`)** — chủ động bỏ qua frame cũ (**drop stale frames**) để worker luôn xử lý frame mới nhất. Đồng thời duy trì buffer vòng lưu ảnh nén ngắn phục vụ cắt clip bằng chứng (`5s trước + 5s sau` khi có cảnh báo).
2. **Inference Worker (Consumer):** Chạy tiền xử lý → `ONNX Runtime` (cố định `intra_op_num_threads` khớp số lõi CPU vật lý để tránh tranh chấp thread) → `ByteTrack` → `ROI State Machine`.
3. **Broadcaster & Logger (Async):** Nén frame overlay (JPEG 70–80%) đẩy qua WebSocket lên UI, ghi log sự kiện và gửi cảnh báo webhook bất đồng bộ mà không chặn vòng lặp inference.

### 2.2. Máy trạng thái sự kiện theo vùng (ROI Temporal State Machine)

Mỗi `Track ID` đi qua 4 trạng thái dựa trên tọa độ **tâm đáy bounding box** (chân người / bánh xe nâng) bên trong đa giác cấu hình ở `configs/roi_zones.yaml`:

1. **`ENTER`:** Đối tượng đi vào đa giác vùng giám sát (`forklift_lane`, `ppe_required_zone`, `restricted_area`).
2. **`DWELL / CHECK`:** Đếm thời gian lưu trú (`dwell_time`). Với bài toán va chạm, tính khoảng cách tương đối chuẩn hóa giữa cặp `(person_id, forklift_id)` trong cùng vùng.
3. **`TRIGGER`:** Chỉ sinh sự kiện khi vi phạm kéo dài quá ngưỡng (ví dụ: `no_helmet > 3.0s` hoặc `near_miss > 0.5s`).
4. **`COOLDOWN`:** Khóa cảnh báo lặp cho cùng cặp `(zone_id, track_id, event_type)` trong `30s`.

**Schema sự kiện chuẩn (JSON):**

```json
{
  "event_id": "evt_20261217_140512_01",
  "camera_id": "warehouse_cam_02",
  "zone_id": "forklift_lane_A",
  "event_type": "forklift_human_nearmiss",
  "track_ids": [14, 22],
  "dwell_sec": 0.8,
  "confidence": 0.74,
  "model_version": "yolov11n-int8-v2",
  "clip_path": "storage/clips/evt_20261217_140512_01.mp4"
}
```

---

## 3. Chiến lược Dữ liệu Đa nguồn & Chống Domain Drift

### 3.1. Các nguồn dữ liệu sử dụng

| Nguồn dữ liệu | Vai trò chính | Cách lấy mẫu tối ưu | Giấy phép & Lưu ý |
| :--- | :--- | :--- | :--- |
| **`nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes`** | Dữ liệu video kho vận đa góc nhìn (`forklift_human_nearmiss`, `forklift_shelf_collision`, `warehouse_box_pickup`) kèm ground-truth segmentation & depth đồng bộ pixel | Lọc qua `Parquet index` và tải **1–2 shard mẫu** bằng `WebDataset` / `huggingface-cli` (tránh tải toàn bộ nhiều TiB) | OpenMDW 1.1 (dữ liệu tổng hợp — cần kiểm thử sim-to-real) |
| **`nvidia/PhysicalAI-Event-Videos`** | Tập sự kiện bất thường và hard-negatives đa bối cảnh (kho, bãi xe, bán lẻ): `Fall/collapse` (15.3%), `Fire/smoke` (5.8%), `Forklift incident` (3.7%), `Liquid spill` (3.7%), `PPE violation` (1.3%) | Chỉ tải các chunk có sẵn media do NVIDIA phát hành (`NV-VAD-v1`, `NV-VAD-v1.1`, `NV-Retail-Shoplifting-v0.1`) | CHAD & VAD-R1 chỉ có metadata pointer; bắt buộc chia theo scenario để chống leakage |
| **`Ultralytics Construction-PPE`** | Dữ liệu ảnh thực tế căn chỉnh miền (**sim-to-real fine-tuning**) cho người, xe nâng và bảo hộ (1,012 ảnh, 12 lớp chuẩn YOLO, 15,012 box đã duyệt) | Sử dụng 810 train / 202 val theo split gốc | CC BY 4.0 (dữ liệu ảnh, không phải video dài) |
| **Video thực tế giữ kín (Test B)** | Tự quay ngắn bằng điện thoại/webcam giả lập góc CCTV treo cao, hoặc trích đoạn từ **MEVA** | **Tuyệt đối không đưa vào Train** | MEVA: CC BY 4.0 |

### 3.2. Quy tắc chia tập Train / Val / Test chống Data Leakage & Domain Drift

| Tập | Thành phần | Nguyên tắc chia bắt buộc | Mục đích |
| :--- | :--- | :--- | :--- |
| **Train** | 70% số `run`/scenario kho giả lập + `Construction-PPE` train + subset `PhysicalAI-Event-Videos` | Chia theo **`generation scenario` / `run_id`**, không chia ngẫu nhiên theo frame hoặc `video_id` | Huấn luyện đa góc nhìn, đa điều kiện sáng |
| **Val** | 15% `run` kho giả lập khác Train + `Construction-PPE` val | Tách biệt hoàn toàn kịch bản với Train | Tinh chỉnh hyperparameter, ngưỡng `conf`, `NMS`, `ROI dwell_time` |
| **Test A (Unseen Scenario)** | 15% `run` giữ kín + scenario chưa thấy trong `PhysicalAI-Event-Videos` | Gồm cả clip **bình thường (negative)** để đo báo động giả | Đo tổng quát hóa & kiểm tra suy giảm sau khi quantize INT8 |
| **Test B (Golden Real-World)** | Video thực tế hoàn toàn khác nguồn (OOD) | **Đóng băng (Frozen)** — không bao giờ train trên tập này | Đo chính xác **sim-to-real gap** (`ΔmAP`, `ΔRecall`) |

> **Calibration set cho INT8 PTQ:** Rút ngẫu nhiên có phân tầng \~200–500 ảnh từ tập **Train** (đủ cả ảnh giả lập, ảnh thực tế, cảnh sáng và cảnh tối). Không sử dụng Test A hoặc Test B để calibrate.

### 3.3. Biện pháp kỹ thuật giảm Domain Drift

* **Domain Augmentation sát CCTV:** Tập trung mô phỏng nén H.264/RTSP artifacts, ngược sáng/đổi gamma ca đêm, motion blur do xe nâng chạy nhanh, và Random Erasing mô phỏng che khuất bởi kệ hàng/cột kho (chi tiết công thức định lượng & tham số xem tại [data_augmentation.md](data_augmentation.md) và [training.md](training.md)).
* **Theo dõi Drift khi vận hành:** Ghi log liên tục `low_conf_rate` (`conf ∈ [0.25, 0.55]`) theo từng camera. Khi tỷ lệ này tăng bất thường so với baseline trên Test B → cảnh báo camera bị lệch góc, mờ bụi hoặc đổi ánh sáng và kích hoạt Active Learning.

---

## 4. Pipeline Mô hình, Tối ưu Suy luận & Benchmark

### 4.1. Luồng mô hình

* **Detector chính:** **YOLOv8n INT8 (`runs/yolov8n_int8.onnx`, `960×544`, `3.40 MB`)** — đã chốt qua 3-Gate Evaluation ([evaluate.md](evaluate.md), [experiments.md](experiments.md)) cho bộ lớp chuẩn công nghiệp (`person`, `forklift`, `helmet`, `no_helmet`, `vest`).
* **Chế độ mở rộng (Zero-shot Fallback):** **YOLO-World** (bật qua cấu hình `model_config.yaml`) phục vụ tìm nhanh vật thể mới chưa gán nhãn (ví dụ: `"pallet"`, `"liquid spill"`) hoặc tạo pseudo-label ban đầu.
* **Tracking:** **ByteTrack** (kết hợp box độ tin cậy cao và thấp để hạn chế mất `Track ID` khi bị che khuất).

### 4.2. Ma trận Benchmark (Trước & Sau khi Quantize)

Script `benchmarks/run_benchmark.py` sẽ tự động đo và điền kết quả thực nghiệm vào bảng dưới đây trên cùng cấu hình CPU và cùng video Test A / Test B:

| Phiên bản mô hình | Precision | Size (MB) | Effective FPS | Latency P50 / P95 (ms) | RAM Peak (MB) | mAP@50 (Test A / B) | Event Recall | False Alarms / 10m |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| YOLOv11n (PyTorch gốc) | FP32 | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` |
| YOLOv11n (ONNX Runtime) | FP32 | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` |
| YOLOv11n (ONNX Runtime) | FP16\* | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` |
| YOLOv11n (ONNX PTQ) | INT8 | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` | `[Đo]` |

*\*Lưu ý: trên CPU x86 phổ thông, INT8 (với VNNI/AVX) thường cho tốc độ vượt trội nhất; FP16 phát huy tối đa khi chạy trên GPU/Edge NPU.*

---

## 5. Vòng lặp Data-Centric Active Learning

1. **Hard-case Miner (`src/active_learning/low_conf_miner.py`):** Tự động lưu frame gốc khi xảy ra một trong 3 điều kiện:
   * `confidence ∈ [0.25, 0.55]` (vùng mô hình thiếu tự tin).
   * Xảy ra `ID switch` bất thường bên trong vùng `ROI`.
   * Người vận hành bấm **"Báo nhầm (False Positive)"** trên giao diện Dashboard.
2. **Deduplication Gate (`src/active_learning/dedup_queue.py`):** Dùng `pHash` (hoặc cosine similarity của embedding) để loại bỏ frame trùng lặp trong cửa sổ thời gian ngắn.
3. **Review Queue & Relabel:** Đóng gói ảnh + pseudo-labels chuẩn YOLO/JSON để duyệt trực tiếp trên UI hoặc đẩy sang **CVAT**. Áp dụng cờ `uncertain` / `blurred` cho frame mờ/chói thay vì ép gán nhãn sai.
4. **Retrain & Quality Gate:** Huấn luyện bản `v+1` → export ONNX → quantize INT8 → bắt buộc vượt qua `run_benchmark.py` (không tụt quá ngưỡng `mAP@50` ở lớp nhỏ như `helmet` và giữ `FPS ≥ SLA`) trước khi hoán đổi zero-downtime sang Production.

---

## 6. Cấu trúc Repository Chuẩn MLOps & Triển khai Docker

```text
wareguard-edge/
├── configs/
│   ├── roi_zones.yaml              # Đa giác ROI, ngưỡng dwell_time, cooldown
│   ├── model_config.yaml           # Chọn backend (pytorch / onnx_fp32 / onnx_int8)
│   └── classes.yaml                # Định nghĩa lớp mục tiêu
├── data/
│   ├── scripts/
│   │   ├── pull_hf_shards.py       # Kéo sample shard từ Hugging Face (Parquet/WebDataset)
│   │   └── build_splits.py         # Chia train/val/test theo scenario + kiểm tra leakage
│   └── calibration/                # Tập nhỏ phục vụ PTQ INT8
├── src/
│   ├── detectors/                  # Wrapper chung cho YOLOv11, YOLO-World, ONNX Runtime
│   ├── tracking/                   # ByteTrack + ROI Polygon & Temporal State Machine
│   ├── optimization/               # export_onnx.py & quantize_int8.py
│   ├── active_learning/            # low_conf_miner.py & dedup_queue.py
│   └── api/                        # FastAPI + WebSocket (/ws/stream, /api/events, /api/health)
├── ui/                             # Streamlit Dashboard (Live Monitor, Benchmark, Review Queue)
├── benchmarks/
│   ├── run_benchmark.py            # Đo FPS, P50/P95 latency, RAM, mAP, Event Recall
│   └── results/                    # File CSV + biểu đồ trade-off Latency vs mAP
├── tests/                          # Unit tests (ROI math, cooldown logic, ONNX output parity)
├── storage/                        # Volume mount: SQLite DB, clips/, review_queue/
├── Dockerfile
├── docker-compose.yml              # Khởi chạy engine + dashboard bằng 1 lệnh trên CPU
└── README.md
```

**Endpoints API chính:**

* `WS /ws/stream/{cam_id}` — Luồng video trực tiếp đã vẽ overlay ROI & Track ID.
* `GET /api/events` — Lọc lịch sử sự kiện theo thời gian, vùng ROI, loại vi phạm.
* `POST /api/events/{event_id}/feedback` — Đánh dấu *True Positive / False Positive* để đẩy về Active Learning Miner.
* `GET /api/health` — Báo cáo `effective_fps`, `dropped_frame_ratio`, `ram_rss_mb`, `model_version`, `low_conf_rate`.

---

## 7. Lộ trình Thực hiện (4 Tuần từ A–Z)

* **Tuần 1 — Dữ liệu & Baseline:** Viết `pull_hf_shards.py` lấy mẫu nhỏ từ 2 bộ NVIDIA + `Construction-PPE`; xây `build_splits.py` kiểm tra zero-leakage; chuẩn hóa nhãn và train baseline **YOLOv11n**.
* **Tuần 2 — Pipeline Video, Tracking & ROI:** Hoàn thiện Producer–Consumer Ring Buffer, tích hợp **ByteTrack**, máy trạng thái **ROI** (`ENTER → DWELL → TRIGGER → COOLDOWN`) và xuất log JSON + clip bằng chứng.
* **Tuần 3 — Tối ưu hóa & Benchmark:** Export **ONNX**, thực hiện **Static PTQ INT8**, chạy `run_benchmark.py` hoàn chỉnh trên cả Test A (in-domain) và Test B (real-world), xuất biểu đồ `Latency vs mAP`.
* **Tuần 4 — Active Learning, UI & Đóng gói:** Triển khai `low_conf_miner.py` + `dedup_queue.py`, thực hiện **1 chu kỳ hoàn chỉnh v1 → relabel hard cases → v2** chứng minh cải thiện định lượng; hoàn thiện Dashboard 3 tab và đóng gói `docker compose up`.

---

## 8. Rủi ro, Giới hạn & Ghi chú Tuân thủ

* **Sim-to-real gap:** Dữ liệu giả lập của NVIDIA hỗ trợ tốt cho tình huống nguy hiểm hiếm gặp (va chạm xe nâng, cháy), nhưng luôn cần tập Test B thực tế để kiểm chứng trước khi tuyên bố độ chính xác.
* **Lớp đối tượng nhỏ (`helmet`, `no_helmet`, `gloves`):** Dễ mất chi tiết nhất khi thu nhỏ ảnh về `640×640` hoặc lượng tử hóa sang INT8; cần theo dõi riêng recall của từng lớp thay vì chỉ nhìn mAP trung bình.
* **Quyền riêng tư (Privacy):** Khi áp dụng thực tế ở hiện trường, cần hỗ trợ tùy chọn làm mờ khuôn mặt khi lưu clip bằng chứng hoặc chỉ xuất chuỗi khung xương (pose) cho các bài toán giám sát hành vi.
* **Bản quyền dữ liệu:** Chỉ sử dụng các phần dữ liệu được phép phân phối/huấn luyện theo đúng điều khoản từng nguồn (ví dụ `Construction-PPE` và `MEVA` theo CC BY 4.0; các nguồn bên thứ ba trỏ từ `PhysicalAI-Event-Videos` như CHAD/VAD-R1 cần xin quyền riêng từ tác giả gốc).