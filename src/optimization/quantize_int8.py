"""Reusable ONNX export (960x544) & Static PTQ INT8 quantization using data/calibration/."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from ultralytics import YOLO

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def letterbox(img: np.ndarray, new_shape: tuple[int, int] = (960, 544)) -> np.ndarray:
    """Resize and pad image to (W, H) = (960, 544) matching production inference."""
    target_w, target_h = new_shape
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
    top = (target_h - nh) // 2
    left = (target_w - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


class WarehouseCalibrationReader(CalibrationDataReader):
    """Feeds Letterbox(960, 544) NCHW float32 tensors from data/calibration/."""

    def __init__(self, calib_dir: Path, input_name: str, shape: tuple[int, int] = (960, 544)) -> None:
        self.files = sorted(p for p in calib_dir.glob("*.*") if p.suffix.lower() in IMG_EXTS)
        self.input_name = input_name
        self.shape = shape
        self._iter = iter(self.files)

    def get_next(self) -> dict[str, np.ndarray] | None:
        for p in self._iter:
            img = cv2.imread(str(p))
            if img is None:
                continue
            lb = letterbox(img, self.shape)
            rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = np.expand_dims(np.transpose(rgb, (2, 0, 1)), axis=0)
            return {self.input_name: tensor}
        return None


def export_and_quantize(weights_pt: Path, calib_dir: Path, out_int8: Path, width: int = 960, height: int = 544) -> Path:
    """Export .pt to static (H, W) ONNX and run Static PTQ INT8."""
    model = YOLO(str(weights_pt))
    onnx_fp32 = Path(model.export(format="onnx", imgsz=[height, width], opset=17, simplify=True))
    out_int8.parent.mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_fp32), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    reader = WarehouseCalibrationReader(calib_dir, input_name, shape=(width, height))

    quantize_static(
        model_input=str(onnx_fp32),
        model_output=str(out_int8),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        op_types_to_quantize=["Conv"],
    )
    print(f"Exported INT8 ONNX: {out_int8} ({round(out_int8.stat().st_size / (1024 * 1024), 2)} MB)")
    return out_int8


def main() -> None:
    parser = argparse.ArgumentParser(description="Export ONNX (960x544) & Static PTQ INT8.")
    parser.add_argument("--weights", required=True, help="Path to .pt weights")
    parser.add_argument("--calib-dir", default="data/calibration", help="Calibration images directory")
    parser.add_argument("--output", required=True, help="Output *_int8.onnx path")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=544)
    args = parser.parse_args()

    export_and_quantize(Path(args.weights), Path(args.calib_dir), Path(args.output), args.width, args.height)


if __name__ == "__main__":
    main()
