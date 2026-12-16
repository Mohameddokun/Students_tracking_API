import os
from pathlib import Path
import threading

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = Path(
    os.getenv("YOLO_MODEL_PATH", str(PROJECT_ROOT / "models" / "best.pt"))
)


def resolve_model_path(model_path: str | Path | None = None) -> Path:
    candidate = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if candidate.is_file():
        return candidate
    fallback = PROJECT_ROOT / candidate
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(
        f"YOLO model not found at '{candidate}' or '{fallback}'."
    )


class ObjectDetector:
    """Wrapper around the custom YOLO11n proctoring detector."""

    def __init__(self, model_path: str | Path | None = None):
        self.model_path = resolve_model_path(model_path)
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.model = YOLO(str(self.model_path))
        self._lock = threading.Lock()

        print(f"YOLO model loaded successfully from {self.model_path}")
        print(f"Device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Classes: {self.model.names}")

    def create_isolated_model(self) -> YOLO:
        """Create an isolated YOLO instance so BoT-SORT tracker state never bleeds across sessions."""
        return YOLO(str(self.model_path))

    def predict(self, frame, conf: float = 0.5, iou: float = 0.5, imgsz: int = 640):
        with self._lock:
            return self.model.predict(
                source=frame,
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=self.device,
                verbose=False,
            )
