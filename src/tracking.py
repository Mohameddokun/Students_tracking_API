from collections import Counter, defaultdict, deque

import numpy as np
from ultralytics.utils.plotting import Annotator, colors


class ObjectTracker:
    """BoT-SORT object tracker with temporal class voting and EMA bounding-box smoothing."""

    def __init__(
        self,
        tracker: str = "botsort.yaml",
        conf: float = 0.5,
        iou: float = 0.5,
        imgsz: int = 640,
        alpha: float = 0.4,
        history_size: int = 10,
    ):
        self.tracker = tracker
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.alpha = alpha
        self.history_size = history_size

        self.track_history = defaultdict(lambda: deque(maxlen=history_size))
        self.box_history: dict[int, np.ndarray] = {}

    def reset(self) -> None:
        self.track_history.clear()
        self.box_history.clear()

    def process(self, model, frame, device, conf: float | None = None):
        effective_conf = self.conf if conf is None else conf

        results = model.track(
            source=frame,
            persist=True,
            tracker=self.tracker,
            conf=effective_conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=device,
            verbose=False,
        )

        result = results[0]
        annotated_frame = frame.copy()
        annotator = Annotator(annotated_frame, line_width=2)

        active_ids: set[int] = set()
        detections: list[dict] = []

        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            class_ids = result.boxes.cls.int().cpu().tolist()
            confidences = result.boxes.conf.cpu().tolist()
            has_ids = result.boxes.id is not None
            track_ids = (
                result.boxes.id.int().cpu().tolist()
                if has_ids
                else [None] * len(boxes)
            )

            for box, class_id, track_id, score in zip(
                boxes, class_ids, track_ids, confidences
            ):
                current_box = np.array(box, dtype=np.float32)

                if track_id is not None:
                    active_ids.add(track_id)

                    # 1. Temporal Class Smoothing
                    self.track_history[track_id].append(class_id)
                    stable_class = Counter(
                        self.track_history[track_id]
                    ).most_common(1)[0][0]

                    # 2. Bounding Box EMA Smoothing
                    if track_id not in self.box_history:
                        smoothed_box = current_box
                    else:
                        previous_box = self.box_history[track_id]
                        smoothed_box = (
                            self.alpha * current_box
                            + (1.0 - self.alpha) * previous_box
                        )
                    self.box_history[track_id] = smoothed_box
                else:
                    stable_class = class_id
                    smoothed_box = current_box

                x1, y1, x2, y2 = map(int, smoothed_box)
                class_name = model.names[stable_class]

                label = (
                    f"ID:{track_id} {class_name} {score:.2f}"
                    if track_id is not None
                    else f"{class_name} {score:.2f}"
                )
                annotator.box_label(
                    (x1, y1, x2, y2),
                    label,
                    color=colors(stable_class, True),
                )

                detections.append(
                    {
                        "track_id": track_id,
                        "class_id": stable_class,
                        "class_name": class_name,
                        "confidence": round(float(score), 4),
                        "bbox": [x1, y1, x2, y2],
                    }
                )

        # Clean up inactive tracks
        inactive_ids = set(self.track_history.keys()) - active_ids
        for track_id in inactive_ids:
            del self.track_history[track_id]
            self.box_history.pop(track_id, None)

        return annotator.result(), result, detections


def annotate_static_detections(model, frame, result):
    """Annotate single-image YOLO predictions without persistent tracking."""
    annotated_frame = frame.copy()
    annotator = Annotator(annotated_frame, line_width=2)
    detections: list[dict] = []

    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        class_ids = result.boxes.cls.int().cpu().tolist()
        confidences = result.boxes.conf.cpu().tolist()

        for box, class_id, score in zip(boxes, class_ids, confidences):
            x1, y1, x2, y2 = map(int, box)
            class_name = model.names[class_id]
            label = f"{class_name} {score:.2f}"
            annotator.box_label(
                (x1, y1, x2, y2),
                label,
                color=colors(class_id, True),
            )
            detections.append(
                {
                    "track_id": None,
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": round(float(score), 4),
                    "bbox": [x1, y1, x2, y2],
                }
            )

    return annotator.result(), detections
