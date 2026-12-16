from collections import Counter


class ObjectMonitor:
    """Monitors prohibited exam objects detected by the YOLO model."""

    def __init__(self):
        self.monitored_classes = {
            0: "Book",
            1: "Mobile",
            2: "Headphones",
            3: "Laptop",
            5: "Extra Screen",
        }
        self.object_counts: dict[str, int] = {
            name: 0 for name in self.monitored_classes.values()
        }
        self.detected_objects: dict[str, bool] = {
            name: False for name in self.monitored_classes.values()
        }

    def update(self, result) -> dict:
        class_ids: list[int] = []
        if result.boxes is not None and len(result.boxes) > 0:
            class_ids = result.boxes.cls.int().cpu().tolist()

        counts = Counter(class_ids)

        self.object_counts = {}
        self.detected_objects = {}

        for class_id, class_name in self.monitored_classes.items():
            count = int(counts.get(class_id, 0))
            self.object_counts[class_name] = count
            self.detected_objects[class_name] = count > 0

        return {
            "object_counts": dict(self.object_counts),
            "detected_objects": dict(self.detected_objects),
        }
