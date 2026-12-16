import os
import shutil
import subprocess
import threading
import time

import cv2

from .behavior_analysis import BehaviorAnalyzer
from .detection import ObjectDetector
from .face_recognition import FaceRecognizer
from .object_monitoring import ObjectMonitor
from .student_monitoring import StudentMonitor
from .tracking import ObjectTracker, annotate_static_detections


def build_alerts(
    monitoring_status: dict,
    object_status: dict,
    behavior_status: dict,
) -> list[str]:
    """Derive structured cheating/proctoring alert strings from module outputs."""
    alerts: list[str] = []

    if monitoring_status.get("multiple_persons"):
        alerts.append("MULTIPLE_PERSONS")

    if monitoring_status.get("student_missing"):
        alerts.append("STUDENT_MISSING")

    for obj_name, detected in object_status.get("detected_objects", {}).items():
        if detected:
            alerts.append(f"PROHIBITED_OBJECT:{obj_name}")

    if behavior_status.get("away_confirmed"):
        alerts.append("LOOKING_AWAY")

    return alerts


def draw_hud(
    annotated_frame,
    monitoring_status: dict,
    object_status: dict,
    behavior_status: dict,
    fps: float,
):
    """Draw the two-column proctoring status overlay onto an annotated frame."""
    # Left column: student + objects
    left_x = 20
    y_position = 35

    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (left_x, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2,
    )
    y_position += 35

    cv2.putText(
        annotated_frame,
        f"Persons: {monitoring_status['person_count']}",
        (left_x, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
    )
    y_position += 30

    multiple_persons = monitoring_status["multiple_persons"]
    cv2.putText(
        annotated_frame,
        f"Extra Person: {'YES' if multiple_persons else 'NO'}",
        (left_x, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255) if multiple_persons else (0, 255, 0),
        2,
    )
    y_position += 30

    student_status = monitoring_status["student_status"]
    cv2.putText(
        annotated_frame,
        f"Student: {student_status}",
        (left_x, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255) if student_status == "MISSING" else (0, 255, 0),
        2,
    )
    y_position += 30

    primary_id = monitoring_status["primary_student_id"]
    cv2.putText(
        annotated_frame,
        f"Student ID: {primary_id if primary_id is not None else 'Unknown'}",
        (left_x, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 0),
        2,
    )
    y_position += 40

    for object_name, count in object_status["object_counts"].items():
        status = "DETECTED" if count > 0 else "NOT DETECTED"
        cv2.putText(
            annotated_frame,
            f"{object_name}: {status} ({count})",
            (left_x, y_position),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 255) if count > 0 else (0, 255, 0),
            2,
        )
        y_position += 28

    # Right column: head & eye behavior analysis
    right_x = max(annotated_frame.shape[1] - 330, 20)
    behavior_y = 35

    if behavior_status["face_detected"]:
        cv2.putText(
            annotated_frame,
            f"Head: {behavior_status['head_direction']}",
            (right_x, behavior_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )
        behavior_y += 35

        cv2.putText(
            annotated_frame,
            f"Eyes: {behavior_status['eye_direction']}",
            (right_x, behavior_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 0),
            2,
        )
        behavior_y += 35

        cv2.putText(
            annotated_frame,
            f"Away Count: {behavior_status['looking_away_count']}",
            (right_x, behavior_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        behavior_y += 35

        cv2.putText(
            annotated_frame,
            f"Away Duration: {behavior_status['looking_away_duration']:.1f}s",
            (right_x, behavior_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        behavior_y += 35

        away_confirmed = behavior_status["away_confirmed"]
        cv2.putText(
            annotated_frame,
            f"Looking Away: {'YES' if away_confirmed else 'NO'}",
            (right_x, behavior_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255) if away_confirmed else (0, 255, 0),
            2,
        )
    else:
        cv2.putText(
            annotated_frame,
            "Face: NOT DETECTED",
            (right_x, behavior_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2,
        )

    return annotated_frame


class ProctoringSession:
    """Isolated stateful proctoring session for a single live WebSocket stream or video."""

    def __init__(
        self,
        detector: ObjectDetector,
        conf: float = 0.5,
        iou: float = 0.5,
        imgsz: int = 640,
        missing_timeout: float = 3.0,
        looking_away_timeout: float = 2.0,
    ):
        self.device = detector.device
        self.model = detector.create_isolated_model()
        self.tracker = ObjectTracker(
            tracker="botsort.yaml",
            conf=conf,
            iou=iou,
            imgsz=imgsz,
            alpha=0.4,
            history_size=10,
        )
        self.student_monitor = StudentMonitor(missing_timeout=missing_timeout)
        self.object_monitor = ObjectMonitor()
        self.face_recognizer = FaceRecognizer()
        self.behavior_analyzer = BehaviorAnalyzer(
            detection_confidence=0.5,
            looking_away_timeout=looking_away_timeout,
            mode="video",
        )
        self._prev_time = time.perf_counter()

    def register_primary_face(self, frame) -> int | None:
        """Enroll a reference face image as the primary exam student."""
        student_id = self.face_recognizer.register_from_frame(frame)
        if student_id is not None:
            self.student_monitor.set_primary_student(student_id)
        return student_id

    def recalibrate(self) -> None:
        self.behavior_analyzer.recalibrate()

    def reset(self) -> None:
        self.tracker.reset()
        self.student_monitor.reset()
        self.face_recognizer.reset()
        self.behavior_analyzer.reset()
        self._prev_time = time.perf_counter()

    def process_frame(
        self,
        frame,
        conf: float | None = None,
        current_time: float | None = None,
    ):
        t0 = time.perf_counter()
        face_frame = frame.copy()

        annotated_frame, result, detections = self.tracker.process(
            model=self.model,
            frame=frame,
            device=self.device,
            conf=conf,
        )

        monitoring_status = self.student_monitor.update(
            result,
            face_frame,
            self.face_recognizer,
            current_time=current_time,
        )
        object_status = self.object_monitor.update(result)
        behavior_status = self.behavior_analyzer.analyze(
            face_frame,
            current_time=current_time,
        )

        now_perf = time.perf_counter()
        fps = 1.0 / max(now_perf - t0, 1e-6)
        self._prev_time = now_perf

        annotated_frame = draw_hud(
            annotated_frame,
            monitoring_status,
            object_status,
            behavior_status,
            fps,
        )

        alerts = build_alerts(monitoring_status, object_status, behavior_status)

        payload = {
            "monitoring": monitoring_status,
            "objects": object_status,
            "behavior": behavior_status,
            "detections": detections,
            "alerts": alerts,
            "cheating_detected": len(alerts) > 0,
            "fps": round(fps, 1),
        }
        return annotated_frame, payload

    def close(self) -> None:
        self.behavior_analyzer.close()


class ProctoringEngine:
    """Shared engine managing stateless image predictions and per-client stateful sessions."""

    def __init__(self, model_path: str | None = None):
        self.detector = ObjectDetector(model_path=model_path)
        self.face_recognizer = FaceRecognizer()
        self.image_behavior_analyzer = BehaviorAnalyzer(
            detection_confidence=0.5,
            looking_away_timeout=2.0,
            mode="image",
            calibrate=False,
        )
        self._image_lock = threading.Lock()

    def create_session(
        self,
        conf: float = 0.5,
        missing_timeout: float = 3.0,
        looking_away_timeout: float = 2.0,
    ) -> ProctoringSession:
        return ProctoringSession(
            detector=self.detector,
            conf=conf,
            missing_timeout=missing_timeout,
            looking_away_timeout=looking_away_timeout,
        )

    def predict_image(self, frame, conf: float = 0.5):
        """Run stateless single-frame proctoring analysis."""
        conf = max(0.05, min(0.95, float(conf)))
        t0 = time.perf_counter()
        face_frame = frame.copy()

        results = self.detector.predict(frame, conf=conf, iou=0.5, imgsz=640)
        result = results[0]
        annotated_frame, detections = annotate_static_detections(
            self.detector.model, frame, result
        )

        object_monitor = ObjectMonitor()
        object_status = object_monitor.update(result)

        # Count persons (class 4) and detect faces without mutating shared face memory
        person_count = 0
        if result.boxes is not None and len(result.boxes) > 0:
            class_ids = result.boxes.cls.int().cpu().tolist()
            person_count = class_ids.count(4)

        faces = self.face_recognizer.detect_faces(face_frame)
        face_count = 0 if faces is None else int(len(faces))

        monitoring_status = {
            "person_count": person_count,
            "multiple_persons": person_count > 1,
            "student_missing": person_count == 0 and face_count == 0,
            "student_status": "PRESENT" if (person_count > 0 or face_count > 0) else "NOT DETECTED",
            "primary_student_id": 1 if face_count > 0 else None,
            "detected_student_ids": list(range(1, face_count + 1)),
            "face_count": face_count,
        }

        with self._image_lock:
            behavior_status = self.image_behavior_analyzer.analyze(face_frame)

        fps = 1.0 / max(time.perf_counter() - t0, 1e-6)

        annotated_frame = draw_hud(
            annotated_frame,
            monitoring_status,
            object_status,
            behavior_status,
            fps,
        )

        alerts = build_alerts(monitoring_status, object_status, behavior_status)

        return annotated_frame, {
            "monitoring": monitoring_status,
            "objects": object_status,
            "behavior": behavior_status,
            "detections": detections,
            "alerts": alerts,
            "cheating_detected": len(alerts) > 0,
            "fps": round(fps, 1),
            "conf": round(conf, 2),
        }

    def process_video(
        self,
        input_path: str,
        output_path: str,
        conf: float = 0.5,
        missing_timeout: float = 3.0,
        looking_away_timeout: float = 2.0,
    ) -> dict:
        """Process an uploaded video file through a dedicated ProctoringSession."""
        conf = max(0.05, min(0.95, float(conf)))
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError("Cannot open uploaded video file.")

        video_fps = cap.get(cv2.CAP_PROP_FPS)
        if not video_fps or video_fps <= 0 or video_fps > 120:
            video_fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            cap.release()
            raise ValueError("Uploaded video has invalid dimensions.")

        raw_output_path = f"{output_path}.raw.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(raw_output_path, fourcc, video_fps, (width, height))

        session = self.create_session(
            conf=conf,
            missing_timeout=missing_timeout,
            looking_away_timeout=looking_away_timeout,
        )

        frame_idx = 0
        fps_sum = 0.0
        max_persons = 0
        multiple_person_frames = 0
        student_missing_frames = 0
        looking_away_confirmed_frames = 0
        peak_object_counts: dict[str, int] = {}
        triggered_alerts: set[str] = set()
        last_behavior: dict = {}

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                sim_time = frame_idx / float(video_fps)
                annotated, payload = session.process_frame(
                    frame,
                    conf=conf,
                    current_time=sim_time,
                )
                writer.write(annotated)

                frame_idx += 1
                fps_sum += payload["fps"]

                mon = payload["monitoring"]
                obj = payload["objects"]
                beh = payload["behavior"]
                last_behavior = beh

                max_persons = max(max_persons, mon["person_count"])
                if mon["multiple_persons"]:
                    multiple_person_frames += 1
                if mon["student_missing"]:
                    student_missing_frames += 1
                if beh.get("away_confirmed"):
                    looking_away_confirmed_frames += 1

                for name, count in obj["object_counts"].items():
                    peak_object_counts[name] = max(peak_object_counts.get(name, 0), count)

                for alert in payload["alerts"]:
                    triggered_alerts.add(alert)
        finally:
            cap.release()
            writer.release()
            session.close()

        if frame_idx == 0:
            if os.path.exists(raw_output_path):
                os.remove(raw_output_path)
            raise ValueError("Uploaded video contained no readable frames.")

        # Re-encode to H.264 if ffmpeg is available so browsers can stream it directly
        if shutil.which("ffmpeg"):
            cmd = [
                "ffmpeg",
                "-y",
                "-i",
                raw_output_path,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                output_path,
            ]
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if proc.returncode == 0 and os.path.exists(output_path):
                os.remove(raw_output_path)
            else:
                os.replace(raw_output_path, output_path)
        else:
            os.replace(raw_output_path, output_path)

        alerts_sorted = sorted(triggered_alerts)
        return {
            "frames_processed": frame_idx,
            "video_fps": round(float(video_fps), 2),
            "avg_processing_fps": round(fps_sum / frame_idx, 1),
            "conf": round(conf, 2),
            "max_persons_detected": max_persons,
            "multiple_person_frames": multiple_person_frames,
            "student_missing_frames": student_missing_frames,
            "looking_away_count": last_behavior.get("looking_away_count", 0),
            "looking_away_confirmed_frames": looking_away_confirmed_frames,
            "peak_object_counts": peak_object_counts,
            "alerts": alerts_sorted,
            "cheating_detected": len(alerts_sorted) > 0,
        }

    def close(self) -> None:
        self.image_behavior_analyzer.close()
