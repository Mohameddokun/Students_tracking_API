import os
from pathlib import Path
import time

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(
    os.getenv(
        "FACE_LANDMARKER_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "face_landmarker.task"),
    )
)


class BehaviorAnalyzer:
    """MediaPipe Face Landmarker head-pose and eye-gaze analyzer."""

    def __init__(
        self,
        detection_confidence: float = 0.5,
        looking_away_timeout: float = 2.0,
        mode: str = "video",
        calibrate: bool | None = None,
        head_calibration_frames: int = 30,
    ):
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Face Landmarker model not found: {MODEL_PATH}"
            )

        self.mode = mode.lower()
        running_mode = (
            vision.RunningMode.IMAGE
            if self.mode == "image"
            else vision.RunningMode.VIDEO
        )

        base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_faces=2,
            min_face_detection_confidence=detection_confidence,
            min_face_presence_confidence=detection_confidence,
            min_tracking_confidence=detection_confidence,
        )

        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.looking_away_timeout = looking_away_timeout
        self.calibrate = (self.mode != "image") if calibrate is None else calibrate
        self.head_calibration_frames = head_calibration_frames

        self.away_start_time: float | None = None
        self.looking_away_count = 0
        self.was_looking_away = False
        self.last_timestamp_ms = 0

        self.head_pose_samples: list[tuple[float, float]] = []
        self.head_baseline: tuple[float, float] | None = (
            None if self.calibrate else (0.0, 0.0)
        )

    def reset(self) -> None:
        self.away_start_time = None
        self.looking_away_count = 0
        self.was_looking_away = False
        self.recalibrate()

    def recalibrate(self) -> None:
        self.head_pose_samples = []
        self.head_baseline = None if self.calibrate else (0.0, 0.0)

    def analyze_head(self, landmarks, frame_shape) -> str:
        height, width = frame_shape[:2]

        # 2D facial landmarks: nose tip, chin, eye corners, mouth corners
        image_points = np.array(
            [
                (landmarks[1].x * width, landmarks[1].y * height),
                (landmarks[152].x * width, landmarks[152].y * height),
                (landmarks[33].x * width, landmarks[33].y * height),
                (landmarks[263].x * width, landmarks[263].y * height),
                (landmarks[61].x * width, landmarks[61].y * height),
                (landmarks[291].x * width, landmarks[291].y * height),
            ],
            dtype="double",
        )

        # Approximate 3D face model
        model_points = np.array(
            [
                (0.0, 0.0, 0.0),
                (0.0, -330.0, -65.0),
                (-225.0, 170.0, -135.0),
                (225.0, 170.0, -135.0),
                (-150.0, -150.0, -125.0),
                (150.0, -150.0, -125.0),
            ],
            dtype="double",
        )

        focal_length = width
        center = (width / 2, height / 2)
        camera_matrix = np.array(
            [
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1],
            ],
            dtype="double",
        )
        distortion = np.zeros((4, 1))

        success, rotation_vector, _ = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            distortion,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return "UNKNOWN"

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles = cv2.RQDecomp3x3(rotation_matrix)[0]

        pitch = (float(angles[0]) + 180.0) % 360.0 - 180.0
        yaw = (float(angles[1]) + 180.0) % 360.0 - 180.0

        # Calibrate neutral head position
        if self.head_baseline is None:
            self.head_pose_samples.append((pitch, yaw))
            if len(self.head_pose_samples) < self.head_calibration_frames:
                return "CALIBRATING"

            self.head_baseline = (
                float(np.median([p for p, _ in self.head_pose_samples])),
                float(np.median([y for _, y in self.head_pose_samples])),
            )

        baseline_pitch, baseline_yaw = self.head_baseline
        pitch_difference = ((pitch - baseline_pitch + 180.0) % 360.0) - 180.0
        yaw_difference = ((yaw - baseline_yaw + 180.0) % 360.0) - 180.0

        if yaw_difference > 15:
            return "RIGHT"
        if yaw_difference < -15:
            return "LEFT"

        if pitch_difference < -10:
            return "UP"
        if pitch_difference > 10:
            return "DOWN"

        return "FORWARD"

    def analyze_eyes(self, landmarks) -> str:
        if len(landmarks) < 478:
            return "UNAVAILABLE"

        left_iris = landmarks[468]
        right_iris = landmarks[473]

        left_eye_outer = landmarks[33]
        left_eye_inner = landmarks[133]
        right_eye_inner = landmarks[362]
        right_eye_outer = landmarks[263]

        left_eye_top = landmarks[159]
        left_eye_bottom = landmarks[145]
        right_eye_top = landmarks[386]
        right_eye_bottom = landmarks[374]

        left_min_x = min(left_eye_outer.x, left_eye_inner.x)
        left_max_x = max(left_eye_outer.x, left_eye_inner.x)
        right_min_x = min(right_eye_inner.x, right_eye_outer.x)
        right_max_x = max(right_eye_inner.x, right_eye_outer.x)

        left_x_ratio = (left_iris.x - left_min_x) / max(left_max_x - left_min_x, 1e-6)
        right_x_ratio = (right_iris.x - right_min_x) / max(right_max_x - right_min_x, 1e-6)
        horizontal_ratio = (left_x_ratio + right_x_ratio) / 2.0

        left_y_ratio = (left_iris.y - left_eye_top.y) / max(left_eye_bottom.y - left_eye_top.y, 1e-6)
        right_y_ratio = (right_iris.y - right_eye_top.y) / max(right_eye_bottom.y - right_eye_top.y, 1e-6)
        vertical_ratio = (left_y_ratio + right_y_ratio) / 2.0

        if horizontal_ratio < 0.38:
            return "LEFT"
        if horizontal_ratio > 0.62:
            return "RIGHT"
        if vertical_ratio < 0.35:
            return "UP"
        if vertical_ratio > 0.5:
            return "DOWN"

        return "CENTER"

    def analyze(self, frame, current_time: float | None = None) -> dict:
        now = time.time() if current_time is None else current_time
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        if self.mode == "image":
            result = self.landmarker.detect(mp_image)
        else:
            timestamp_ms = max(int(now * 1000), self.last_timestamp_ms + 1)
            self.last_timestamp_ms = timestamp_ms
            result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            self.away_start_time = None
            self.was_looking_away = False
            return {
                "face_detected": False,
                "head_direction": "UNKNOWN",
                "eye_direction": "UNKNOWN",
                "looking_away": False,
                "looking_away_duration": 0.0,
                "looking_away_count": self.looking_away_count,
                "away_confirmed": False,
            }

        landmarks = result.face_landmarks[0]
        head_direction = self.analyze_head(landmarks, frame.shape)
        eye_direction = self.analyze_eyes(landmarks)

        looking_away = (
            head_direction not in ("FORWARD", "CALIBRATING", "UNKNOWN")
            or eye_direction not in ("CENTER", "UNAVAILABLE")
        )

        if self.mode == "image":
            away_duration = 0.0
            away_confirmed = looking_away
            away_count = 1 if looking_away else 0
        else:
            if looking_away:
                if not self.was_looking_away:
                    self.looking_away_count += 1
                if self.away_start_time is None:
                    self.away_start_time = now
                away_duration = now - self.away_start_time
            else:
                self.away_start_time = None
                away_duration = 0.0

            self.was_looking_away = looking_away
            away_confirmed = away_duration >= self.looking_away_timeout
            away_count = self.looking_away_count

        return {
            "face_detected": True,
            "head_direction": head_direction,
            "eye_direction": eye_direction,
            "looking_away": looking_away,
            "looking_away_duration": round(float(away_duration), 2),
            "looking_away_count": away_count,
            "away_confirmed": away_confirmed,
        }

    def close(self) -> None:
        if self.landmarker is not None:
            self.landmarker.close()
            self.landmarker = None
