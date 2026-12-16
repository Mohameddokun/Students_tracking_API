import os
from pathlib import Path
import threading

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DETECTOR_MODEL = Path(
    os.getenv(
        "FACE_DETECTOR_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "face_detection_yunet_2026may.onnx"),
    )
)

RECOGNIZER_MODEL = Path(
    os.getenv(
        "FACE_RECOGNIZER_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "face_recognition_sface_2021dec.onnx"),
    )
)


class FaceRecognizer:
    """OpenCV YuNet face detector + SFace face recognizer with cosine similarity matching."""

    def __init__(self, similarity_threshold: float = 0.363):
        if not DETECTOR_MODEL.is_file():
            raise FileNotFoundError(f"YuNet model not found: {DETECTOR_MODEL}")
        if not RECOGNIZER_MODEL.is_file():
            raise FileNotFoundError(f"SFace model not found: {RECOGNIZER_MODEL}")

        self.detector = cv2.FaceDetectorYN.create(
            str(DETECTOR_MODEL),
            "",
            (320, 320),
            0.8,
            0.3,
            5000,
        )

        self.recognizer = cv2.FaceRecognizerSF.create(
            str(RECOGNIZER_MODEL),
            "",
        )

        self.similarity_threshold = similarity_threshold
        self.known_faces: dict[int, np.ndarray] = {}
        self.next_student_id = 1
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.known_faces.clear()
            self.next_student_id = 1

    def detect_faces(self, frame):
        height, width = frame.shape[:2]
        with self._lock:
            self.detector.setInputSize((width, height))
            _, faces = self.detector.detect(frame)
        return faces

    def get_embedding(self, frame, face) -> np.ndarray:
        with self._lock:
            aligned_face = self.recognizer.alignCrop(frame, face)
            embedding = self.recognizer.feature(aligned_face)
        return embedding

    def identify(self, frame) -> list[dict]:
        faces = self.detect_faces(frame)
        results: list[dict] = []

        if faces is None or len(faces) == 0:
            return results

        for face in faces:
            embedding = self.get_embedding(frame, face)

            best_id = None
            best_similarity = -1.0

            with self._lock:
                for student_id, known_embedding in self.known_faces.items():
                    similarity = float(
                        self.recognizer.match(
                            embedding,
                            known_embedding,
                            cv2.FaceRecognizerSF_FR_COSINE,
                        )
                    )
                    if similarity > best_similarity:
                        best_similarity = similarity
                        best_id = student_id

            if (
                best_id is not None
                and best_similarity >= self.similarity_threshold
            ):
                student_id = best_id
                status = "KNOWN"
            else:
                student_id = None
                status = "UNKNOWN"

            results.append(
                {
                    "student_id": student_id,
                    "status": status,
                    "similarity": round(best_similarity, 4),
                    "face": face,
                    "embedding": embedding,
                }
            )

        return results

    def register_student(self, embedding: np.ndarray) -> int:
        with self._lock:
            student_id = self.next_student_id
            self.known_faces[student_id] = embedding.copy()
            self.next_student_id += 1
        return student_id

    def register_from_frame(self, frame) -> int | None:
        """Detect the largest face in a reference image and enroll it."""
        faces = self.detect_faces(frame)
        if faces is None or len(faces) == 0:
            return None

        # Choose the largest detected face (width * height)
        largest_face = max(faces, key=lambda f: float(f[2] * f[3]))
        embedding = self.get_embedding(frame, largest_face)
        return self.register_student(embedding)
