import time


PERSON_CLASS_ID = 4


class StudentMonitor:
    """Tracks person count, multiple-person presence, primary student identity, and absence."""

    def __init__(self, missing_timeout: float = 3.0):
        self.missing_timeout = missing_timeout
        self.primary_student_id: int | None = None
        self.last_seen_time: float | None = None

        self.person_count = 0
        self.multiple_persons = False
        self.student_missing = False

    def reset(self) -> None:
        self.primary_student_id = None
        self.last_seen_time = None
        self.person_count = 0
        self.multiple_persons = False
        self.student_missing = False

    def set_primary_student(self, student_id: int, current_time: float | None = None) -> None:
        self.primary_student_id = student_id
        self.last_seen_time = time.time() if current_time is None else current_time
        self.student_missing = False

    def update(self, result, frame, face_recognizer, current_time: float | None = None) -> dict:
        now = time.time() if current_time is None else current_time

        # 1. Count detected persons using YOLO (class 4 = person)
        person_count = 0
        if result.boxes is not None and len(result.boxes) > 0:
            class_ids = result.boxes.cls.int().cpu().tolist()
            if result.boxes.id is not None:
                track_ids = result.boxes.id.int().cpu().tolist()
                person_ids = {
                    track_id
                    for class_id, track_id in zip(class_ids, track_ids)
                    if class_id == PERSON_CLASS_ID
                }
                person_count = len(person_ids)
            else:
                person_count = class_ids.count(PERSON_CLASS_ID)

        self.person_count = person_count
        self.multiple_persons = self.person_count > 1

        # 2. Identify faces using Face Recognition
        face_results = face_recognizer.identify(frame)
        detected_student_ids: list[int] = []

        for face_result in face_results:
            student_id = face_result["student_id"]
            if student_id is None:
                embedding = face_result.get("embedding")
                if embedding is None:
                    embedding = face_recognizer.get_embedding(frame, face_result["face"])
                student_id = face_recognizer.register_student(embedding)
            detected_student_ids.append(student_id)

        # 3. Lock onto the first detected student as the primary student
        if self.primary_student_id is None and detected_student_ids:
            self.primary_student_id = detected_student_ids[0]

        # 4. Check whether the primary student is present
        if (
            self.primary_student_id is not None
            and self.primary_student_id in detected_student_ids
        ):
            self.last_seen_time = now
            self.student_missing = False
        elif self.last_seen_time is not None:
            elapsed = now - self.last_seen_time
            self.student_missing = elapsed >= self.missing_timeout

        student_status = (
            "MISSING"
            if self.student_missing
            else "PRESENT"
            if self.primary_student_id is not None
            else "NOT DETECTED"
        )

        return {
            "person_count": self.person_count,
            "multiple_persons": self.multiple_persons,
            "student_missing": self.student_missing,
            "student_status": student_status,
            "primary_student_id": self.primary_student_id,
            "detected_student_ids": detected_student_ids,
        }
