import base64
from contextlib import asynccontextmanager
import json
import os
import shutil
import uuid

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from src.proctoring import ProctoringEngine


os.makedirs("outputs", exist_ok=True)
os.makedirs("temp_uploads", exist_ok=True)

engine: ProctoringEngine | None = None


def get_engine() -> ProctoringEngine:
    global engine
    if engine is None:
        engine = ProctoringEngine()
    return engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_engine()
    yield
    if engine is not None:
        engine.close()


app = FastAPI(
    title="Students Tracking & Exam Proctoring API",
    version="1.0.0",
    description=(
        "Containerized FastAPI microservice for real-time online exam proctoring: "
        "YOLO11n + BoT-SORT prohibited object & multi-person detection, "
        "YuNet + SFace student identity verification, and MediaPipe head-pose & eye-gaze tracking."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")


@app.get("/")
def root():
    return {
        "service": "Students Tracking & Exam Proctoring API",
        "version": app.version,
        "endpoints": {
            "health": "GET /health",
            "predict_image": "POST /predict/image",
            "predict_video": "POST /predict/video",
            "live_websocket": "WS /ws/live",
            "docs": "GET /docs",
        },
    }


@app.get("/health")
def health():
    eng = get_engine()
    return {
        "status": "ok",
        "device": str(eng.detector.device),
        "classes": eng.detector.model.names,
    }


@app.post("/predict/image")
async def predict_image(
    file: UploadFile = File(...),
    conf: float = Form(0.5),
):
    raw = await file.read()
    arr = np.frombuffer(raw, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")

    annotated, stats = get_engine().predict_image(frame, conf=conf)
    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = os.path.join("outputs", out_name)
    cv2.imwrite(out_path, annotated)

    return {
        **stats,
        "output_url": f"/outputs/{out_name}",
    }


@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    conf: float = Form(0.5),
    missing_timeout: float = Form(3.0),
    looking_away_timeout: float = Form(2.0),
):
    ext = os.path.splitext(file.filename or "video.mp4")[1] or ".mp4"
    temp_in = os.path.join("temp_uploads", f"{uuid.uuid4().hex}{ext}")
    out_name = f"{uuid.uuid4().hex}.mp4"
    out_path = os.path.join("outputs", out_name)

    try:
        with open(temp_in, "wb") as buf:
            shutil.copyfileobj(file.file, buf)

        stats = get_engine().process_video(
            temp_in,
            out_path,
            conf=conf,
            missing_timeout=missing_timeout,
            looking_away_timeout=looking_away_timeout,
        )
        return {
            **stats,
            "video_url": f"/outputs/{out_name}",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        if os.path.exists(temp_in):
            os.remove(temp_in)


@app.websocket("/ws/live")
async def ws_live(
    websocket: WebSocket,
    conf: float = Query(0.5),
    missing_timeout: float = Query(3.0),
    looking_away_timeout: float = Query(2.0),
    return_frame: bool = Query(True),
):
    await websocket.accept()
    current_conf = max(0.05, min(0.95, float(conf)))
    session = get_engine().create_session(
        conf=current_conf,
        missing_timeout=missing_timeout,
        looking_away_timeout=looking_away_timeout,
    )

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            # Allow live configuration, reset, recalibration, or reference-face enrollment
            if message.get("text"):
                try:
                    data = json.loads(message["text"])
                except (ValueError, TypeError):
                    continue

                if "conf" in data:
                    try:
                        current_conf = max(0.05, min(0.95, float(data["conf"])))
                    except (ValueError, TypeError):
                        pass

                action = data.get("action")
                if action == "reset":
                    session.reset()
                    await websocket.send_json({"event": "session_reset", "ok": True})
                elif action == "recalibrate":
                    session.recalibrate()
                    await websocket.send_json({"event": "recalibrating", "ok": True})
                elif action == "register_face" and data.get("image"):
                    try:
                        img_b64 = data["image"].split(",")[-1]
                        img_bytes = base64.b64decode(img_b64)
                        ref_frame = cv2.imdecode(
                            np.frombuffer(img_bytes, np.uint8),
                            cv2.IMREAD_COLOR,
                        )
                        student_id = (
                            session.register_primary_face(ref_frame)
                            if ref_frame is not None
                            else None
                        )
                        await websocket.send_json(
                            {
                                "event": "face_registered",
                                "ok": student_id is not None,
                                "primary_student_id": student_id,
                            }
                        )
                    except Exception:
                        await websocket.send_json(
                            {
                                "event": "face_registered",
                                "ok": False,
                                "primary_student_id": None,
                            }
                        )
                continue

            frame_bytes = message.get("bytes")
            if not frame_bytes:
                continue

            arr = np.frombuffer(frame_bytes, np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                continue

            annotated, payload = session.process_frame(frame, conf=current_conf)
            response = {
                **payload,
                "conf": round(current_conf, 2),
            }

            if return_frame:
                ok, encoded = cv2.imencode(
                    ".jpg",
                    annotated,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 75],
                )
                if ok:
                    response["frame"] = base64.b64encode(encoded.tobytes()).decode("utf-8")

            await websocket.send_json(response)
    except WebSocketDisconnect:
        pass
    finally:
        session.close()
