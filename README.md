# Students Tracking & Exam Proctoring API

Containerized **FastAPI** microservice packaging the Computer Vision exam-proctoring models for deployment on **Azure Container Apps (ACA)** via **GitHub Container Registry (GHCR)**.

## Included CV Models (`models/`)

| Model | File | Purpose |
|---|---|---|
| **YOLO11n** (custom) | `models/best.pt` | Detects `book`, `cell phone`, `headphone`, `laptop`, `person`, `tv` (`Extra Screen`) + BoT-SORT tracking |
| **YuNet** | `models/face_detection_yunet_2026may.onnx` | Face detection |
| **SFace** | `models/face_recognition_sface_2021dec.onnx` | Student identity embedding & cosine similarity verification |
| **MediaPipe Face Landmarker** | `models/face_landmarker.task` | 3D head-pose (`solvePnP`) & iris eye-gaze tracking |

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Service metadata & endpoint list |
| `GET` | `/health` | Health check probe for Azure Container Apps |
| `POST` | `/predict/image` | Upload an image (`file`, optional `conf=0.5`) → returns detections, monitoring, objects, behavior, alerts & `/outputs/<id>.jpg` |
| `POST` | `/predict/video` | Upload a video (`file`, optional `conf=0.5`, `missing_timeout=3.0`, `looking_away_timeout=2.0`) → returns aggregated stats & `/outputs/<id>.mp4` |
| `WS` | `/ws/live` | Live webcam frame stream (`?conf=0.5&missing_timeout=3.0&looking_away_timeout=2.0&return_frame=true`) |
| `GET` | `/outputs/{file}` | Serves generated annotated images and videos |

### WebSocket `/ws/live` Protocol

* **Send binary frame:** Raw JPEG/PNG bytes → receives JSON with `monitoring`, `objects`, `behavior`, `detections`, `alerts`, `cheating_detected`, `fps`, `conf`, and base64 JPEG `frame` (when `return_frame=true`).
* **Send JSON control message:**
  * `{"conf": 0.45}` — Update YOLO confidence threshold live.
  * `{"action": "recalibrate"}` — Recalibrate the 30-frame neutral head-pose baseline.
  * `{"action": "reset"}` — Reset tracker, registered faces, and counters.
  * `{"action": "register_face", "image": "<base64-jpeg>"}` — Pre-enroll the primary student's reference face before streaming frames.

## Local Run

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Or double-click `Run.bat` on Windows. Interactive Swagger docs are available at `http://localhost:8000/docs`.

## Docker & Azure Container Apps (ACA)

Pushing to `main` automatically runs `.github/workflows/deploy.yaml`, which builds and pushes:

```text
ghcr.io/<github-username>/students-tracking-api:latest
```

### Recommended ACA Settings

* **Image:** `ghcr.io/mohameddokun/students-tracking-api:latest` (make the GHCR package public or configure GHCR credentials in ACA)
* **Ingress:** External, Target Port `8000`, Transport `Auto` (supports HTTP + WebSockets)
* **Resources:** `2.0 vCPU` / `4.0 GiB RAM` (recommended for YOLO11n + SFace + MediaPipe CPU inference)
* **Health Probe:** HTTP GET `/health` on port `8000` (initial delay `30s` for model loading)
