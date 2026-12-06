"""
server.py
---------
FastAPI backend for GeoFish AI dashboard (multi-detector + multi-classifier).
Run with:
    uvicorn server:app --host 0.0.0.0 --port 8000
"""
import base64
import io
import tempfile
import uuid
from collections import Counter, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from PIL import Image

from classifier_registry import ClassifierRegistry
from detector_registry import DetectorRegistry
from geofish_core import BLOCKED_KEYWORDS, MIN_CONF, MIN_MARGIN, NON_SPECIES, predict_probs

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(tempfile.gettempdir()) / "geofish_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

detectors = DetectorRegistry(BASE_DIR / "models" / "detectors", default="yolo11m", max_cached=2)
classifiers = ClassifierRegistry(BASE_DIR / "models" / "classifiers", device=DEVICE, default="efficientnetv2_s", max_cached=2)

TRACKER_YAML = str(BASE_DIR / "custom_tracker.yaml") if (BASE_DIR / "custom_tracker.yaml").is_file() else "bytetrack.yaml"

app = FastAPI(title="GeoFish AI Console")

video_files = {}
live_stats = {
    "model": None,
    "classifier": None,
    "status": "idle",
    "active_count": 0,
    "species_counts": {},
    "unsure": 0,
}


def encode_jpg_b64(bgr_img):
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise RuntimeError("Failed to encode image")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def top3_from_probs(probs_1d, class_names):
    k = min(3, len(class_names))
    top_p, top_i = torch.topk(probs_1d, k)
    return [
        {"species": class_names[i.item()], "confidence": round(p.item() * 100, 1)}
        for p, i in zip(top_p, top_i)
    ]


@app.get("/")
def index():
    html_path = BASE_DIR / "index.html"
    if not html_path.is_file():
        raise HTTPException(404, "index.html not found")
    return FileResponse(str(html_path))


@app.get("/api/info")
def api_info():
    return {
        "detectors": detectors.ids(),
        "classifiers": classifiers.ids(),
        "device": DEVICE.type,
    }


@app.get("/api/models")
def api_models():
    return {"models": detectors.describe(), "default": detectors.default}


@app.get("/api/classifiers")
def api_classifiers():
    return {"classifiers": classifiers.describe(), "default": classifiers.default}


@app.post("/api/predict-image")
async def api_predict_image(
    file: UploadFile = File(...),
    mode: str = Form("pipeline"),
    conf: float = Form(0.25),
    model: str | None = Form(None),
    classifier: str | None = Form(None),
):
    raw = await file.read()
    try:
        pil_img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(400, f"Invalid image: {e}")

    try:
        clf_entry = classifiers.get(classifier)
    except KeyError:
        raise HTTPException(404, f"Classifier '{classifier}' not found")

    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    fh, fw = bgr.shape[:2]
    detections_out = []
    model_used = None

    if mode == "classify" or detectors.empty:
        with clf_entry["lock"]:
            probs = predict_probs(clf_entry["model"], [clf_entry["transform"](pil_img)], DEVICE)[0]
        top3 = top3_from_probs(probs, clf_entry["classes"])
        detections_out.append({
            "id": 1,
            "species": top3[0]["species"],
            "confidence": top3[0]["confidence"],
            "top3": top3,
        })
    else:
        try:
            det_entry = detectors.get(model)
        except KeyError:
            raise HTTPException(404, f"Detector '{model}' not found")
        model_used = det_entry["id"]

        with det_entry["lock"]:
            res = det_entry["model"].predict(bgr, conf=conf, imgsz=det_entry["imgsz"], verbose=False)[0]

        boxes = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) else []
        tensors, kept_boxes = [], []
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            w, h = x2 - x1, y2 - y1
            px, py = int(w * 0.15), int(h * 0.15)
            crop = bgr[max(0, y1 - py):min(fh, y2 + py), max(0, x1 - px):min(fw, x2 + px)]
            if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
                continue
            tensors.append(clf_entry["transform"](Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
            kept_boxes.append((x1, y1, x2, y2))

        if tensors:
            with clf_entry["lock"]:
                probs_batch = predict_probs(clf_entry["model"], tensors, DEVICE)
            for idx, ((x1, y1, x2, y2), probs) in enumerate(zip(kept_boxes, probs_batch), 1):
                top3 = top3_from_probs(probs, clf_entry["classes"])
                sp, cf = top3[0]["species"], top3[0]["confidence"]
                detections_out.append({"id": idx, "species": sp, "confidence": cf, "top3": top3})
                cv2.rectangle(bgr, (x1, y1), (x2, y2), (16, 185, 129), 2)
                cv2.putText(bgr, f"#{idx} {sp} {cf:.0f}%", (x1, max(y1 - 8, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (16, 185, 129), 2)

    return {
        "annotated_image": encode_jpg_b64(bgr),
        "model_used": model_used,
        "classifier_used": clf_entry["id"],
        "detections": detections_out,
    }


@app.post("/api/upload-video")
async def api_upload_video(file: UploadFile = File(...)):
    vid_id = uuid.uuid4().hex[:12]
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    dest = UPLOAD_DIR / f"{vid_id}{suffix}"
    with open(dest, "wb") as f:
        f.write(await file.read())
    video_files[vid_id] = dest
    return {"video_id": vid_id}


@app.get("/api/live-stats")
def api_live_stats():
    return live_stats


@app.get("/api/video-stream/{video_id}")
def api_video_stream(
    video_id: str,
    model: str | None = Query(None),
    classifier: str | None = Query(None),
):
    if video_id not in video_files or not video_files[video_id].is_file():
        raise HTTPException(404, "Video not found")
    try:
        det_id, yolo_model, imgsz = detectors.fresh(model)
    except KeyError:
        raise HTTPException(404, f"Detector '{model}' not found")
    try:
        clf_entry = classifiers.get(classifier)
    except KeyError:
        raise HTTPException(404, f"Classifier '{classifier}' not found")

    class_names = clf_entry["classes"]
    blocked = {i for i, n in enumerate(class_names) if any(b in n.lower() for b in BLOCKED_KEYWORDS)}
    non_species = {i for i, n in enumerate(class_names) if n.lower() in NON_SPECIES}
    display_species = [n for i, n in enumerate(class_names) if i not in blocked and i not in non_species]

    def generate():
        cap = cv2.VideoCapture(str(video_files[video_id]))
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        min_area, max_area = 1500, fw * fh * 0.15

        active_fish, track_history = {}, {}
        frame_idx = 0

        live_stats.update({
            "model": det_id,
            "classifier": clf_entry["id"],
            "status": "running",
            "active_count": 0,
            "species_counts": {sp: 0 for sp in display_species},
            "unsure": 0,
        })

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                res = yolo_model.track(
                    frame, conf=0.18, iou=0.50, imgsz=imgsz, max_det=1500,
                    persist=True, tracker=TRACKER_YAML, verbose=False,
                )[0]

                species_counts = {sp: 0 for sp in display_species}
                unsure_count = 0

                if res.boxes is not None and len(res.boxes):
                    boxes = res.boxes.xyxy.cpu().numpy()
                    ids = (
                        res.boxes.id.cpu().numpy().astype(int)
                        if res.boxes.id is not None
                        else np.zeros(len(boxes), dtype=int)
                    )
                else:
                    boxes, ids = [], []

                dets, tensors = [], []
                for box, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = map(int, box)
                    w, h = x2 - x1, y2 - y1
                    if w * h < min_area or w * h > max_area:
                        continue
                    px, py = int(w * 0.15), int(h * 0.15)
                    crop = frame[max(0, y1 - py):min(fh, y2 + py), max(0, x1 - px):min(fw, x2 + px)]
                    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
                        continue
                    tensors.append(clf_entry["transform"](Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
                    dets.append((x1, y1, x2, y2, int(tid)))

                if tensors:
                    with clf_entry["lock"]:
                        probs = predict_probs(clf_entry["model"], tensors, DEVICE)
                    k = min(2, probs.shape[1])
                    top_p, top_i = torch.topk(probs, k, dim=1)

                    for j, (x1, y1, x2, y2, tid) in enumerate(dets):
                        p1 = top_p[j][0].item()
                        p2 = top_p[j][1].item() if k > 1 else 0.0
                        pred_idx = top_i[j][0].item()

                        if pred_idx in blocked or pred_idx in non_species or p1 < MIN_CONF or (p1 - p2) < MIN_MARGIN:
                            instant = "Unrecognised"
                        else:
                            instant = class_names[pred_idx]

                        if tid != 0:
                            active_fish[tid] = frame_idx
                            hist = track_history.setdefault(tid, deque(maxlen=10))
                            hist.append(instant)
                            smoothed = Counter(hist).most_common(1)[0][0]
                        else:
                            smoothed = instant

                        if smoothed in species_counts:
                            color = (16, 185, 129)
                            label = f"{smoothed} {p1 * 100:.0f}% [ID:{tid}]"
                            species_counts[smoothed] += 1
                        else:
                            color = (0, 165, 255)
                            label = f"Unsure [ID:{tid}]"
                            unsure_count += 1

                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                        cv2.putText(frame, label, (x1, max(y1 - 8, 12)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

                active_fish = {k: v for k, v in active_fish.items() if frame_idx - v < 12}
                track_history = {k: v for k, v in track_history.items() if k in active_fish}

                live_stats.update({
                    "active_count": len(active_fish),
                    "species_counts": species_counts,
                    "unsure": unsure_count,
                })

                ok, jpg = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
                frame_idx += 1
        finally:
            cap.release()
            live_stats["status"] = "done"

    return StreamingResponse(generate(), media_type="multipart/x-mixed-replace; boundary=frame")