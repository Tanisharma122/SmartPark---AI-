"""Shared YOLOv11 detection & rendering pipeline for CAM-04 (Dholakpur Institute).

Runs YOLOv11s on video frames, tests ground-contact points against calibrated
4-point bay polygons (`custom_bounding_boxes.json`), renders a clean dark-glass
HUD overlay, and exports `live_status.json` + annotated MP4 output.
"""

import json
import shutil
import subprocess
import time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO


BACKEND_DIR = Path(__file__).resolve().parent
CAM04_DIR = BACKEND_DIR / "cam04_dholakpur"
MODEL_PATH = BACKEND_DIR / "models" / "yolo11s.pt"
BOXES_PATH = CAM04_DIR / "custom_bounding_boxes.json"
VIDEO_PATH = CAM04_DIR / "video-2.mp4"
OUTPUT_VIDEO = CAM04_DIR / "test_detection_output.mp4"
LIVE_STATUS_JSON = CAM04_DIR / "live_status.json"
TELEMETRY_JSON = CAM04_DIR / "frame_telemetry.json"

TARGET_SIZE = (1024, 548)

# Sleek BGR palette
COL_FREE_FILL = (140, 215, 65)
COL_FREE_LINE = (157, 229, 46)
COL_OCC_FILL = (100, 75, 245)
COL_OCC_LINE = (109, 77, 255)
COL_CAR_DOT = (180, 215, 255)
COL_BIKE_DOT = (255, 214, 92)
COL_HUD_BG = (14, 14, 18)


def load_bays(boxes_path: Path = BOXES_PATH) -> list[tuple[str, np.ndarray]]:
    """Load marked 4-point bay polygons from JSON."""
    raw = json.loads(boxes_path.read_text(encoding="utf-8"))
    return [
        (item["id"], np.array(item["points"], dtype=np.int32).reshape((-1, 1, 2)))
        for item in raw
    ]


def draw_pill(img: np.ndarray, text: str, cx: int, cy: int) -> None:
    """Draw a compact, semi-transparent dark pill tag (`car` / `bike`)."""
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, 0.34
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    px, py = 5, 3
    x1, y1 = max(0, cx - tw // 2 - px), max(0, cy - th - py * 2)
    x2, y2 = min(img.shape[1] - 1, cx + tw // 2 + px), min(img.shape[0] - 1, cy)

    roi = img[y1:y2, x1:x2]
    if roi.size:
        bg = np.full_like(roi, COL_HUD_BG)
        img[y1:y2, x1:x2] = cv2.addWeighted(bg, 0.78, roi, 0.22, 0)
    cv2.rectangle(img, (x1, y1), (x2, y2), (92, 163, 198), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x1 + px, y2 - py), font, scale, (240, 236, 228), 1, cv2.LINE_AA)


def process_frame(
    model: YOLO,
    frame: np.ndarray,
    bays: list[tuple[str, np.ndarray]],
) -> tuple[np.ndarray, dict]:
    """Run YOLOv11 inference on one frame and return (annotated_frame, status_dict)."""
    resized = cv2.resize(frame, TARGET_SIZE)
    results = model.predict(resized, classes=[2, 3], conf=0.20, iou=0.65, verbose=False)

    # Project slightly below bbox center (0.62 height) to match ground-contact tires
    vehicles: list[tuple[int, int, str]] = []
    bike_count = 0
    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            lbl = "bike" if cls_id == 3 else "car"
            if cls_id == 3:
                bike_count += 1
            gx = int((x1 + x2) / 2)
            gy = int(y1 + (y2 - y1) * 0.62)
            vehicles.append((gx, gy, lbl))

    overlay = resized.copy()
    bay_states: list[dict] = []
    occ_count = 0

    for bay_id, poly in bays:
        occupied = any(cv2.pointPolygonTest(poly, (gx, gy), False) >= 0 for gx, gy, _ in vehicles)
        bay_states.append({"id": bay_id, "state": "occupied" if occupied else "free"})
        if occupied:
            occ_count += 1
            cv2.fillPoly(overlay, [poly], COL_OCC_FILL)
        else:
            cv2.fillPoly(overlay, [poly], COL_FREE_FILL)

    vis = cv2.addWeighted(overlay, 0.20, resized, 0.80, 0)

    for (_bay_id, poly), st in zip(bays, bay_states):
        col = COL_OCC_LINE if st["state"] == "occupied" else COL_FREE_LINE
        cv2.polylines(vis, [poly], True, col, 1, cv2.LINE_AA)

    for gx, gy, lbl in vehicles:
        dot_col = COL_BIKE_DOT if lbl == "bike" else COL_CAR_DOT
        cv2.circle(vis, (gx, gy), 3, dot_col, -1, cv2.LINE_AA)
        draw_pill(vis, lbl, gx, gy - 5)

    free_count = len(bays) - occ_count
    hud_overlay = vis.copy()
    cv2.rectangle(hud_overlay, (14, 12), (565, 42), COL_HUD_BG, -1)
    vis = cv2.addWeighted(hud_overlay, 0.78, vis, 0.22, 0)
    cv2.rectangle(vis, (14, 12), (565, 42), (92, 163, 198), 1, cv2.LINE_AA)
    hud_txt = f"CAM-04  |  TOTAL {len(bays)}  |  OCC {occ_count}  |  FREE {free_count}  |  BIKES {bike_count}"
    cv2.putText(vis, hud_txt, (26, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 236, 228), 1, cv2.LINE_AA)

    status = {
        "camera_id": "CAM-04",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total": len(bays),
        "occupied": occ_count,
        "free": free_count,
        "bikes": bike_count,
        "bays": bay_states,
    }
    return vis, status


def export_video() -> None:
    """Process full video-2.mp4, save test_detection_output.mp4 and live_status.json."""
    bays = load_bays()
    model = YOLO(str(MODEL_PATH))

    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {VIDEO_PATH}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    raw_video = CAM04_DIR / "_raw_mp4v.mp4"
    out = cv2.VideoWriter(str(raw_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, TARGET_SIZE)

    frame_idx = 0
    last_status = {}
    telemetry = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        vis, last_status = process_frame(model, frame, bays)
        out.write(vis)
        telemetry.append({
            "frame": frame_idx,
            "occupied": last_status["occupied"],
            "free": last_status["free"],
            "bikes": last_status["bikes"],
            "bays": last_status["bays"],
        })
        frame_idx += 1

    cap.release()
    out.release()

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(raw_video),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                str(OUTPUT_VIDEO),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw_video.unlink(missing_ok=True)
    else:
        raw_video.replace(OUTPUT_VIDEO)

    LIVE_STATUS_JSON.write_text(json.dumps(last_status, indent=2), encoding="utf-8")
    TELEMETRY_JSON.write_text(json.dumps({"fps": fps, "frames": telemetry}), encoding="utf-8")
    print(f"[Export] Processed {frame_idx} frames -> {OUTPUT_VIDEO}")
    print(f"[Export] Saved slot snapshot -> {LIVE_STATUS_JSON} & {TELEMETRY_JSON}")


if __name__ == "__main__":
    export_video()
