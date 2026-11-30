"""Live YOLOv11 Detection Server for Phoenix Mall (PM-CAM-01).

Fetches frames from the live camera stream (falling back to the local
night-vision frame if offline), runs Ultralytics YOLOv11s car/truck/bike
detection against the marked `custom_bounding_boxes.json` polygons (S1-S10),
updates `clients/phoenix-mall/live_status.json`, and serves `/live_yolo.jpg`
and `/live_status.json` over HTTP on port 8091.
"""

from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
import urllib.request

import cv2
import numpy as np
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parent.parent
CLIENT_DIR = ROOT_DIR / "clients" / "phoenix-mall"
MODEL_PATH = Path(__file__).resolve().parent / "models" / "yolo11s.pt"
BOXES_PATH = CLIENT_DIR / "custom_bounding_boxes.json"
LIVE_STATUS_PATH = CLIENT_DIR / "live_status.json"
FALLBACK_IMG = CLIENT_DIR / "night_vision_cam.jpg"
STREAM_URL = "http://124.155.121.218:3000/webcapture.jpg?command=snap&channel=1"

VEHICLE_NAMES = {2: "Car", 3: "Bike", 5: "Bus", 7: "Van/Truck"}

model = YOLO(str(MODEL_PATH))
raw_boxes = json.loads(BOXES_PATH.read_text(encoding="utf-8"))
REF_IMG = cv2.imread(str(CLIENT_DIR / "night_vision_clean.jpg"))
REF_H, REF_W = (REF_IMG.shape[:2] if REF_IMG is not None else (577, 1024))
BAYS_NORM = [
    {
        "id": item["id"],
        "pts_norm": [[p[0] / float(REF_W), p[1] / float(REF_H)] for p in item["points"]],
    }
    for item in raw_boxes
]

state_lock = threading.Lock()
latest_raw_jpeg = b""
latest_jpeg = b""
latest_status = {
    "camera_id": "PM-CAM-01",
    "timestamp": datetime.now().isoformat(timespec="seconds"),
    "total": len(BAYS_NORM),
    "occupied": 0,
    "free": len(BAYS_NORM),
    "bikes": 0,
    "bays": [{"id": b["id"], "state": "free"} for b in BAYS_NORM],
}


def fetch_frame() -> tuple[np.ndarray, bool]:
    """Fetch a live JPEG frame from the camera, or fall back to local image."""
    try:
        req = urllib.request.Request(
            f"{STREAM_URL}&COUNTER={int(time.time() * 1000)}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            arr = np.frombuffer(resp.read(), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                return img, True
    except Exception:
        pass
    img = cv2.imread(str(FALLBACK_IMG))
    return img, False


def run_detection_once() -> None:
    """Run YOLOv11 inference on the latest frame and update shared state."""
    global latest_raw_jpeg, latest_jpeg, latest_status
    frame, is_live = fetch_frame()
    if frame is None:
        return
    ok_raw, buf_raw = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])

    fh, fw = frame.shape[:2]
    BAYS = []
    for b in BAYS_NORM:
        poly = np.array([[int(round(nx * fw)), int(round(ny * fh))] for nx, ny in b["pts_norm"]], dtype=np.int32)
        c = poly.mean(axis=0)
        poly_inner = np.round(c + 0.72 * (poly - c)).astype(np.int32)
        BAYS.append({"id": b["id"], "poly": poly, "inner": poly_inner, "center": c})

    res = model.predict(
        frame,
        conf=0.22,
        iou=0.65,
        classes=[2, 3, 5, 7],
        verbose=False,
    )[0]

    occupied_ids = set()
    bikes_count = 0
    vis = frame.copy()

    if res.boxes is not None:
        for box in res.boxes:
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            cx = (x1 + x2) / 2.0
            cy_contact = y1 + 0.72 * (y2 - y1)

            if cls_id == 3:
                bikes_count += 1
                continue

            # Match ground-contact point to at most ONE bay (closest inner polygon)
            matched_bay = None
            best_dist = float("inf")
            for bay in BAYS:
                if cv2.pointPolygonTest(bay["inner"], (cx, cy_contact), False) >= 0:
                    d = float(np.hypot(cx - bay["center"][0], cy_contact - bay["center"][1]))
                    if d < best_dist:
                        best_dist = d
                        matched_bay = bay

            if matched_bay is not None:
                occupied_ids.add(matched_bay["id"])
                px, py = int(round(cx)), int(round(cy_contact))
                cv2.circle(vis, (px, py), 6, (150, 210, 255), -1, cv2.LINE_AA)
                bw, bh = 46, 22
                bx1, by1 = px - bw // 2, py - 10 - bh
                bx2, by2 = bx1 + bw, by1 + bh
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (18, 22, 30), -1)
                cv2.rectangle(vis, (bx1, by1), (bx2, by2), (92, 163, 198), 1, cv2.LINE_AA)
                cv2.putText(
                    vis,
                    "car",
                    (bx1 + 10, by2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (245, 245, 245),
                    1,
                    cv2.LINE_AA,
                )

    bays_out = []
    for bay in BAYS:
        is_occ = bay["id"] in occupied_ids
        bays_out.append({"id": bay["id"], "state": "occupied" if is_occ else "free"})
        poly = bay["poly"]
        col = (70, 70, 255) if is_occ else (80, 230, 130)
        overlay = vis.copy()
        cv2.fillPoly(overlay, [poly], col)
        cv2.addWeighted(overlay, 0.18, vis, 0.82, 0, vis)
        cv2.polylines(vis, [poly], True, col, 2, cv2.LINE_AA)
        cx_b = int(poly[:, 0].mean())
        cy_b = int(poly[:, 1].mean())
        cv2.putText(
            vis,
            bay["id"],
            (cx_b - 12, cy_b + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    occ_n = len(occupied_ids)
    free_n = len(BAYS) - occ_n
    src_tag = "LIVE CAM" if is_live else "LOCAL SNAP"
    hud = f"PM-CAM-01 ({src_tag}) | YOLOv11 | Occupied: {occ_n}/{len(BAYS)} | Free: {free_n} | Bikes: {bikes_count}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 30), (10, 14, 24), -1)
    cv2.putText(
        vis, hud, (12, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 201, 137), 1, cv2.LINE_AA
    )

    ok, buf = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    status_obj = {
        "camera_id": "PM-CAM-01",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "source": src_tag,
        "total": len(BAYS),
        "occupied": occ_n,
        "free": free_n,
        "bikes": bikes_count,
        "bays": bays_out,
    }

    with state_lock:
        if ok_raw:
            latest_raw_jpeg = buf_raw.tobytes()
        if ok:
            latest_jpeg = buf.tobytes()
        latest_status = status_obj

    LIVE_STATUS_PATH.write_text(json.dumps(status_obj, indent=2), encoding="utf-8")


def worker_loop() -> None:
    """Continuously run YOLOv11 detection every 2 seconds."""
    while True:
        try:
            run_detection_once()
        except Exception as exc:
            print(f"[PhoenixYOLO] Error: {exc}")
        time.sleep(2.0)


class LiveHandler(BaseHTTPRequestHandler):
    def _cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")

    def do_GET(self) -> None:
        if self.path.startswith("/live_raw.jpg"):
            with state_lock:
                data = latest_raw_jpeg
            self.send_response(200 if data else 503)
            self._cors()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                self.wfile.write(data)
        elif self.path.startswith("/live_yolo.jpg"):
            with state_lock:
                data = latest_jpeg
            self.send_response(200 if data else 503)
            self._cors()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if data:
                self.wfile.write(data)
        elif self.path.startswith("/live_status.json"):
            with state_lock:
                payload = json.dumps(latest_status).encode("utf-8")
            self.send_response(200)
            self._cors()
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args) -> None:
        return


if __name__ == "__main__":
    run_detection_once()
    t = threading.Thread(target=worker_loop, daemon=True)
    t.start()
    print("[PhoenixYOLO] Live YOLOv11 server running on http://localhost:8091")
    ThreadingHTTPServer(("0.0.0.0", 8091), LiveHandler).serve_forever()
