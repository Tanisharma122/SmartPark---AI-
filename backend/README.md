# SmartPark Backend — Dholakpur Institute of Engineering (`CAM-04`)

Structured YOLOv11 computer-vision backend for campus parking occupancy detection.

## Directory Structure
```text
backend/
├── cam04_dholakpur/
│   ├── cam04_frame.jpg              # Reference CCTV frame (1024x548)
│   ├── video-2.mp4                  # Raw campus CCTV input video
│   ├── custom_bounding_boxes.json   # 44 marked 4-dot bay polygons (S1-S44)
│   ├── calibration.json             # Ground-plane homography & QA metrics
│   ├── slots.json                   # Calibrated 59-slot metadata (49 4W + 10 2W)
│   ├── graph.json                   # One-way campus navigation graph
│   ├── test_detection_output.mp4    # Processed YOLOv11 detection video
│   └── live_status.json             # Latest live occupancy snapshot
├── models/
│   └── yolo11s.pt                   # Ultralytics YOLOv11s weights
├── box_marker.py                    # 4-dot interactive bay marker GUI
├── detect_and_export.py             # Batch processor + live_status.json exporter
├── live_runner.py                   # Live real-time OpenCV detection window
└── requirements.txt
```

## Usage
1. **Mark or update parking boxes (4 dots per bay):**
   ```bash
   python box_marker.py
   ```
2. **Export annotated detection video & `live_status.json`:**
   ```bash
   python detect_and_export.py
   ```
3. **Run live real-time detection window:**
   ```bash
   python live_runner.py
   ```
