# SmartPark AI — The AI-Powered Parking Intelligence Platform

**Zero-Hardware Computer Vision, Live CCTV Occupancy Intelligence & 3D Digital-Twin Mobility Platform**  
Built for **AWS ShipIt × Techfest, IIT Bombay (Campus to Cloud Hackathon, 2026–27)**.

---

## Overview

**SmartPark AI** transforms ordinary overhead CCTV cameras into a living **3D parking intelligence network**—with **₹0 in new sensor hardware**. Designed as a multi-tenant **Parking-as-a-Service (PaaS)** platform for **Colleges, Shopping Malls, Hospitals, Airports, and Commercial Parking Lots**, SmartPark AI combines real-time **YOLOv11s** object detection, **RANSAC ground-plane homography**, **Three.js 3D digital-twin booking**, and **live Guard & Admin consoles**.

---

## Platform Showcase

### 1. 3D Digital-Twin Arrival & Platform Landing (`frontend/index.html`)
| SmartPark AI Hero & 3D Arrival | Scroll-Choreographed 3D Parking & Guard Sync |
| :---: | :---: |
| ![SmartPark AI Hero](docs/smartpark_hero.jpg) | ![SmartPark AI Scroll 04](docs/smartpark_scroll_04.jpg) |

*Scroll-choreographed Three.js + GSAP 3D arrival showcase introducing **SmartPark AI** ("The AI-Powered Parking Intelligence Platform"), followed by deployed client showcases, a white-glove CCTV deployment request form, and our spatial vision architecture.*

---

### 2. Deployed Client Lots (`clients/dholakpur-institute/` & `clients/phoenix-mall/`)

| Dholakpur Institute of Engineering (Campus · 59 Bays) | Phoenix Mall (Shopping Mall · 10 Bays · `LIVE`) |
| :---: | :---: |
| ![Dholakpur Institute Lot](clients/dholakpur-institute/cam04_clean_thumb.jpg) | ![Phoenix Mall Night-Vision Lot](clients/phoenix-mall/night_vision_cam.jpg) |
| *Recorded campus CCTV deployment (`CAM-04`) with 44 car bays + 15 two-wheeler bays, Student/Faculty/Visitor permits, and 3D campus overview.* | *Live night-vision CCTV deployment (`PM-CAM-01`) with real-time YOLOv11 inference, Shopper/VIP/Staff permits, and custom 3D mall mapping.* |

---

### 3. Live YOLOv11 Detection & Night-Vision Slot Tracking

| Dholakpur YOLOv11 Detection (`CAM-04`) | Phoenix Mall Live YOLOv11 (`PM-CAM-01 · LIVE`) |
| :---: | :---: |
| ![Dholakpur YOLOv11](clients/dholakpur-institute/test_detection_frame45.jpg) | ![Phoenix Mall Live YOLOv11](docs/phoenix_live_yolo.jpg) |

*Real-time `Ultralytics YOLOv11s` inference detects cars, vans/trucks, and motorcycles, projecting each vehicle's lower ground-contact point (`0.72 × height`) into a 72% inner bay ROI (`S1–S10` / `S1–S44`) to eliminate oblique-angle false positives. Only parked vehicles inside marked bays are tagged with a minimal `car` indicator.*

---

### 4. Interactive 3D Booking & Turn-by-Turn Navigation (`book.html` & `map3d.html`)
![3D Booking System](docs/02_booking.png)
*Interactive Three.js 3D lot map with color-coded bays (`Free` Emerald, `Occupied` Crimson, `Reserved` Amber, `Blocked` Slate), `Auto-Pick Best Bay`, **Preview Drive to Slot**, `CCTV View` / `Top-Down` / `Cinematic` / `Follow Car` camera modes, and a live **10-Minute Arrival Hold** pass with **Extend (+10m)** and **Cancel**.*

---

### 5. Guard & Admin Security Console (`frontend/admin.html`)
![Guard & Admin Console](docs/03_guard.png)
*Password-protected Guard & Admin Console (demo passcode: **`tanisharma`**) featuring live CCTV + YOLOv11 detection playback, synced KPI counters (`Total`, `Occupied`, `Free`, `Bikes Detected`, `Guard Blocked`), one-click bay overrides, and a collapsible **2D Top-Down Guard Lot Map**.*

---

## Core Architecture & Computer Vision Pipeline

1. **Multi-Class Object Detection (`Ultralytics YOLOv11s`):**
   - Runs inference (`backend/models/yolo11s.pt`) targeting Cars (`class 2`), Motorcycles (`class 3`), Buses (`class 5`), and Vans/Trucks (`class 7`) with `conf=0.22` and NMS `iou=0.65`.
2. **Oblique-Angle Ground-Plane Homography (`cv2.findHomography` + RANSAC):**
   - Projects each vehicle's lower ground-contact point into ground coordinates (`1.88 px` mean reprojection error on `CAM-04`) and tests containment inside a shrunk inner ROI (`cv2.pointPolygonTest`), ensuring one-to-one bay assignment without adjacent-bay lean false positives.
3. **Interactive 4-Dot Slot Calibration (`frontend/marker.html` & `backend/box_marker.py`):**
   - Browser-based and OpenCV 4-dot polygon markers allowing engineers to map any CCTV perspective into `custom_bounding_boxes.json`, automatically normalized across camera resolutions (e.g., `1024×577` reference → `1920×1080` live stream).
4. **Live Detection Micro-Server (`backend/phoenix_live_server.py`):**
   - Polls live camera frames on port `8091`, runs `yolo11s.pt` against `S1–S10`, updates `live_status.json`, and serves `/live_yolo.jpg` and `/live_status.json` to both the Guard Console and the 3D Booking Map.
5. **Directed A\* Campus & Mall Navigation (`graph.json`):**
   - Computes valid turn-by-turn driving paths along multi-aisle parking loops (`East`, `Middle`, `West` aisles) and walking distances to entrances and crosswalks.
6. **White-Glove Client Onboarding (`frontend/index.html#register`):**
   - Collects venue details (College, Mall, Hospital, Airport, or Commercial Lot), capacity, CCTV stream URL, and lot photos into a downloadable **Intake Brief JSON (`REQ-2026-XXXX`)** for bespoke CV calibration.

---

## AWS Cloud Architecture (Free Tier Ready)

| Layer | AWS Service | Role |
| :--- | :--- | :--- |
| **Frontend & 3D Assets** | **AWS Amplify / Amazon S3 + CloudFront** | Serves the 3D platform, client portals, and Guard Console over HTTPS |
| **Serverless API** | **Amazon API Gateway + AWS Lambda** | Ingests live slot updates from CV workers and serves `/slots` & `/reserve` |
| **Real-Time State** | **Amazon DynamoDB** | Persists live bay occupancy, 10-minute hold expirations, and intake requests |
| **AI Insights** | **Amazon Bedrock** | Summarizes peak arrival hours and recommends optimal parking zones |

---

## Project Structure

```text
Campus to cloud Hackathon/
├── index.html                               # Redirects to frontend/index.html
├── README.md
├── backend/
│   ├── models/yolo11s.pt                    # YOLOv11s weights
│   ├── phoenix_live_server.py               # Live YOLOv11 HTTP server (port 8091)
│   ├── box_marker.py                        # OpenCV 4-dot interactive bay marker
│   ├── detect_and_export.py                 # Offline YOLOv11 + H.264 & JSON exporter
│   ├── live_runner.py                       # Live OpenCV detection window
│   └── requirements.txt
├── clients/
│   ├── dholakpur-institute/                 # Client 1: College Campus (59 bays)
│   │   ├── cam04_clean_thumb.jpg
│   │   ├── video-2.mp4 / test_detection_output.mp4
│   │   ├── slots.json / graph.json / calibration.json
│   │   └── live_status.json / frame_telemetry.json
│   └── phoenix-mall/                        # Client 2: Shopping Mall (10 bays, LIVE)
│       ├── overview.html                    # Phoenix Mall 3D scroll overview
│       ├── map3d.html                       # Phoenix Mall 3D booking & live sync
│       ├── night_vision_cam.jpg / night_vision_clean.jpg
│       ├── custom_bounding_boxes.json
│       └── slots.json / graph.json / live_status.json
├── docs/
│   ├── 01_landing.png
│   ├── 02_booking.png
│   ├── 03_guard.png
│   └── phoenix_live_yolo.jpg
└── frontend/
    ├── index.html                           # SmartPark AI main platform & intake form
    ├── platform_store.js                    # Multi-tenant client registry
    ├── overview.html                        # Dholakpur 3D campus overview
    ├── book.html                            # Dholakpur 3D booking portal
    ├── admin.html                           # Universal Guard & Live YOLO Console
    └── marker.html                          # Browser 4-dot slot calibration tool
```

---

## Quick Start (Local)

```powershell
# 1. Start the frontend web server (from project root)
python -m http.server 8090

# 2. Start the live YOLOv11 detection server for Phoenix Mall
python backend/phoenix_live_server.py
```

- **Main Platform:** `http://localhost:8090/frontend/index.html`
- **Phoenix Mall 3D Overview:** `http://localhost:8090/clients/phoenix-mall/overview.html`
- **Phoenix Mall 3D Map & Booking:** `http://localhost:8090/clients/phoenix-mall/map3d.html`
- **Phoenix Mall Guard Console (`tanisharma`):** `http://localhost:8090/frontend/admin.html?facility=phoenix-mall`
- **Dholakpur 3D Overview & Booking:** `http://localhost:8090/frontend/overview.html?facility=dholakpur-institute`

---

## Keywords

`SmartPark AI` · `Smart Parking` · `Computer Vision` · `YOLOv11` · `Zero-Hardware Parking` · `3D Digital Twin` · `Three.js` · `GSAP ScrollTrigger` · `RANSAC Homography` · `Night-Vision CCTV` · `A* Pathfinding` · `Multi-Tenant SaaS` · `Parking-as-a-Service` · `Guard Console` · `AWS Cloud` · `Campus Mobility`
