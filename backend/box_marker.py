"""Interactive 4-Dot Parking Slot Marker for CAM-04 (Dholakpur Institute).

Allows security/engineering staff to mark each parking bay with 4 corner clicks
and saves the polygons to `cam04_dholakpur/custom_bounding_boxes.json` for
YOLOv11 occupancy detection.

Controls:
    Left-Click        : Place corner dot (4 dots automatically complete a bay)
    Right-Click / Z   : Undo last dot (or last completed bay if 0 dots placed)
    S                 : Save all marked bays to JSON
    Q / ESC           : Save and exit
"""

import json
import sys
from pathlib import Path
import cv2
import numpy as np


BACKEND_DIR = Path(__file__).resolve().parent
CAM04_DIR = BACKEND_DIR / "cam04_dholakpur"
DEFAULT_IMAGE = CAM04_DIR / "cam04_frame.jpg"
DEFAULT_OUTPUT = CAM04_DIR / "custom_bounding_boxes.json"


class ParkingBoxMarker:
    """OpenCV GUI for marking 4-point parking slot polygons."""

    def __init__(self, image_path: Path, output_path: Path) -> None:
        self.image_path = image_path
        self.output_path = output_path

        self.base_img = cv2.imread(str(image_path))
        if self.base_img is None:
            raise FileNotFoundError(f"Unable to load reference image: {image_path}")

        self.boxes: list[list[list[int]]] = []
        self.current_dots: list[list[int]] = []
        self.cursor_pos: tuple[int, int] | None = None

        self._load_existing_boxes()

    def _load_existing_boxes(self) -> None:
        """Resume from an existing JSON file if present."""
        if not self.output_path.exists():
            return
        try:
            saved = json.loads(self.output_path.read_text(encoding="utf-8"))
            self.boxes = [item["points"] for item in saved if "points" in item]
            print(f"[BoxMarker] Loaded {len(self.boxes)} existing bays from {self.output_path.name}")
        except (json.JSONDecodeError, OSError) as exc:
            print(f"[BoxMarker] Starting fresh (could not read existing JSON: {exc})")

    def save(self) -> None:
        """Write all completed 4-point polygons to JSON with sequential IDs."""
        payload = [{"id": f"S{idx + 1}", "points": box} for idx, box in enumerate(self.boxes)]
        self.output_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")
        print(f"[BoxMarker] Saved {len(payload)} bays -> {self.output_path}")

    def undo(self) -> None:
        """Remove the last placed dot, or the last completed bay."""
        if self.current_dots:
            self.current_dots.pop()
        elif self.boxes:
            self.boxes.pop()

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _param) -> None:
        """Handle mouse movement and clicks for placing 4-dot polygons."""
        self.cursor_pos = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_dots.append([int(x), int(y)])
            if len(self.current_dots) == 4:
                self.boxes.append(self.current_dots.copy())
                self.current_dots.clear()
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.undo()

    def _render_frame(self) -> np.ndarray:
        """Draw completed bays, in-progress dots, and status HUD."""
        vis = self.base_img.copy()

        # 1. Draw completed parking bays
        for idx, box in enumerate(self.boxes):
            pts = np.array(box, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(vis, [pts], True, (80, 230, 130), 2, cv2.LINE_AA)
            for px, py in box:
                cv2.circle(vis, (px, py), 3, (0, 220, 255), -1)
            cx, cy = int(pts[:, 0, 0].mean()), int(pts[:, 0, 1].mean())
            cv2.putText(vis, f"S{idx + 1}", (cx - 12, cy + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

        # 2. Draw active polygon dots + rubber-band preview line
        for i, (px, py) in enumerate(self.current_dots):
            cv2.circle(vis, (px, py), 4, (0, 200, 255), -1)
            if i > 0:
                cv2.line(vis, tuple(self.current_dots[i - 1]), (px, py), (0, 200, 255), 2, cv2.LINE_AA)
        if self.current_dots and self.cursor_pos is not None:
            cv2.line(vis, tuple(self.current_dots[-1]), self.cursor_pos, (0, 200, 255), 1, cv2.LINE_AA)

        # 3. Draw top instruction bar
        status = f"Bays: {len(self.boxes)} | Dots: {len(self.current_dots)}/4 | L-Click: dot | R-Click/Z: undo | S: save | Q/ESC: quit"
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 28), (12, 16, 26), -1)
        cv2.putText(vis, status, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        return vis

    def run(self) -> None:
        """Launch the interactive OpenCV marking window."""
        win_name = "CAM-04 | 4-Dot Parking Box Marker"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, self.base_img.shape[1], self.base_img.shape[0])
        cv2.setMouseCallback(win_name, self._on_mouse)

        while True:
            cv2.imshow(win_name, self._render_frame())
            key = cv2.waitKey(20) & 0xFF
            if key in (ord("z"), ord("Z")):
                self.undo()
            elif key in (ord("s"), ord("S")):
                self.save()
            elif key in (ord("q"), ord("Q"), 27):
                self.save()
                break

        cv2.destroyAllWindows()


if __name__ == "__main__":
    img_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_IMAGE
    out_arg = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUTPUT
    ParkingBoxMarker(img_arg, out_arg).run()
