#!/usr/bin/env python3
"""
vision.py — Webcam Object Detection
Outputs (x, y, angle) for each detected object in robot/world coordinates.

Usage:
    python vision.py                  # live webcam with display
    python vision.py --no-display     # headless, prints to stdout only
    python vision.py --camera 1       # use /dev/video1
    python vision.py --save log.csv   # save detections to CSV
    python vision.py --mode color     # color-based detection (default: auto)
    python vision.py --mode threshold # grayscale threshold detection
"""

import cv2 as cv
import numpy as np
import json
import time
import csv
import sys
import argparse
import os
from dataclasses import dataclass, asdict
from typing import Optional


# ──────────────────────────────────────────────────────────────────────────────
# Data types
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class Detection:
    x:     float   # world X coordinate (mm or pixels if uncalibrated)
    y:     float   # world Y coordinate
    angle: float   # rotation angle in degrees, 0..180
    area:  float   # contour area in pixels
    color: str     # detected color label (or "unknown")
    confidence: float  # 0..1, rough size-based confidence


# ──────────────────────────────────────────────────────────────────────────────
# Calibration loader
# ──────────────────────────────────────────────────────────────────────────────

class Calibration:
    """Wraps camera matrix, distortion coefficients, and homography."""

    def __init__(self, path: str = "calib_data.json"):
        self.loaded = False
        self.camera_matrix  = None
        self.dist_coeffs    = None
        self.new_camera_mtx = None
        self.homography     = None
        self.world_w        = 1400   # output image width  (mm scale)
        self.world_h        = 1000   # output image height (mm scale)

        if os.path.exists(path):
            self._load(path)
        else:
            print(f"[WARN] No calibration file '{path}' found — running uncalibrated.")
            print("       Run calibrate.py first for metric (mm) coordinates.\n")

    def _load(self, path: str):
        with open(path) as f:
            conf = json.load(f)
        self.camera_matrix  = np.array(conf["m"])
        self.dist_coeffs    = np.array(conf["d"])
        self.homography     = np.array(conf["h"])
        self.world_w        = conf.get("world_w", self.world_w)
        self.world_h        = conf.get("world_h", self.world_h)
        h, w = conf.get("img_h", 480), conf.get("img_w", 640)
        self.new_camera_mtx, _ = cv.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), 1, (w, h)
        )
        self.loaded = True
        print(f"[OK]  Calibration loaded from '{path}'")

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Undistort + perspective-warp a frame. Returns world-view image."""
        if not self.loaded:
            return frame
        img = cv.undistort(frame, self.camera_matrix,
                           self.dist_coeffs, None, self.new_camera_mtx)
        return cv.warpPerspective(img, self.homography,
                                  (self.world_w, self.world_h))


# ──────────────────────────────────────────────────────────────────────────────
# Color detection configuration
# ──────────────────────────────────────────────────────────────────────────────

# Each entry: (label, lower_hsv, upper_hsv)
# HSV ranges: H 0-179, S 0-255, V 0-255
COLOR_RANGES = [
    ("red",    np.array([0,   100, 100]), np.array([10,  255, 255])),
    ("red2",   np.array([160, 100, 100]), np.array([179, 255, 255])),  # red wraps hue
    ("green",  np.array([40,   60,  60]), np.array([80,  255, 255])),
    ("blue",   np.array([100,  80,  80]), np.array([130, 255, 255])),
    ("yellow", np.array([20,   80,  80]), np.array([35,  255, 255])),
    ("white",  np.array([0,     0, 180]), np.array([179,  40, 255])),
    ("black",  np.array([0,     0,   0]), np.array([179,  60,  60])),
]


def classify_color(hsv_frame: np.ndarray, mask: np.ndarray) -> str:
    """Return the dominant color name inside the contour mask."""
    best_label = "unknown"
    best_count = 0
    for label, lo, hi in COLOR_RANGES:
        color_mask = cv.inRange(hsv_frame, lo, hi)
        count = cv.countNonZero(cv.bitwise_and(color_mask, mask))
        if count > best_count:
            best_count = count
            best_label = label
    # merge red+red2 into "red"
    return "red" if best_label == "red2" else best_label


# ──────────────────────────────────────────────────────────────────────────────
# Detection core
# ──────────────────────────────────────────────────────────────────────────────

def compute_angle(contour: np.ndarray) -> float:
    """
    Return the principal axis angle of a contour in degrees [0, 180).
    Uses minAreaRect — the angle of the longer dimension.
    """
    if len(contour) < 5:
        _, (w, h), angle = cv.minAreaRect(contour)
    else:
        _, (w, h), angle = cv.minAreaRect(contour)
    # minAreaRect gives angle in [-90, 0]; normalize to [0, 180)
    if w < h:
        angle += 90
    angle = angle % 180
    return float(angle)


def find_objects_color(frame_bgr: np.ndarray,
                       min_area: float = 500,
                       max_area: float = 1e7) -> list[Detection]:
    """Color-based segmentation: isolate colored blobs, compute pose."""
    blurred = cv.blur(frame_bgr, (15, 15))
    inverted = cv.bitwise_not(blurred)
    hsv = cv.cvtColor(inverted, cv.COLOR_BGR2HSV)

    # threshold on saturation to find any colored (non-white/gray) region
    _, sat_mask = cv.threshold(hsv[:, :, 1], 50, 255, cv.THRESH_BINARY)

    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (7, 7))
    sat_mask = cv.morphologyEx(sat_mask, cv.MORPH_CLOSE, kernel)
    sat_mask = cv.morphologyEx(sat_mask, cv.MORPH_OPEN,  kernel)

    contours, _ = cv.findContours(sat_mask, cv.RETR_EXTERNAL,
                                  cv.CHAIN_APPROX_SIMPLE)

    hsv_orig = cv.cvtColor(frame_bgr, cv.COLOR_BGR2HSV)
    detections = []
    for cnt in contours:
        area = cv.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue

        rect = cv.minAreaRect(cnt)
        (cx, cy), (rw, rh), _ = rect
        angle = compute_angle(cnt)

        blob_mask = np.zeros(sat_mask.shape, dtype=np.uint8)
        cv.drawContours(blob_mask, [cnt], -1, 255, -1)
        color = classify_color(hsv_orig, blob_mask)

        # confidence: how close the area is to a reference (~65000 px²)
        ref_area = 65000
        conf = max(0.0, 1.0 - abs(area - ref_area) / ref_area)

        detections.append(Detection(
            x=float(cx), y=float(cy),
            angle=angle, area=area,
            color=color, confidence=round(conf, 3)
        ))

    detections.sort(key=lambda d: (d.y, d.x))
    return detections


def find_objects_threshold(frame_bgr: np.ndarray,
                           min_area: float = 500,
                           max_area: float = 1e7) -> list[Detection]:
    """
    Grayscale Otsu threshold — good for light objects on dark backgrounds
    or when color is not meaningful.
    """
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    blurred = cv.GaussianBlur(gray, (25, 25), 0)
    _, bw = cv.threshold(blurred, 0, 255,
                         cv.THRESH_BINARY_INV + cv.THRESH_OTSU)

    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
    bw = cv.morphologyEx(bw, cv.MORPH_CLOSE, kernel)
    bw = cv.morphologyEx(bw, cv.MORPH_OPEN,  kernel)

    contours, _ = cv.findContours(bw, cv.RETR_EXTERNAL,
                                  cv.CHAIN_APPROX_SIMPLE)

    detections = []
    for cnt in contours:
        area = cv.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue

        (cx, cy), _ = cv.minEnclosingCircle(cnt)
        angle = compute_angle(cnt)

        detections.append(Detection(
            x=float(cx), y=float(cy),
            angle=angle, area=area,
            color="unknown", confidence=1.0
        ))

    detections.sort(key=lambda d: (d.y, d.x))
    return detections


# ──────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ──────────────────────────────────────────────────────────────────────────────

COLOR_BGR = {
    "red":     (0,   0, 255),
    "green":   (0, 200,   0),
    "blue":    (255, 60,  0),
    "yellow":  (0, 220, 220),
    "white":   (200, 200, 200),
    "black":   (80,  80,  80),
    "unknown": (0,  200, 200),
}


def draw_detections(img: np.ndarray,
                    detections: list[Detection]) -> np.ndarray:
    """Draw bounding boxes, center dots, angle arrows, and labels."""
    vis = img.copy()
    for d in detections:
        cx, cy = int(d.x), int(d.y)
        bgr = COLOR_BGR.get(d.color, (0, 200, 200))
        r_deg = np.deg2rad(d.angle)
        arrow_len = 40
        ex = int(cx + arrow_len * np.cos(r_deg))
        ey = int(cy - arrow_len * np.sin(r_deg))

        cv.circle(vis, (cx, cy), 8, bgr, -1)
        cv.circle(vis, (cx, cy), 8, (255, 255, 255), 2)
        cv.arrowedLine(vis, (cx, cy), (ex, ey), (255, 255, 255), 2,
                       tipLength=0.3)

        label = f"{d.color}  x={d.x:.0f} y={d.y:.0f} a={d.angle:.1f}"
        (tw, th), _ = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        tx = max(0, cx - tw // 2)
        ty = max(th + 4, cy - 12)
        cv.rectangle(vis, (tx - 2, ty - th - 2), (tx + tw + 2, ty + 2),
                     (0, 0, 0), -1)
        cv.putText(vis, label, (tx, ty),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, bgr, 1, cv.LINE_AA)

    # HUD — detection count
    cv.putText(vis, f"Objects: {len(detections)}", (10, 25),
               cv.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv.LINE_AA)
    return vis


# ──────────────────────────────────────────────────────────────────────────────
# CSV logger
# ──────────────────────────────────────────────────────────────────────────────

class CsvLogger:
    def __init__(self, path: str):
        self.f = open(path, "w", newline="")
        self.writer = csv.writer(self.f)
        self.writer.writerow(["timestamp", "x", "y", "angle",
                              "area", "color", "confidence"])
        print(f"[OK]  Logging to '{path}'")

    def log(self, detections: list[Detection]):
        ts = time.time()
        for d in detections:
            self.writer.writerow([
                f"{ts:.4f}", f"{d.x:.2f}", f"{d.y:.2f}",
                f"{d.angle:.2f}", f"{d.area:.0f}",
                d.color, f"{d.confidence:.3f}"
            ])
        self.f.flush()

    def close(self):
        self.f.close()


# ──────────────────────────────────────────────────────────────────────────────
# Camera setup
# ──────────────────────────────────────────────────────────────────────────────

def open_camera(index: int = 0,
                width: int = 1280,
                height: int = 720) -> cv.VideoCapture:
    """Open webcam with preferred resolution."""
    cap = cv.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index {index}")

    cap.set(cv.CAP_PROP_FRAME_WIDTH,  width)
    cap.set(cv.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv.CAP_PROP_BUFFERSIZE, 1)          # always get the freshest frame
    cap.set(cv.CAP_PROP_AUTOFOCUS, 1)

    actual_w = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK]  Camera {index} opened at {actual_w}×{actual_h}")
    return cap


def grab_fresh(cap: cv.VideoCapture) -> Optional[np.ndarray]:
    """Flush the buffer and return the latest frame."""
    cap.grab()          # discard buffered frame
    ret, frame = cap.read()
    return frame if ret else None


# ──────────────────────────────────────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────────────────────────────────────

def run(args):
    calib  = Calibration(args.calib)
    logger = CsvLogger(args.save) if args.save else None

    cap = open_camera(args.camera, args.width, args.height)

    detect_fn = (find_objects_color
                 if args.mode == "color"
                 else find_objects_threshold)

    print("\nControls (display window must be focused):")
    print("  Q / ESC  — quit")
    print("  S        — save current frame as PNG")
    print("  M        — toggle color / threshold mode")
    print("  +/-      — adjust min area filter")
    print()

    mode        = args.mode
    min_area    = args.min_area
    frame_count = 0
    t0          = time.time()

    while True:
        frame = grab_fresh(cap)
        if frame is None:
            print("[WARN] Frame grab failed — retrying…")
            time.sleep(0.05)
            continue

        # apply calibration (undistort + homography warp)
        world = calib.apply(frame)

        # detect
        detect_fn = (find_objects_color
                     if mode == "color"
                     else find_objects_threshold)
        detections = detect_fn(world,
                               min_area=min_area,
                               max_area=args.max_area)

        # print results
        for d in detections:
            print(f"  x={d.x:7.1f}  y={d.y:7.1f}  angle={d.angle:6.1f}°"
                  f"  color={d.color:<8}  area={d.area:.0f}")

        if logger:
            logger.log(detections)

        frame_count += 1
        fps = frame_count / max(time.time() - t0, 1e-6)

        if not args.no_display:
            vis = draw_detections(world, detections)
            cv.putText(vis, f"FPS:{fps:.1f}  mode:{mode}  minA:{min_area}",
                       (10, vis.shape[0] - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            cv.namedWindow("Vision", cv.WINDOW_NORMAL)
            cv.resizeWindow("Vision", 900, int(900 * vis.shape[0] / vis.shape[1]))
            cv.imshow("Vision", vis)

            key = cv.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            elif key == ord('s'):
                fname = f"capture_{int(time.time())}.png"
                cv.imwrite(fname, world)
                print(f"[OK]  Saved {fname}")
            elif key == ord('m'):
                mode = "threshold" if mode == "color" else "color"
                print(f"[OK]  Switched to mode: {mode}")
            elif key == ord('+'):
                min_area = int(min_area * 1.2)
                print(f"[OK]  min_area = {min_area}")
            elif key == ord('-'):
                min_area = max(100, int(min_area / 1.2))
                print(f"[OK]  min_area = {min_area}")
        else:
            # headless: just run until Ctrl-C
            pass

    cap.release()
    cv.destroyAllWindows()
    if logger:
        logger.close()
    print(f"\n[OK]  Done. Processed {frame_count} frames.")


# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Webcam Object Detection — x, y, angle")
    p.add_argument("--camera",      type=int,   default=0,
                   help="Camera index (default: 0)")
    p.add_argument("--width",       type=int,   default=1280,
                   help="Capture width in pixels (default: 1280)")
    p.add_argument("--height",      type=int,   default=720,
                   help="Capture height in pixels (default: 720)")
    p.add_argument("--calib",       type=str,   default="calib_data.json",
                   help="Path to calibration JSON (default: calib_data.json)")
    p.add_argument("--mode",        type=str,   default="color",
                   choices=["color", "threshold"],
                   help="Detection mode (default: color)")
    p.add_argument("--min-area",    type=float, default=500,
                   dest="min_area",
                   help="Minimum contour area in px² (default: 500)")
    p.add_argument("--max-area",    type=float, default=1e7,
                   dest="max_area",
                   help="Maximum contour area in px² (default: 10000000)")
    p.add_argument("--no-display",  action="store_true",
                   help="Headless mode — no GUI window")
    p.add_argument("--save",        type=str,   default=None,
                   help="CSV file to log detections (default: none)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run(args)
    except KeyboardInterrupt:
        print("\n[OK]  Interrupted by user.")
    except RuntimeError as e:
        print(f"[ERR] {e}")
        sys.exit(1)