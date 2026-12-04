import os
import math
import time
from collections import deque

import cv2
import numpy as np

WINDOW = 8
MIN_HITS = 5
MIN_CONF = 0.65
MIN_MEAN = 0.70
MATCH_IOU = 0.30

def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    inter = max(0, x2-x1)*max(0, y2-y1)
    aa = max(0, a[2]-a[0])*max(0, a[3]-a[1])
    ab = max(0, b[2]-b[0])*max(0, b[3]-b[1])

    return inter/max(aa+ab-inter, 1e-9)

def color_boxes(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    orange = cv2.inRange(
        hsv,
        np.array([5, 75, 55]),
        np.array([27, 255, 255])
    )

    blue = cv2.inRange(
        hsv,
        np.array([95, 75, 45]),
        np.array([135, 255, 255])
    )

    mask = cv2.bitwise_or(orange, blue)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        if cv2.contourArea(contour) < 12:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        boxes.append([x, y, x+w, y+h])

    return boxes

class VictimFusionGate:
    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.last_stamp = None
        self.last_time = 0.0

        self.color_required = (
            os.getenv("RESCUE_COLOR_REQUIRED", "0") == "1"
        )

    def update(self, frame, detections, stamp):
        now = time.monotonic()

        if not math.isfinite(stamp):
            return None

        if self.last_stamp == stamp:
            return None

        if (
            self.last_stamp is not None
            and (
                stamp < self.last_stamp
                or now-self.last_time > 2.0
            )
        ):
            self.tracks.clear()

        self.last_stamp = stamp
        self.last_time = now

        h, w = frame.shape[:2]
        colors = color_boxes(frame)

        self.tracks = {
            tid: t for tid, t in self.tracks.items()
            if now-t["seen"] <= 1.5
        }

        for t in self.tracks.values():
            t["history"].append(0.0)
            t["matched"] = False

        results = []

        for conf, box in sorted(
            detections,
            key=lambda d: d[0],
            reverse=True
        ):
            matches = [
                (iou(box, t["box"]), tid)
                for tid, t in self.tracks.items()
                if not t["matched"]
            ]

            overlap, tid = max(
                matches,
                default=(0.0, None)
            )

            if tid is None or overlap < MATCH_IOU:
                tid = self.next_id
                self.next_id += 1

                self.tracks[tid] = {
                    "box": box,
                    "history": deque(maxlen=WINDOW),
                    "streak": 0,
                    "seen": now,
                    "matched": False
                }

                self.tracks[tid]["history"].append(0.0)

            t = self.tracks[tid]

            t["box"] = box
            t["history"][-1] = conf
            t["streak"] += 1
            t["seen"] = now
            t["matched"] = True

            history = list(t["history"])
            scores = [x for x in history if x > 0]

            hits = sum(x >= MIN_CONF for x in history)
            mean = sum(scores)/max(1, len(scores))

            color_iou = max(
                (iou(box, c) for c in colors),
                default=0.0
            )

            color_ok = color_iou >= 0.30

            x1, y1, x2, y2 = box

            coverage = (
                max(0, x2-x1)*max(0, y2-y1)
                / max(1, w*h)
            )

            confirmed = (
                len(history) == WINDOW
                and hits >= MIN_HITS
                and conf >= MIN_CONF
                and mean >= MIN_MEAN
                and t["streak"] >= 3
                and (
                    color_ok
                    or not self.color_required
                )
            )

            state = (
                "ONAYLI" if confirmed
                else "DOGRULAMA" if len(history) >= 3
                else "ADAY"
            )

            results.append({
                "track_id": tid,
                "state": state,
                "confirmed": confirmed,
                "confidence": float(conf),
                "bbox": box,
                "window_frames": len(history),
                "window_hits": hits,
                "mean_confidence": round(mean, 4),
                "streak": t["streak"],
                "color_iou": round(color_iou, 4),
                "color_ok": color_ok,
                "bbox_coverage": round(coverage, 4),
                "geometry_status": "DEPTH_UNVERIFIED"
            })

        for t in self.tracks.values():
            if not t["matched"]:
                t["streak"] = 0

        if not results:
            return {
                "state": "ADAY_YOK",
                "confirmed": False,
                "confidence": 0.0,
                "bbox": None,
                "streak": 0
            }

        return max(
            results,
            key=lambda r: (
                r["confirmed"],
                r["window_hits"],
                r["confidence"]
            )
        )
