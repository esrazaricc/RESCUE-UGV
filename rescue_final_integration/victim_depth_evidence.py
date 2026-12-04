import json
import time
import threading
from collections import deque
from pathlib import Path

import cv2
import numpy as np

class DepthEvidence:
    def __init__(self):
        self.frames = deque(maxlen=16)
        self.lock = threading.Lock()
        self.last_saved = 0.0

        self.outdir = Path(
            "test_sonuclari/fusion_rgbd"
        )
        self.outdir.mkdir(parents=True, exist_ok=True)

    def callback(self, msg):
        if msg.encoding != "32FC1":
            return

        if msg.step < msg.width*4:
            return

        dtype = ">f4" if msg.is_bigendian else "<f4"

        try:
            depth = np.ndarray(
                shape=(msg.height, msg.width),
                dtype=dtype,
                buffer=bytes(msg.data),
                strides=(msg.step, 4)
            ).astype(np.float32).copy()

            stamp = (
                msg.header.stamp.sec
                + msg.header.stamp.nanosec/1e9
            )

            with self.lock:
                self.frames.append(
                    (stamp, time.monotonic(), depth)
                )

        except Exception:
            return

    def analyze(self, frame, fusion, stamp):
        bbox = fusion.get("bbox")

        if bbox is None:
            return {"status": "NO_CANDIDATE"}

        with self.lock:
            frames = list(self.frames)

        now = time.monotonic()

        frames = [
            f for f in frames
            if 0 <= now-f[1] <= 0.8
        ]

        metrics = {
            "status": "DEPTH_UNAVAILABLE",
            "person_distance_verified": False
        }

        depth = None

        if frames:
            ds, _, image = min(
                frames,
                key=lambda f: abs(f[0]-stamp)
            )

            skew = abs(ds-stamp)

            if skew <= 0.08 and image.shape == frame.shape[:2]:
                depth = image

                h, w = depth.shape
                x1, y1, x2, y2 = map(int, bbox)

                x1, x2 = max(0, x1), min(w, x2)
                y1, y2 = max(0, y1), min(h, y2)

                roi = depth[y1:y2, x1:x2]

                valid = roi[
                    np.isfinite(roi)
                    & (roi > 0.1)
                    & (roi < 30.0)
                ]

                fraction = valid.size/max(1, roi.size)

                if valid.size >= 30 and fraction >= 0.50:
                    p10, p50, p90 = np.percentile(
                        valid, [10, 50, 90]
                    )

                    metrics = {
                        "status": "SURFACE_DEPTH_AVAILABLE",
                        "depth_p10_m": round(float(p10), 3),
                        "depth_median_m": round(float(p50), 3),
                        "depth_p90_m": round(float(p90), 3),
                        "depth_spread_m": round(float(p90-p10), 3),
                        "valid_fraction": round(fraction, 3),
                        "sync_ms": round(skew*1000, 2),
                        "person_distance_verified": False
                    }

                else:
                    metrics["status"] = "INSUFFICIENT_DEPTH"

        if now-self.last_saved >= 2.0:
            self.last_saved = now
            uid = str(time.time_ns())

            raw = self.outdir / f"{uid}_rgb.png"
            meta = self.outdir / f"{uid}.json"

            try:
                cv2.imwrite(str(raw), frame)

                if depth is not None:
                    np.save(
                        str(self.outdir / f"{uid}_depth.npy"),
                        depth
                    )

                meta.write_text(
                    json.dumps({
                        "rgb": str(raw),
                        "camera_stamp_sim_s": stamp,
                        "fusion": fusion,
                        "depth": metrics
                    }, ensure_ascii=False, indent=2)
                )

                print(
                    "RGBD_ADAY:",
                    json.dumps(metrics, ensure_ascii=False),
                    flush=True
                )

            except Exception as exc:
                print("RGBD_KAYIT_HATASI:", str(exc), flush=True)

        return metrics
