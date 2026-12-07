import time
import threading
import json
from collections import deque

import numpy as np
import cv2
from pathlib import Path
from datetime import datetime, timezone
from sensor_msgs.msg import Image
from rclpy.qos import qos_profile_sensor_data
from thermal_detector import thermal_candidates


def iou(a, b):
    w = max(0, min(a[2],b[2])-max(a[0],b[0]))
    h = max(0, min(a[3],b[3])-max(a[1],b[1]))
    inter = w*h
    union = (
        (a[2]-a[0])*(a[3]-a[1])
        + (b[2]-b[0])*(b[3]-b[1])-inter
    )
    return inter/max(union,1e-9)


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec/1e9


def decode(msg, dtype):
    dt = np.dtype(dtype).newbyteorder(
        ">" if msg.is_bigendian else "<"
    )

    if msg.step < msg.width*dt.itemsize:
        raise ValueError("IMAGE_STEP")

    return np.ndarray(
        (msg.height,msg.width),
        dtype=dt,
        buffer=bytes(msg.data),
        strides=(msg.step,dt.itemsize)
    ).copy()


class ThermalFusion:

    def __init__(self,node):
        self.lock = threading.Lock()
        self.thermal = deque(maxlen=16)
        self.depth = deque(maxlen=16)
        self.last_log = 0
        self.previous = []
        self.last_stamp = -1
        self.next_id = 1
        self.last_capture = 0.0
        self.capture_count = 0
        self.capture_dir = Path("test_sonuclari/thermal_evidence") / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

        self.sub1 = node.create_subscription(
            Image,
            "/rescue_ugv/thermal",
            lambda m:self.store(self.thermal,m),
            qos_profile_sensor_data
        )

        self.sub2 = node.create_subscription(
            Image,
            "/rescue_ugv/depth",
            lambda m:self.store(self.depth,m),
            qos_profile_sensor_data
        )

    def store(self,buffer,msg):
        with self.lock:
            buffer.append(
                (stamp(msg),time.monotonic(),msg)
            )

    def nearest(self,buffer,t):
        with self.lock:
            entries = list(buffer)

        entries = [
            x for x in entries
            if time.monotonic()-x[1] <= 1.0
            and abs(x[0]-t) <= 0.08
        ]

        return min(
            entries,key=lambda x:abs(x[0]-t)
        ) if entries else None

    def analyze(self,rgb_msg,payload):

        t = stamp(rgb_msg)
        sample = self.nearest(self.thermal,t)

        if sample is None:
            return {"status":"THERMAL_UNAVAILABLE"}

        ts,_,tm = sample

        if tm.encoding.lower() not in ("mono16","16uc1"):
            return {"status":"THERMAL_ENCODING_ERROR"}

        raw = decode(tm,"u2")

        if raw.shape != (rgb_msg.height,rgb_msg.width):
            return {"status":"THERMAL_SHAPE_ERROR"}

        kelvin,mask,candidates = thermal_candidates(raw)
        # Diagnostic only; do not alter the detector or confirmation gate.
        warm_pixels = int(np.count_nonzero((kelvin >= 300) & (kelvin <= 318)))
        now = time.monotonic()
        if now-self.last_capture >= 15 and self.capture_count < 80:
            self.last_capture = now
            self.capture_count += 1
            try:
                self.capture_dir.mkdir(parents=True, exist_ok=True)
                from victim_detector_live import decode_image
                rgb = decode_image(rgb_msg)
                vis = cv2.applyColorMap(np.clip((kelvin-285)/40*255,0,255).astype(np.uint8),cv2.COLORMAP_INFERNO)
                name = f"{self.capture_count:03d}_{ts:.2f}"
                cv2.imwrite(str(self.capture_dir/(name+"_rgb.png")), rgb)
                cv2.imwrite(str(self.capture_dir/(name+"_thermal.png")), vis)
                cv2.imwrite(str(self.capture_dir/(name+"_raw16.png")), raw)
            except Exception as exc:
                print("THERMAL_CAPTURE_ERROR:", str(exc), flush=True)

        dep = self.nearest(self.depth,ts)
        depth = None

        if dep is not None:
            dm = dep[2]

            if (
                dm.encoding.upper()=="32FC1"
                and abs(dep[0]-t)<=0.08
            ):
                depth = decode(dm,"f4")

                if depth.shape != raw.shape:
                    depth = None

        rgb_box = payload.get("bbox")
        rgb_conf = float(payload.get("confidence",0))

        if ts < self.last_stamp or ts-self.last_stamp>0.8:
            self.previous = []

        used = set()

        for c in sorted(
            candidates,
            key=lambda q:q["area_px"],
            reverse=True
        ):
            box = c["bbox"]

            matches = [
                (iou(box,q["bbox"]),q)
                for q in self.previous
                if q["track_id"] not in used
            ]

            overlap,old = max(
                matches,
                key=lambda q:q[0],
                default=(0,None)
            )

            if old is not None and overlap>=0.3:
                tid = old["track_id"]
                streak = old["streak"] + int(ts>self.last_stamp)
            else:
                tid = "thermal_"+str(self.next_id)
                self.next_id += 1
                streak = 1

            used.add(tid)

            c["track_id"] = tid
            c["streak"] = streak

            c["rgb_iou"] = round(
                iou(box,rgb_box),3
            ) if rgb_box is not None else 0.0

            c["rgb_confidence"] = (
                rgb_conf if c["rgb_iou"]>=0.3 else None
            )

            c["rgb_supported"] = (
                c["rgb_iou"]>=0.3
                and rgb_conf>=0.20
            )

            c["surface_depth_m"] = None

            if depth is not None:
                x1,y1,x2,y2 = box

                roi = depth[y1:y2,x1:x2]
                region = mask[y1:y2,x1:x2]>0

                valid = roi[
                    region
                    & np.isfinite(roi)
                    & (roi>0.1)
                    & (roi<30)
                ]

                fraction = len(valid)/max(
                    1,int(region.sum())
                )

                if len(valid)>=12 and fraction>=0.5:
                    c["surface_depth_m"] = round(
                        float(np.median(valid)),3
                    )
                    c["depth_spread_m"] = round(
                        float(
                            np.percentile(valid,90)
                            -np.percentile(valid,10)
                        ),3
                    )

        self.previous = candidates
        self.last_stamp = ts

        result = {
            "status":"THERMAL_SYNC_OK",
            "stamp_sim_s":ts,
            "sync_ms":round(abs(ts-t)*1000,2),
            "candidates":candidates,
            "min_kelvin":round(float(kelvin.min()),2),
            "max_kelvin":round(float(kelvin.max()),2),
            "warm_pixels":warm_pixels,
            "thermal_ok":any(
                c["rgb_supported"]
                and c["streak"]>=2
                for c in candidates
            ),
            "person_distance_verified":False
        }

        if time.monotonic()-self.last_log>2:
            print(
                "THERMAL_FUSION:",
                json.dumps(result),
                flush=True
            )
            self.last_log=time.monotonic()

        return result
