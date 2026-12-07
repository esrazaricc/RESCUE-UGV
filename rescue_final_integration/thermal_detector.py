import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from rclpy.qos import qos_profile_sensor_data


def thermal_candidates(img16, resolution=0.01):
    kelvin = img16.astype(np.float32) * resolution

    mask = (
        (kelvin >= 300.0)
        & (kelvin <= 318.0)
    ).astype(np.uint8) * 255

    # Even-sized morphology needs complementary anchors; default opening
    # shifts the mask one pixel, admitting cold background into tiny blobs.
    kernel = np.ones((2, 2), np.uint8)
    opened = cv2.dilate(cv2.erode(mask, kernel, anchor=(0, 0)), kernel, anchor=(1, 1))
    mask = cv2.bitwise_and(mask, opened)

    n, labels, stats, centers = (
        cv2.connectedComponentsWithStats(mask)
    )

    candidates = []

    for i in range(1, n):
        x, y, w, h, area = map(int, stats[i])

        if area < 12:
            continue

        temperatures = kelvin[labels == i]

        candidates.append({
            "bbox": [x, y, x+w, y+h],
            "center": centers[i].tolist(),
            "area_px": area,
            "median_kelvin": round(
                float(np.median(temperatures)), 2
            ),
            "median_celsius": round(
                float(np.median(temperatures))-273.15, 2
            )
        })

    return kelvin, mask, candidates


class ThermalDetector(Node):

    def __init__(self):
        super().__init__("rescue_thermal_detector")

        self.publisher = self.create_publisher(
            String,
            "/rescue_ugv/thermal_candidates",
            10
        )

        self.create_subscription(
            Image,
            "/rescue_ugv/thermal",
            self.callback,
            qos_profile_sensor_data
        )

        self.last_stamp = -1
        self.last_save = 0

        self.output = Path(
            "test_sonuclari/thermal"
        )

        self.output.mkdir(
            parents=True, exist_ok=True
        )

        print("THERMAL_DETECTOR: HAZIR", flush=True)

    def callback(self, msg):
        if msg.encoding.lower() not in (
            "mono16", "16uc1"
        ):
            print("ENCODING_DESTEKLENMIYOR:", msg.encoding)
            return

        stamp = (
            msg.header.stamp.sec
            + msg.header.stamp.nanosec/1e9
        )

        if stamp <= self.last_stamp:
            return

        self.last_stamp = stamp

        if msg.step < msg.width*2:
            return

        if len(msg.data) < msg.step*msg.height:
            return

        dtype = ">u2" if msg.is_bigendian else "<u2"

        raw = np.ndarray(
            shape=(msg.height, msg.width),
            dtype=dtype,
            buffer=bytes(msg.data),
            strides=(msg.step, 2)
        ).copy()

        kelvin, mask, candidates = thermal_candidates(raw)

        payload = {
            "stamp_sim_s": stamp,
            "min_kelvin": float(kelvin.min()),
            "max_kelvin": float(kelvin.max()),
            "candidates": candidates,
            "victim_confirmed": False
        }

        out = String()
        out.data = json.dumps(payload)

        self.publisher.publish(out)

        now = time.monotonic()

        if now-self.last_save < 2:
            return

        self.last_save = now

        visual = np.clip(
            (kelvin-285.0)/40.0*255,
            0, 255
        ).astype(np.uint8)

        visual = cv2.applyColorMap(
            visual, cv2.COLORMAP_INFERNO
        )

        for c in candidates:
            x1,y1,x2,y2 = c["bbox"]

            cv2.rectangle(
                visual,
                (x1,y1),(x2,y2),
                (0,255,0),1
            )

            cv2.putText(
                visual,
                str(c["median_celsius"])+" C",
                (x1,max(10,y1-5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,(255,255,255),1
            )

        cv2.imwrite(
            str(self.output/"thermal_latest.png"),
            cv2.resize(visual,(960,720))
        )

        cv2.imwrite(
            str(self.output/"thermal_mask.png"),
            mask
        )

        np.save(
            self.output/"thermal_raw.npy",
            raw
        )

        print(
            "THERMAL_ADAY:",
            json.dumps(payload),
            flush=True
        )


def main():
    rclpy.init()
    node = ThermalDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
