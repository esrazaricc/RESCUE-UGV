#!/usr/bin/env python3
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO


class VictimDetector(Node):
    def __init__(self):
        super().__init__("victim_detector")

        # Parametreler
        self.conf_threshold = 0.20
        self.required_consecutive_frames = 3
        self.consecutive_hits = 0
        self.saved_count = 0
        self.last_save_time = 0.0

        # Çıktı klasörleri
        self.output_dir = Path("test_sonuclari/tespitler")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = Path("test_sonuclari/detection_log.jsonl")

        # Yerel YOLO modeli (sadece person sınıfı = 0)
        self.get_logger().info("YOLO person modeli yukleniyor...")
        self.model = YOLO("yolo11n.pt")

        # Kamera dinleyicisi ve Görev Yöneticisi yayımcısı
        self.subscription = self.create_subscription(
            Image,
            "/rescue_ugv/camera",
            self.image_callback,
            10,
        )
        self.detection_pub = self.create_publisher(
            String,
            "/rescue_ugv/victim_detection",
            10,
        )
        self.get_logger().info("VictimDetector hazir! /rescue_ugv/camera bekleniyor...")

    def ros_image_to_bgr(self, msg: Image) -> np.ndarray:
        """cv_bridge gerektirmeden ROS Image mesajini OpenCV BGR formatina cevirir."""
        dtype = np.uint8
        img = np.frombuffer(msg.data, dtype=dtype)
        if msg.encoding in ("rgb8", "bgr8"):
            img = img.reshape((msg.height, msg.width, 3))
            if msg.encoding == "rgb8":
                img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif msg.encoding in ("rgba8", "bgra8"):
            img = img.reshape((msg.height, msg.width, 4))
            img = cv2.cvtColor(
                img, cv2.COLOR_RGBA2BGR if msg.encoding == "rgba8" else cv2.COLOR_BGRA2BGR
            )
        else:
            img = img.reshape((msg.height, msg.width, -1))
        return img

    def image_callback(self, msg: Image):
        frame = self.ros_image_to_bgr(msg)
        now_iso = datetime.now(timezone.utc).isoformat()

        # Sadece person (classes=[0]) tespiti
        results = self.model.predict(
            source=frame,
            classes=[0],
            conf=self.conf_threshold,
            verbose=False,
        )

        best_conf = 0.0
        best_bbox = None

        for r in results:
            if r.boxes is not None and len(r.boxes) > 0:
                for box in r.boxes:
                    conf = float(box.conf[0])
                    if conf > best_conf:
                        best_conf = conf
                        x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0]]
                        best_bbox = [x1, y1, x2, y2]

        # Çoklu kare doğrulama (Multi-frame verification)
        if best_bbox is not None:
            self.consecutive_hits += 1
        else:
            self.consecutive_hits = 0

        verified_detected = self.consecutive_hits >= self.required_consecutive_frames

        # Görev yöneticisi arayüzü çıktısı (zorunlu 4 alan + meta bilgi)
        payload = {
            "detected": verified_detected,
            "raw_frame_hit": best_bbox is not None,
            "consecutive_frames": self.consecutive_hits,
            "confidence": round(best_conf, 4) if best_bbox is not None else 0.0,
            "bbox": best_bbox,  # Goruntu piksel koordinati [x1, y1, x2, y2]
            "world_location": "uncertain_2d_only",
            "timestamp": now_iso,
        }

        # Topic üzerinden yayınla
        out_msg = String()
        out_msg.data = json.dumps(payload, ensure_ascii=False)
        self.detection_pub.publish(out_msg)

        # Doğrulama sağlandıysa logla ve görseli kaydet
        if verified_detected:
            with self.log_file.open("a", encoding="utf-8") as f:
                f.write(out_msg.data + "\n")

            now_mono = time.monotonic()
            if now_mono - self.last_save_time >= 2.0:
                self.last_save_time = now_mono
                self.saved_count += 1
                annotated = frame.copy()
                x1, y1, x2, y2 = [int(v) for v in best_bbox]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"VICTIM (person) {best_conf:.2f}"
                cv2.putText(
                    annotated,
                    label,
                    (x1, max(20, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                )
                img_path = self.output_dir / f"victim_{self.saved_count:03d}.jpg"
                cv2.imwrite(str(img_path), annotated)
                self.get_logger().info(
                    f"[DOGRULANDI] Guven: {best_conf:.2f} | BBox: {best_bbox} | Kayit: {img_path}"
                )


def main():
    rclpy.init()
    node = VictimDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
