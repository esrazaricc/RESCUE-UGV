#!/usr/bin/env python3
import argparse
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from ultralytics import YOLO
from rclpy.signals import SignalHandlerOptions


def decode_image(msg):
    channels = 4 if msg.encoding in ('rgba8', 'bgra8') else 3
    if msg.encoding not in ('rgb8', 'bgr8', 'rgba8', 'bgra8'):
        raise ValueError('Desteklenmeyen kamera encoding: ' + msg.encoding)
    data = np.frombuffer(msg.data, dtype=np.uint8)
    if len(data) < msg.step * msg.height or msg.step < msg.width * channels:
        raise ValueError('Kamera verisi boyutu hatali')
    rows = data[:msg.step * msg.height].reshape(msg.height, msg.step)
    frame = rows[:, :msg.width * channels].reshape(msg.height, msg.width, channels).copy()
    if msg.encoding == 'rgb8':
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    if msg.encoding == 'rgba8':
        return cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    if msg.encoding == 'bgra8':
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


class LiveDetector(Node):
    def __init__(self, args):
        super().__init__('victim_detector_live')
        self.args = args
        from victim_fusion_gate import VictimFusionGate
        self.fusion = VictimFusionGate()

        from victim_depth_evidence import DepthEvidence

        self.depth_evidence = DepthEvidence()

        self.depth_subscription = self.create_subscription(
            Image,
            '/rescue_ugv/depth',
            self.depth_evidence.callback,
            qos_profile_sensor_data
        )

        print('RESCUE_RGBD_V1: AKTIF', flush=True)
        self.last_fusion_log = 0.0
        self.lock = threading.Lock()
        self.pending = None
        self.frame_counter = 0
        self.previous_box = None
        self.previous_processed_at = 0.0
        self.hits = 0
        self.stop_event = threading.Event()
        self.last_saved = 0.0
        self.saved_count = 0
        self.outdir = Path('test_sonuclari/tespitler')
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.logpath = Path('test_sonuclari/detection_log.jsonl')
        self.publisher = self.create_publisher(String, '/rescue_ugv/victim_detection', 10)
        self.create_subscription(Image, '/rescue_ugv/camera', self.camera_callback, qos_profile_sensor_data)
        self.get_logger().info('Arzu YOLO ilkeleri: person, conf 0.20, 3 ardışık kare; en yeni kare izleme')
        self.get_logger().info('YOLO yukleniyor: ' + args.model)
        self.worker = threading.Thread(target=self.detect_loop, daemon=True)
        self.thermal_fusion = None

        if os.getenv('RESCUE_THERMAL_FUSION') == '1':
            from thermal_fusion import ThermalFusion
            self.thermal_fusion = ThermalFusion(self)
            print('THERMAL_FUSION_V1: AKTIF', flush=True)

        self.worker.start()

    def camera_callback(self, msg):
        with self.lock:
            self.frame_counter += 1
            self.pending = (self.frame_counter, msg, time.monotonic())

    def detect_loop(self):
        try:
            import torch
            torch.set_num_threads(max(1, self.args.torch_threads))
            model = YOLO(self.args.model)
            self.get_logger().info('YOLO_HAZIR: kamera kareleri isleniyor')
        except Exception as exc:
            self.get_logger().error(f'YOLO_YUKLENEMEDI: {exc}')
            os._exit(3)
        last_id = 0
        while not self.stop_event.is_set():
            with self.lock:
                item = self.pending
            if item is None or item[0] == last_id:
                self.stop_event.wait(0.04)
                continue
            frame_id, msg, rx_time = item
            last_id = frame_id
            if time.monotonic() - rx_time > 1.5:
                self.hits = 0
                self.previous_box = None
                continue
            try:
                frame = decode_image(msg)
                from rotation_detector import rotation_predict
                rotation_results = rotation_predict(
                    model, frame,
                    conf=self.args.conf,
                    imgsz=self.args.imgsz
                )
                detections = [
                    (score, bbox)
                    for score, bbox, angle in rotation_results
                ]

                rotation_angles = [
                    angle
                    for score, bbox, angle in rotation_results
                ]

                now = time.monotonic()

                if now-rx_time > self.args.max_image_age:
                    self.fusion.tracks.clear()
                    continue

                stamp = (
                    msg.header.stamp.sec
                    + msg.header.stamp.nanosec/1e9
                )

                fusion = self.fusion.update(
                    frame, detections, stamp
                )

                if fusion is None:
                    continue

                depth_metrics = self.depth_evidence.analyze(
                    frame, fusion, stamp
                )

                fusion['geometry_status'] = depth_metrics['status']
                fusion['depth_evidence'] = depth_metrics

                best_conf = fusion['confidence']
                best_bbox = fusion['bbox']
                self.hits = fusion['streak']

                if best_bbox is not None and (
                    now-self.last_fusion_log >= 1.0
                ):
                    self.last_fusion_log = now

                    print(
                        'FUSION_DURUM:',
                        json.dumps(fusion, ensure_ascii=False),
                        flush=True
                    )

                payload = {
                    'detected': fusion['confirmed'],
                    'fusion_version': 'RESCUE_FUSION_GATE_V1',
                    'rotation_version': 'ROTATION_DETECTOR_V1',
                    'rotation_angles': rotation_angles,
                    'fusion': fusion,
                    'candidate_state': fusion['state'],
                    'raw_frame_hit': best_bbox is not None,
                    'consecutive_frames': self.hits,
                    'confidence': round(best_conf, 4),
                    'bbox': best_bbox,
                    'world_location': 'uncertain_2d_only',
                    'timestamp': datetime.now(timezone.utc).isoformat(),
                    'camera_stamp_sim_s': round(msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9, 4),
                    'image_age_wall_s': round(now - rx_time, 3),
                }
                if payload['detected']:
                    evidence_dir = self.outdir / 'evidence'
                    evidence_dir.mkdir(parents=True, exist_ok=True)

                    uid = datetime.now(timezone.utc).strftime(
                        '%Y%m%dT%H%M%S_%fZ'
                    ) + f'_{os.getpid()}_{frame_id}'

                    raw_path = evidence_dir / f'{uid}_raw.png'

                    if cv2.imwrite(str(raw_path), frame):
                        payload['evidence_image'] = str(raw_path.resolve())
                        payload['frame_id'] = frame_id
                        payload['image_width'] = int(frame.shape[1])
                        payload['image_height'] = int(frame.shape[0])
                        payload['evidence_version'] = 'EVIDENCE_V1'

                        metadata = evidence_dir / f'{uid}.json'
                        metadata.write_text(
                            json.dumps(payload, ensure_ascii=False, indent=2),
                            encoding='utf-8'
                        )
                    else:
                        payload['evidence_error'] = 'IMAGE_SAVE_FAILED'

                if self.thermal_fusion is not None:
                    payload['rgb_confirmed'] = bool(
                        payload.get('detected', False)
                    )

                    try:
                        thermal = self.thermal_fusion.analyze(
                            msg,payload
                        )
                    except Exception as exc:
                        thermal = {
                            'status':'THERMAL_ERROR',
                            'error':str(exc)
                        }

                    payload['thermal_fusion'] = thermal

                    if os.getenv('RESCUE_THERMAL_REQUIRED') == '1':
                        payload['detected'] = (
                            payload['rgb_confirmed']
                            and thermal.get('thermal_ok',False)
                        )

                text = json.dumps(payload, ensure_ascii=False)
                if self.stop_event.is_set() or not rclpy.ok():
                    break
                self.publisher.publish(String(data=text))
                if payload['detected']:
                    self.get_logger().info(f'KAZAZEDE_ADAYI: conf={best_conf:.3f} bbox={best_bbox} hit={self.hits}')
                    with self.logpath.open('a', encoding='utf-8') as f:
                        f.write(text + '\n')
                    if now - self.last_saved >= 2.0:
                        self.saved_count += 1
                        self.last_saved = now
                        annotated = frame.copy()
                        x1, y1, x2, y2 = [int(x) for x in best_bbox]
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(annotated, f'PERSON {best_conf:.2f}', (x1, max(20, y1-8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        cv2.imwrite(str(self.outdir / f'victim_live_{self.saved_count:03d}.jpg'), annotated)
            except Exception as exc:
                self.hits = 0
                self.previous_box = None
                if self.stop_event.is_set() or not rclpy.ok():
                    break
                self.get_logger().error('YOLO_KARE_HATASI: ' + repr(exc))
                self.stop_event.wait(0.2)

    def close(self):
        self.stop_event.set()
        self.worker.join(timeout=15.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='yolo11n.pt')
    parser.add_argument('--conf', type=float, default=0.20)
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--max-image-age', type=float, default=2.0)
    parser.add_argument('--torch-threads', type=int, default=2)
    args = parser.parse_args()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = LiveDetector(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

# THERMAL_FUSION_V1
