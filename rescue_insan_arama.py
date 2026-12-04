import argparse
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy
from action_msgs.srv import CancelGoal
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from ultralytics import YOLO

BASE = Path.home() / 'rescue_ugv'


def bbox_overlap(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    intersection = ix * iy
    aa = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    bb = max(0, bx2 - bx1) * max(0, by2 - by1)
    return intersection / (aa + bb - intersection + 1e-6)


def image_to_bgr(msg):
    encoding = msg.encoding.lower()
    if encoding in ('rgb8', 'bgr8', '8uc3'):
        channels = 3
    elif encoding in ('rgba8', 'bgra8', '8uc4'):
        channels = 4
    else:
        raise ValueError(f'Desteklenmeyen kamera kodlamasi: {msg.encoding}')
    step = msg.step or msg.width * channels
    if step < msg.width * channels:
        raise ValueError('Kamera satir uzunlugu gecersiz')
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if raw.size < msg.height * step:
        raise ValueError('Kamera veri uzunlugu eksik')
    frame = raw[:msg.height * step].reshape(msg.height, step)
    frame = np.ascontiguousarray(frame[:, :msg.width * channels].reshape(msg.height, msg.width, channels))
    if encoding == 'rgb8':
        return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    if encoding == 'rgba8':
        return cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)
    if encoding in ('bgra8', '8uc4'):
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    return frame


class RescueMonitor(Node):
    def __init__(self):
        super().__init__('rescue_yolo_insan_arama')
        self.camera = None
        self.last_camera_at = None
        self.camera_counter = 0
        self.odom = None
        self.last_odom_at = None
        self.stop_pub = None
        self.camera_sub = self.create_subscription(Image, '/rescue_ugv/camera', self.on_camera, qos_profile_sensor_data)
        self.odom_sub = self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)
        self.cancel_client = self.create_client(CancelGoal, '/navigate_to_pose/_action/cancel_goal')

    def on_camera(self, msg):
        self.camera = msg
        self.last_camera_at = time.monotonic()
        self.camera_counter += 1

    def on_odom(self, msg):
        self.odom = msg
        self.last_odom_at = time.monotonic()

    def ensure_stop_publisher(self):
        if self.stop_pub is None:
            self.stop_pub = self.create_publisher(Twist, '/rescue_ugv/cmd_vel_request', 10)

    def send_stop(self, duration=2.0):
        self.ensure_stop_publisher()
        end = time.monotonic() + duration
        while time.monotonic() < end and rclpy.ok():
            self.stop_pub.publish(Twist())
            rclpy.spin_once(self, timeout_sec=0.05)

    def cancel_nav2(self):
        if not self.cancel_client.wait_for_service(timeout_sec=2.0):
            print('UYARI: Nav2 cancel servisi bulunamadi', flush=True)
            return False
        request = CancelGoal.Request()
        request.goal_info.goal_id.uuid = [0] * 16
        request.goal_info.stamp.sec = 0
        request.goal_info.stamp.nanosec = 0
        future = self.cancel_client.call_async(request)
        end = time.monotonic() + 4.0
        while rclpy.ok() and time.monotonic() < end and not future.done():
            rclpy.spin_once(self, timeout_sec=0.08)
        if not future.done() or future.exception() is not None:
            print('UYARI: Nav2 iptal onayi alinamadi', flush=True)
            return False
        reply = future.result()
        print(f'NAV2_IPTAL_KODU: {reply.return_code}', flush=True)
        return reply.return_code == 0


class VisionWorker:
    def __init__(self, model, person_cls, confidence, imgsz):
        self.model = model
        self.person_cls = person_cls
        self.confidence = confidence
        self.imgsz = imgsz
        self.jobs = queue.Queue(maxsize=1)
        self.results = queue.Queue(maxsize=4)
        self.quit = threading.Event()
        self.thread = threading.Thread(target=self.run, name='rescue_yolo_worker', daemon=True)
        self.completed = 0
        self.started_at = None

    def start(self):
        self.thread.start()

    def offer(self, msg, received_at):
        try:
            self.jobs.put_nowait((msg, received_at))
            return
        except queue.Full:
            pass
        try:
            self.jobs.get_nowait()
        except queue.Empty:
            pass
        try:
            self.jobs.put_nowait((msg, received_at))
        except queue.Full:
            pass

    def emit(self, item):
        try:
            self.results.put_nowait(item)
        except queue.Full:
            try:
                self.results.get_nowait()
            except queue.Empty:
                pass
            self.results.put_nowait(item)

    def run(self):
        while not self.quit.is_set():
            try:
                msg, received_at = self.jobs.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self.started_at = time.monotonic()
                frame = image_to_bgr(msg)
                prediction = self.model.predict(frame, conf=self.confidence, imgsz=self.imgsz,
                                                classes=[self.person_cls], verbose=False)[0]
                candidates = []
                if prediction.boxes is not None:
                    for box in prediction.boxes:
                        candidates.append({'bbox': [float(x) for x in box.xyxy[0].tolist()],
                                           'confidence': float(box.conf[0])})
                candidate = max(candidates, key=lambda x: x['confidence']) if candidates else None
                item = {'received_at': received_at, 'completed_at': time.monotonic(),
                        'candidate': candidate, 'frame': frame if candidate is not None else None,
                        'annotated': prediction.plot() if candidate is not None else None,
                        'camera_stamp_sec': msg.header.stamp.sec,
                        'camera_stamp_nanosec': msg.header.stamp.nanosec}
                self.completed += 1
                self.emit(item)
            except Exception as exc:
                self.emit({'error': type(exc).__name__ + ': ' + str(exc)})
                return
            finally:
                self.started_at = None

    def stop(self):
        self.quit.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=1.0)


def stop_mission(node, proc):
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    canceled = node.cancel_nav2()
    node.send_stop(2.0)
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                print('UYARI: Kesif sureci kapanmadi; terminali kontrol et', flush=True)
    if node.odom is not None:
        v = node.odom.twist.twist.linear.x
        w = node.odom.twist.twist.angular.z
        print(f'SON_ODOMETRI_HIZI: linear={v:.3f} angular={w:.3f}', flush=True)
        if abs(v) > 0.03 or abs(w) > 0.05:
            print('UYARI: HAREKETIN DURDUGU HENUZ DOGRULANMADI', flush=True)
    return canceled


def preflight():
    cmd = [sys.executable, str(BASE / 'rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py'), '--mode', 'check']
    for attempt in range(3):
        result = subprocess.run(cmd, cwd=BASE, capture_output=True, text=True, timeout=35)
        print((result.stdout + '\n' + result.stderr).strip(), flush=True)
        if result.returncode == 0 and 'BAGLANTI_UYGUN' in result.stdout:
            return
        if attempt < 2:
            time.sleep(3)
    raise RuntimeError('GUVENLIK_DENETIMI_BASARISIZ: otonom kesif baslatilmadi')


def get_person_class(model):
    names = model.names
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for cls, name in items:
        if str(name).lower() == 'person':
            return int(cls)
    raise RuntimeError('Modelde person sinifi bulunamadi; COCO insan algilama modeli kullan')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default=os.getenv('RESCUE_YOLO_MODEL', 'yolo11n.pt'))
    parser.add_argument('--max-goals', type=int, default=60)
    parser.add_argument('--max-minutes', type=int, default=30)
    parser.add_argument('--confidence', type=float, default=0.58)
    parser.add_argument('--image-interval', type=float, default=0.35)
    parser.add_argument('--imgsz', type=int, default=320)
    parser.add_argument('--camera-timeout', type=float, default=6.0)
    parser.add_argument('--odom-timeout', type=float, default=3.0)
    parser.add_argument('--inference-timeout', type=float, default=25.0)
    args = parser.parse_args()
    if not (1 <= args.max_goals <= 60 and 1 <= args.max_minutes <= 60 and 0.1 <= args.confidence <= 1.0):
        parser.error('max-goals 1..60, max-minutes 1..60, confidence 0.1..1.0 olmali')
    if not (0.1 <= args.image_interval <= 5.0 and 0.5 <= args.camera_timeout <= 15.0
            and 0.5 <= args.odom_timeout <= 10.0 and 5.0 <= args.inference_timeout <= 90.0):
        parser.error('Gecersiz zaman asimi veya goruntu araligi')
    if not (BASE / 'rescue_nav2_otonom_baslat.sh').is_file():
        raise SystemExit('Mevcut kesif baslaticisi bulunamadi')
    preflight()
    print(f'YOLO MODEL YUKLENIYOR: {args.model}', flush=True)
    model = YOLO(args.model)
    person_cls = get_person_class(model)
    print(f'INSAN SINIFI: {person_cls} | CONF >= {args.confidence}', flush=True)
    rclpy.init()
    node = RescueMonitor()
    worker = VisionWorker(model, person_cls, args.confidence, args.imgsz)
    proc = None
    confirmed = False
    report_dir = BASE / 'runs' / 'rescue_vla_nav2' / 'person_search' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    report_dir.mkdir(parents=True, exist_ok=True)
    history = deque(maxlen=5)
    last_offered_counter = -1
    last_offered_at = 0.0
    last_vision_at = None
    last_status = time.monotonic()
    frames_processed = 0
    detected = None
    stop_reason = 'BASLAMADI'
    try:
        print('CANLI KAMERA VE ODOMETRI BEKLENIYOR...', flush=True)
        deadline = time.monotonic() + 30.0
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.08)
            now = time.monotonic()
            if node.last_camera_at is not None and node.last_odom_at is not None:
                if now - node.last_camera_at < 2.0 and now - node.last_odom_at < 2.0:
                    break
        else:
            raise RuntimeError('GUNCEL_KAMERA_ODOMETRI_YOK')
        worker.start()
        worker.offer(node.camera, node.last_camera_at)
        print('YOLO ILK KARE TESTI...', flush=True)
        start_warmup = time.monotonic()
        warmed = False
        while rclpy.ok() and time.monotonic() - start_warmup < 45:
            rclpy.spin_once(node, timeout_sec=0.06)
            try:
                outcome = worker.results.get_nowait()
            except queue.Empty:
                continue
            if 'error' in outcome:
                raise RuntimeError('YOLO_CALISTIRMA_HATASI: ' + outcome['error'])
            last_vision_at = outcome['completed_at']
            frames_processed += 1
            warmed = True
            break
        if not warmed:
            raise RuntimeError('YOLO_ILK_KARE_ZAMAN_ASIMI')
        print('YOLO ILK KARE TAMAM | ROS VE YOLO AYRI IS PARCACIKLARI', flush=True)
        if time.monotonic() - node.last_camera_at > 2.0 or time.monotonic() - node.last_odom_at > 2.0:
            raise RuntimeError('YOLO_TESTINDE_SENSOR_AKISI_KESILDI')
        print('=== SUREKLI OTONOM KESIF + CANLI YOLO INSAN ARAMA ===', flush=True)
        proc = subprocess.Popen(['bash', 'rescue_nav2_otonom_baslat.sh', '--max-goals', str(args.max_goals),
                                 '--max-minutes', str(args.max_minutes)], cwd=BASE, start_new_session=True)
        deadline = time.monotonic() + args.max_minutes * 60 + 120
        stop_reason = 'ARAMA_SURE_LIMITI'
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
            now = time.monotonic()
            if proc.poll() is not None:
                print(f'KESIF_SURECI_SONA_ERDI: kod={proc.returncode}', flush=True)
                stop_reason = 'KESIF_SURECI_SONA_ERDI'
                break
            if node.last_camera_at is None or now - node.last_camera_at > args.camera_timeout:
                raise RuntimeError(f'KAMERA_AKISI_KESILDI: {args.camera_timeout:.1f} saniyedir yeni kare yok')
            if node.last_odom_at is None or now - node.last_odom_at > args.odom_timeout:
                raise RuntimeError(f'ODOMETRI_AKISI_KESILDI: {args.odom_timeout:.1f} saniyedir veri yok')
            if last_vision_at is not None and now - last_vision_at > args.inference_timeout:
                raise RuntimeError(f'YOLO_CIKTISI_GECIKTI: {args.inference_timeout:.1f} saniyedir sonuc yok')
            if node.camera_counter != last_offered_counter and now - last_offered_at >= args.image_interval:
                worker.offer(node.camera, node.last_camera_at)
                last_offered_counter = node.camera_counter
                last_offered_at = now
            while True:
                try:
                    outcome = worker.results.get_nowait()
                except queue.Empty:
                    break
                if 'error' in outcome:
                    raise RuntimeError('YOLO_CALISTIRMA_HATASI: ' + outcome['error'])
                last_vision_at = outcome['completed_at']
                frames_processed += 1
                if now - outcome['received_at'] > 5.0:
                    print('YOLO_ESKI_KARE_ATLANDI', flush=True)
                    history.clear()
                    continue
                candidate = outcome['candidate']
                history.append((outcome['completed_at'], candidate))
                if candidate is not None:
                    matches = [c for t, c in history if c is not None and now - t <= 4.0
                               and bbox_overlap(c['bbox'], candidate['bbox']) >= 0.20]
                    print(f'INSAN_ADAYI: conf={candidate["confidence"]:.2f}, dogrulama={len(matches)}/3', flush=True)
                    if len(matches) >= 3:
                        detected = {'utc_time': datetime.now(timezone.utc).isoformat(),
                                    'class': 'person', 'confidence': candidate['confidence'],
                                    'confirmations': len(matches), 'bbox_xyxy': candidate['bbox'],
                                    'camera_stamp_sec': outcome['camera_stamp_sec'],
                                    'camera_stamp_nanosec': outcome['camera_stamp_nanosec']}
                        if node.odom is not None:
                            p = node.odom.pose.pose.position
                            detected['robot_odom_xy'] = [p.x, p.y]
                            detected['robot_odom_frame'] = node.odom.header.frame_id
                        cv2.imwrite(str(report_dir / 'tespit_ham.png'), outcome['frame'])
                        cv2.imwrite(str(report_dir / 'tespit_isaretli.png'), outcome['annotated'])
                        (report_dir / 'tespit.json').write_text(json.dumps(detected, ensure_ascii=False, indent=2), encoding='utf-8')
                        confirmed = True
                        stop_reason = 'INSAN_ADAYI_DOGRULANDI'
                        print(f'KAZAZEDE_ADAYI_DOGRULANDI: {report_dir}', flush=True)
                        break
                if now - last_status > 10:
                    print(f'ARAMA_SURUYOR: kamera_yas={now - node.last_camera_at:.2f}s, yolo_kare={frames_processed}', flush=True)
                    last_status = now
            if confirmed:
                break
            if now - last_status > 10:
                print(f'ARAMA_SURUYOR: kamera_yas={now - node.last_camera_at:.2f}s, yolo_kare={frames_processed}', flush=True)
                last_status = now
        else:
            print('ARAMA_SURE_LIMITI_DOLDU', flush=True)
    except KeyboardInterrupt:
        stop_reason = 'KULLANICI_DURDURDU'
        print('KULLANICI_DURDURDU', flush=True)
    except Exception as exc:
        stop_reason = type(exc).__name__ + ': ' + str(exc)
        print(f'ARAMA_HATASI: {exc}', flush=True)
    finally:
        if proc is not None:
            stop_mission(node, proc)
        worker.stop()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        status = {'created_utc': datetime.now(timezone.utc).isoformat(), 'termination': stop_reason,
                  'person_candidate_confirmed': confirmed, 'yolo_processed_frames': frames_processed,
                  'last_vision_at_monotonic': last_vision_at}
        (report_dir / 'arama_durum.json').write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding='utf-8')
    if confirmed:
        print('SONUC: INSAN_ADAYI_DOGRULANDI_VE_DURUS_ISTENDI', flush=True)
        print(f'RAPOR: {report_dir / "tespit.json"}', flush=True)
    else:
        print('SONUC: INSAN_HENUZ_DOGRULANAMADI', flush=True)
        print(f'RAPOR: {report_dir / "arama_durum.json"}', flush=True)


if __name__ == '__main__':
    main()
