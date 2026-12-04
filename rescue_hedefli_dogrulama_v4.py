import json
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ultralytics import YOLO

from rescue_otonom_kesif_v3 import Explorer, START_CLEARANCE, wrap

TARGET_X = 6.0
TARGET_Y = 3.8
GOAL_RADIUS = 2.5
MAX_STEPS = 45
MISSION_LIMIT_S = 780


def distance_to_target(x, y):
    return math.hypot(TARGET_X - x, TARGET_Y - y)


def choose_direction(node, visited):
    x, y, yaw = node.pose
    goal_angle = math.atan2(TARGET_Y - y, TARGET_X - x)
    direct = math.degrees(wrap(goal_angle - yaw))
    options = [0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120, 150, -150, 180]
    options.append(max(-180, min(180, direct)))
    options = sorted(set(round(a, 2) for a in options))
    remaining = distance_to_target(x, y)
    scored = []
    for degrees in options:
        clearance = node.measure(degrees, 17)
        if clearance is None or clearance < START_CLEARANCE + 0.25:
            continue
        heading = wrap(yaw + math.radians(degrees))
        px = x + 0.40 * math.cos(heading)
        py = y + 0.40 * math.sin(heading)
        if abs(px) > 13.5 or abs(py) > 13.5 or math.hypot(px, py) > 11.6:
            continue
        predicted = distance_to_target(px, py)
        gain = remaining - predicted
        recent = visited[-22:]
        nearest = min((math.hypot(px - vx, py - vy) for vx, vy in recent[:-2]), default=3.0)
        revisit_penalty = max(0.0, 0.70 - nearest) * 1.15
        alignment = math.cos(wrap(heading - goal_angle))
        score = 4.0 * gain + 0.07 * min(clearance, 6.0) + 0.2 * alignment - 0.0008 * abs(degrees) - revisit_penalty
        scored.append((score, degrees, clearance, predicted))
    if not scored:
        return None
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[0]


def detect_orange(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (3, 85, 65), (27, 255, 255))
    h, w = mask.shape
    mask[:int(h * 0.12), :] = 0
    mask[int(h * 0.92):, :] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 10:
            continue
        x, y, cw, ch = cv2.boundingRect(c)
        if cw >= 2 and ch >= 2 and area < 0.20 * w * h:
            found.append({'kutu': [x, y, cw, ch], 'alan': round(float(area), 1)})
    found.sort(key=lambda q: q['alan'], reverse=True)
    return found[:8]


def inspect(node, model, folder, step, label, records):
    if not node.wait_ready(7.0):
        print('GORUNTU SENSORU: ' + node.sensor_report(), flush=True)
        return 'SENSOR_EKSIK'
    frame = node.image.copy()
    boxes = model.predict(frame, classes=[0], conf=0.25, imgsz=320, device='cpu', verbose=False)[0].boxes
    people = []
    for coords, confidence in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
        x1, y1, x2, y2 = [int(v) for v in coords]
        people.append({'kutu': [x1, y1, x2, y2], 'guven': round(float(confidence), 3)})
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
    orange = detect_orange(node.image)
    for item in orange:
        x, y, w, h = item['kutu']
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
    filename = f'kamera_{step:02d}_{label}.png'
    cv2.imwrite(str(folder / filename), frame)
    x, y, yaw = node.pose
    records.append({'adim': step, 'gorunum': label, 'konum': [x, y, round(math.degrees(yaw), 1)], 'insan_adayi': people, 'turuncu_maket_adayi': orange, 'dosya': filename})
    print(f'Kamera {step:02d}/{label}: YOLO={len(people)}, turuncu_aday={len(orange)}, hedefe_mesafe={distance_to_target(x,y):.2f} m', flush=True)
    if people or orange:
        return 'GORSEL_ADAY_DOGRULANMALI'
    return 'TEMIZ'


def panorama(node, model, folder, step, records):
    for i in range(8):
        if i:
            turn_status = node.turn(45)
            if turn_status != 'OK':
                return turn_status
        status = inspect(node, model, folder, step, f'pano_{i*45:03d}', records)
        if status != 'TEMIZ':
            return status
    return node.turn(45)


def main():
    root = Path.home() / 'rescue_ugv'
    folder = root / 'runs' / 'victim_search' / ('hedefli_kamera_testi_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = Explorer()
    result = 'BASLATILAMADI'
    positions = []
    images = []
    moves = []
    start = time.monotonic()
    try:
        if not node.wait_ready(12.0):
            result = 'SENSOR_EKSIK'
            print('Sensorler: ' + node.sensor_report(), flush=True)
            return
        if node.count_subscribers('/rescue_ugv/cmd_vel_request') < 1 or node.count_publishers('/model/rescue_ugv/cmd_vel') < 1:
            result = 'WATCHDOG_BAGLANTISI_YOK'
            return
        model_path = root / 'yolo11n.pt'
        if not model_path.is_file():
            result = 'YOLO_MODELI_YOK'
            return
        model = YOLO(str(model_path))
        print('=== HEDEFLI GORSEL DOĞRULAMA TESTI ===', flush=True)
        print('Bu bir TANILAMA TESTIDIR: Simulasyondaki bilinen (6.0, 3.8) koordinati YALNIZCA yaklasmak icin kullanilir.', flush=True)
        print('Gorsel tespit olmadan KAZAZEDE BULUNDU sonucu verilmez.', flush=True)
        print('Watchdog uzerinden hareket; Ctrl+C ile durdurulabilir.', flush=True)
        print(f'Baslangic: ({node.pose[0]:.2f}, {node.pose[1]:.2f}), hedefe uzaklik={distance_to_target(*node.pose[:2]):.2f} m', flush=True)
        result = 'ADIM_LIMITI'
        for i in range(MAX_STEPS + 1):
            if time.monotonic() - start > MISSION_LIMIT_S:
                result = 'SURE_LIMITI'
                break
            node.stop()
            if not node.wait_ready():
                result = 'SENSOR_KESILDI'
                break
            x, y, yaw = node.pose
            positions.append((x, y))
            remaining = distance_to_target(x, y)
            if i == 0 or remaining <= 4.5 or i % 5 == 0:
                state = inspect(node, model, folder, i, 'on', images)
                if state != 'TEMIZ':
                    result = state
                    break
            if remaining <= GOAL_RADIUS:
                print('Hedef bolgeye yaklasildi, son panorama yapiliyor.', flush=True)
                state = panorama(node, model, folder, i, images)
                result = 'YAKINDAN_GORSEL_ADAY' if state == 'GORSEL_ADAY_DOGRULANMALI' else 'YAKINDA_GORSEL_TESPIT_YOK' if state == 'OK' else state
                break
            if i == MAX_STEPS:
                break
            choice = choose_direction(node, positions)
            if choice is None:
                result = 'GUVENLI_YON_YOK'
                break
            _, direction, clearance, predicted = choice
            print(f'Adim {i+1}/{MAX_STEPS}: secilen_yon={direction:+.1f}°, LiDAR={clearance:.2f} m, hedefe_tahmini={predicted:.2f} m', flush=True)
            direction_status = node.turn(direction)
            if direction_status != 'OK':
                result = direction_status
                break
            move_status, moved = node.move()
            px, py, _ = node.pose
            moves.append({'adim': i+1, 'donus': direction, 'sonuc': move_status, 'ilerleme': moved, 'konum': [px, py]})
            print(f'Hareket: {move_status}; {moved:.2f} m; X={px:.2f} Y={py:.2f}; hedefe_mesafe={distance_to_target(px,py):.2f} m', flush=True)
            if move_status != 'OK':
                result = move_status
                break
    except KeyboardInterrupt:
        result = 'KULLANICI_DURDURDU'
    except Exception as exc:
        result = 'HATA'
        print(type(exc).__name__ + ': ' + str(exc), flush=True)
    finally:
        node.stop()
        report = {'sonuc': result, 'test_turu': 'GAZEBO_GERCEK_KOORDINATIYLA_HEDEFLI_GORSEL_DOGRULAMA', 'otonom_kazazede_kesfi': False, 'hedef': [TARGET_X, TARGET_Y], 'hareketler': moves, 'gorseller': images, 'son_konum': list(node.pose) if node.pose else None, 'sure_s': round(time.monotonic() - start, 1)}
        report_file = folder / 'rapor.json'
        report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print('SONUC: ' + result, flush=True)
        print('RAPOR: ' + str(report_file), flush=True)
        print('GORUNTULER: ' + str(folder), flush=True)
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
