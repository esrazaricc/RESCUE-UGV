import argparse
import datetime
import json
import math
import re
import subprocess
import time
from pathlib import Path


def run(args, seconds=12):
    try:
        process = subprocess.run(args, capture_output=True, text=True, timeout=seconds)
        return process.returncode, (process.stdout + '\n' + process.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 124, str(exc)


def pose_from_gazebo(name):
    code, output = run(['gz', 'model', '-m', name, '--pose'], 15)
    if code != 0:
        return None, output[-600:]
    marker = re.search(r'-\s*Pose\s*\[\s*XYZ.*?\]\s*\[\s*RPY.*?\]\s*:', output, re.I | re.S)
    if marker is None:
        return None, output[-600:]
    rows = re.findall(r'\[\s*([^\]\n]+)\s*\]', output[marker.end():])
    if len(rows) < 2:
        return None, output[-600:]
    number = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
    xyz = re.findall(number, rows[0])
    rpy = re.findall(number, rows[1])
    if len(xyz) != 3 or len(rpy) != 3:
        return None, output[-600:]
    return [float(x) for x in xyz + rpy], None


def wrap(rad):
    return (rad + math.pi) % (2 * math.pi) - math.pi


def read_camera(seconds):
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    rclpy.init()
    node = Node('rescue_victim_camera_snapshot')
    frames = []
    subscription = node.create_subscription(
        Image,
        '/rescue_ugv/camera',
        lambda msg: frames.append(msg) if len(frames) < 6 else frames.__setitem__(-1, msg),
        qos_profile_sensor_data,
    )
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline and len(frames) < 3:
            rclpy.spin_once(node, timeout_sec=0.4)
        return list(frames)
    finally:
        node.destroy_subscription(subscription)
        node.destroy_node()
        rclpy.shutdown()


def convert_frame(msg):
    import cv2
    import numpy as np

    encoding = msg.encoding.lower()
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(encoding)
    if channels is None:
        raise RuntimeError('Desteklenmeyen kamera bicimi: ' + msg.encoding)
    raw = np.frombuffer(msg.data, dtype=np.uint8)
    if msg.step < msg.width * channels or raw.size < msg.height * msg.step:
        raise RuntimeError('Kamera piksel verisi eksik')
    pixels = raw[:msg.height * msg.step].reshape(msg.height, msg.step)
    pixels = pixels[:, :msg.width * channels]
    if channels == 1:
        pixels = pixels.reshape(msg.height, msg.width)
        return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
    pixels = pixels.reshape(msg.height, msg.width, channels)
    if encoding == 'rgb8':
        return cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
    if encoding == 'rgba8':
        return cv2.cvtColor(pixels, cv2.COLOR_RGBA2BGR)
    if encoding == 'bgra8':
        return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
    return np.ascontiguousarray(pixels)


def person_detector(images, outdir, weights, conf):
    import cv2
    from ultralytics import YOLO

    model = YOLO(weights)
    highest = []
    best_annotated = None
    for image in images:
        result = model.predict(image, classes=[0], conf=conf, imgsz=512, device='cpu', verbose=False)[0]
        found = []
        for box in result.boxes:
            found.append({
                'confidence': round(float(box.conf.item()), 4),
                'xyxy': [round(float(v), 1) for v in box.xyxy[0].tolist()],
            })
        if len(found) > len(highest) or (found and highest and max(x['confidence'] for x in found) > max(x['confidence'] for x in highest)):
            highest = found
            best_annotated = image.copy()
            for item in found:
                x1, y1, x2, y2 = (int(v) for v in item['xyxy'])
                cv2.rectangle(best_annotated, (x1, y1), (x2, y2), (0, 215, 255), 2)
                cv2.putText(best_annotated, f"PERSON {item['confidence']:.2f}", (x1, max(20, y1-7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)
    if best_annotated is not None:
        cv2.imwrite(str(outdir / 'rgb_insan_adaylari.png'), best_annotated)
    return highest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='yolo11n.pt')
    parser.add_argument('--camera-seconds', type=float, default=12.0)
    parser.add_argument('--confidence', type=float, default=0.3)
    args = parser.parse_args()
    root = Path.home() / 'rescue_ugv'
    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    output = root / 'runs' / 'victim_search' / stamp
    output.mkdir(parents=True, exist_ok=True)
    report = {
        'time': stamp,
        'world': 'rescue_disaster_world_v5',
        'victim_model': 'victim_dummy_01',
        'simulation_ground_truth': {'found': False},
        'rgb_perception': {'status': 'NOT_RUN', 'person_candidates': []},
        'navigation': 'NOT_REQUESTED',
        'note': 'Gazebo model koordinatlari, robot sensorleri ile tespit edilmis sayilmaz.',
    }
    print('=== RESCUE-UGV KAZAZEDE BULMA ===', flush=True)
    print('Hareket komutu gonderilmiyor.', flush=True)

    code, models = run(['gz', 'model', '--list'], 12)
    report['gazebo_models_query_ok'] = code == 0
    if code != 0:
        report['gazebo_error'] = models[-600:]
        print('Gazebo model listesi alinamadi:', models[-180:], flush=True)
    elif not re.search(r'(?<!\w)victim_dummy_01(?!\w)', models):
        report['simulation_ground_truth']['status'] = 'VICTIM_MODEL_MISSING'
        print('KAZAZEDE MODELI BULUNAMADI: victim_dummy_01 Gazebo sahnesinde yok.', flush=True)
    else:
        victim, why = pose_from_gazebo('victim_dummy_01')
        robot, why_robot = pose_from_gazebo('rescue_ugv')
        if victim is not None:
            report['simulation_ground_truth'] = {
                'status': 'SIMULATION_VICTIM_LOCATED',
                'found': True,
                'gazebo_world_xyz': [round(v, 3) for v in victim[:3]],
            }
            print('SIMULASYON KAZAZEDESI BULUNDU!', flush=True)
            print(f'Gazebo dunya koordinati: X={victim[0]:.2f} m, Y={victim[1]:.2f} m, Z={victim[2]:.2f} m', flush=True)
            if robot is not None:
                dx, dy = victim[0]-robot[0], victim[1]-robot[1]
                dist = math.hypot(dx, dy)
                relative_angle = math.degrees(wrap(math.atan2(dy, dx)-robot[5]))
                report['simulation_ground_truth'].update({
                    'distance_from_robot_m': round(dist, 3),
                    'bearing_from_robot_deg': round(relative_angle, 2),
                    'robot_gazebo_xyz': [round(v, 3) for v in robot[:3]],
                })
                direction = 'on' if abs(relative_angle) <= 30 else ('sol' if relative_angle > 0 else 'sag')
                if abs(relative_angle) > 150:
                    direction = 'arka'
                print(f'Robot-kazazede mesafesi: {dist:.2f} m; goreli yon: {relative_angle:+.1f} derece ({direction})', flush=True)
            else:
                report['robot_pose_error'] = why_robot
        else:
            report['simulation_ground_truth']['status'] = 'POSE_UNAVAILABLE'
            report['simulation_ground_truth']['error'] = why
            print('Kazazede modeli listede var, konumu okunamadi.', flush=True)

    try:
        frames = read_camera(args.camera_seconds)
        report['rgb_perception']['received_frames'] = len(frames)
        if not frames:
            report['rgb_perception']['status'] = 'NO_CAMERA_FRAME'
            print('RGB kamera goruntusu alinamadi. ROS-Gazebo kamera bridge kontrol edilmeli.', flush=True)
        else:
            import cv2
            images = [convert_frame(msg) for msg in frames]
            cv2.imwrite(str(output / 'robot_kamera.png'), images[-1])
            print('RGB kamera goruntusu kaydedildi: robot_kamera.png', flush=True)
            try:
                results = person_detector(images, output, args.model, args.confidence)
                report['rgb_perception']['person_candidates'] = results
                report['rgb_perception']['model'] = args.model
                if results:
                    report['rgb_perception']['status'] = 'PERSON_CANDIDATE_DETECTED'
                    print(f"RGB KAMERADA INSAN ADAYI: {len(results)} kutu; en yuksek guven {max(v['confidence'] for v in results):.2f}", flush=True)
                else:
                    report['rgb_perception']['status'] = 'NO_PERSON_CANDIDATE'
                    print('RGB kamerada insan tespit edilmedi. Kazazede gorus alani disinda veya model tarafindan taninmiyor olabilir.', flush=True)
            except Exception as exc:
                report['rgb_perception']['status'] = 'DETECTOR_ERROR'
                report['rgb_perception']['error'] = str(exc)
                print('RGB YOLO tespiti calismadi:', str(exc)[:300], flush=True)
    except Exception as exc:
        report['rgb_perception']['status'] = 'CAMERA_ERROR'
        report['rgb_perception']['error'] = str(exc)
        print('Kamera problemi:', str(exc)[:300], flush=True)

    report_file = output / 'rapor.json'
    report_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print('=== SONUC ===', flush=True)
    print('Simulasyon kazazede yeri:', report['simulation_ground_truth'].get('status', 'BILINMIYOR'), flush=True)
    print('Gercek RGB algilama:', report['rgb_perception']['status'], flush=True)
    print('Rapor:', report_file, flush=True)
    print('Kamera kaniti:', output / 'robot_kamera.png', flush=True)


if __name__ == '__main__':
    main()
