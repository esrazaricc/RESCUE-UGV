import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
from PIL import Image as PILImage
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from torchvision.models import MobileNet_V3_Small_Weights
import torchvision.models as torchvision_models

BASE = Path.home() / 'rescue_ugv'
sys.path.insert(0, str(BASE / 'scripts'))

import rescue_vla_v3 as vla_module
from vla_pilot_v1 import ACTIONS, encode_goal, encode_text

CHECKPOINT = BASE / 'runs/rescue_vla_v3/training_v1/rescue_vla_v3.pt'
DEFAULT_INSTRUCTION = 'Onundeki alan uygunsa kisa mesafe ilerle ve dur.'


class Observation(Node):
    def __init__(self):
        super().__init__('rescue_vla_canli_karar_v1')
        self.camera = None
        self.front = None
        self.odom = None
        self.seen_at = {}
        self.encoding = None
        self.create_subscription(Image, '/rescue_ugv/camera', self.on_camera, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)

    def on_camera(self, msg):
        formats = {
            'rgb8': (3, cv2.COLOR_RGB2BGR),
            'bgr8': (3, None),
            'rgba8': (4, cv2.COLOR_RGBA2BGR),
            'bgra8': (4, cv2.COLOR_BGRA2BGR),
            'mono8': (1, cv2.COLOR_GRAY2BGR),
        }
        encoding = msg.encoding.lower()
        if encoding not in formats:
            return
        count, convert = formats[encoding]
        if msg.width <= 0 or msg.height <= 0 or msg.step < msg.width * count:
            return
        data = np.frombuffer(msg.data, dtype=np.uint8)
        if data.size < msg.step * msg.height:
            return
        pixels = data[:msg.step * msg.height].reshape(msg.height, msg.step)[:, :msg.width * count]
        if count == 1:
            frame = pixels.reshape(msg.height, msg.width)
        else:
            frame = pixels.reshape(msg.height, msg.width, count)
        self.camera = cv2.cvtColor(frame, convert) if convert is not None else frame.copy()
        self.encoding = encoding
        self.seen_at['camera'] = time.monotonic()

    def on_scan(self, msg):
        if not msg.ranges or msg.angle_increment == 0:
            return
        ranges = np.asarray(msg.ranges, dtype=np.float64)
        angles = msg.angle_min + np.arange(len(ranges)) * msg.angle_increment
        angles = (angles + math.pi) % (2 * math.pi) - math.pi
        front = ranges[np.abs(angles) <= math.radians(18)]
        if len(front) < 8:
            return
        valid = np.isposinf(front) | (np.isfinite(front) & (front >= msg.range_min) & (front <= msg.range_max))
        if np.count_nonzero(valid) < 0.8 * len(front):
            return
        filtered = np.where(np.isposinf(front[valid]), float(msg.range_max), front[valid])
        if filtered.size == 0:
            return
        self.front = float(np.min(filtered))
        self.seen_at['scan'] = time.monotonic()

    def on_odom(self, msg):
        pose = msg.pose.pose
        q = pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom = {'x': float(pose.position.x), 'y': float(pose.position.y), 'yaw_rad': float(yaw)}
        self.seen_at['odom'] = time.monotonic()

    def ready(self):
        now = time.monotonic()
        return self.camera is not None and self.front is not None and self.odom is not None and all(now - self.seen_at.get(k, 0.0) < 1.5 for k in ('camera', 'scan', 'odom'))


def capture(timeout):
    rclpy.init()
    node = Observation()
    started = time.monotonic()
    try:
        while rclpy.ok() and time.monotonic() - started < timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.ready():
                return node.camera.copy(), node.front, dict(node.odom), node.encoding
        status = ', '.join(f'{name}={"VAR" if name in node.seen_at else "YOK"}' for name in ('camera', 'scan', 'odom'))
        raise RuntimeError('Guncel sensor verileri alinamadi: ' + status)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def load_model():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError('Checkpoint bulunamadi: ' + str(CHECKPOINT))
    checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=True)
    if list(checkpoint['actions']) != list(ACTIONS):
        raise RuntimeError('Eylem sirasi checkpoint ile uyusmuyor')
    vla_module.mobilenet_v3_small = lambda weights=None: torchvision_models.mobilenet_v3_small(weights=None)
    model = vla_module.RescueVLAV3().cpu()
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    return model, checkpoint


def infer(model, checkpoint, frame, front, instruction):
    if not math.isfinite(front):
        raise RuntimeError('LiDAR mesafesi gecersiz')
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    preprocess = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    image_tensor = preprocess(PILImage.fromarray(rgb)).unsqueeze(0)
    tokens, length = encode_text(instruction)
    sample = {
        'observation': {'lidar_front_m': float(front)},
        'goal_state': {'type': 'unspecified', 'target': None, 'progress': None},
    }
    state = encode_goal(sample)
    with torch.inference_mode():
        outputs = model(image_tensor, tokens.unsqueeze(0), torch.tensor([length]), state.unsqueeze(0))
        logits = outputs['action_logits'][0]
        probabilities = torch.softmax(logits, dim=0)
        stop_probability = torch.sigmoid(outputs['stop_logits'])[0, 0].item()
        movement_index = int(torch.argmax(logits[:3]).item())
        threshold = float(checkpoint.get('stop_threshold', 0.5))
        selected_index = 3 if stop_probability >= threshold else movement_index
        raw_index = int(torch.argmax(logits).item())
    return {
        'selected_action': ACTIONS[selected_index],
        'raw_action': ACTIONS[raw_index],
        'action_probabilities': {ACTIONS[i]: round(float(probabilities[i]), 6) for i in range(len(ACTIONS))},
        'stop_probability': round(float(stop_probability), 6),
        'stop_threshold': threshold,
        'encoded_state': [round(float(x), 6) for x in state.tolist()],
        'instruction_utf8_bytes': len(instruction.encode('utf-8')),
        'instruction_used_bytes': int(length),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instruction', default=DEFAULT_INSTRUCTION)
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()

    print('=== RESCUE-VLA V3 CANLI KARAR TESTI ===', flush=True)
    print('Hareket komutu GONDERILMEZ.', flush=True)
    print('Gazebo sensorleri bekleniyor...', flush=True)
    frame, front, odom, encoding = capture(args.timeout)
    print(f'Kamera: {frame.shape[1]}x{frame.shape[0]} ({encoding})', flush=True)
    print(f'On LiDAR: {front:.2f} m', flush=True)
    print(f'Odometri: X={odom["x"]:.2f} Y={odom["y"]:.2f} Yon={math.degrees(odom["yaw_rad"]):.1f} derece', flush=True)
    print('Checkpoint yukleniyor...', flush=True)
    model, checkpoint = load_model()
    result = infer(model, checkpoint, frame, front, args.instruction)

    output = BASE / 'runs/rescue_vla_v3' / ('canli_karar_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True, exist_ok=False)
    image_path = output / 'kamera.png'
    if not cv2.imwrite(str(image_path), frame):
        raise RuntimeError('Kamera goruntusu kaydedilemedi')
    checksum = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
    report = {
        'test': 'Rescue-VLA V3 live inference, no motion',
        'checkpoint': str(CHECKPOINT),
        'checkpoint_sha256': checksum,
        'instruction': args.instruction,
        'camera_path': str(image_path),
        'camera_size': [frame.shape[1], frame.shape[0]],
        'camera_encoding': encoding,
        'front_lidar_m': front,
        'odometry': odom,
        'model_input_note': 'x, y, yaw not passed to the V3 model; goal is unspecified',
        'result': result,
    }
    report_path = output / 'rapor.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('=== VLA KARARI ===')
    print('Komut:', args.instruction)
    print('Ham action head:', result['raw_action'])
    for name, probability in result['action_probabilities'].items():
        print(f'{name:5s}: {probability:.4f}')
    print('Durma olasiligi:', result['stop_probability'])
    print('Secilen eylem:', result['selected_action'])
    print('RAPOR:', report_path)
    print('KAMERA:', image_path)
    print('Robot hareketi: YOK')
    print('Bagimsiz dogruluk testi: YOK')


if __name__ == '__main__':
    main()
