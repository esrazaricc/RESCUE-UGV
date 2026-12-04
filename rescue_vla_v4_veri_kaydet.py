import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy

BASE = Path.home() / 'rescue_ugv'
sys.path.insert(0, str(BASE))
from rescue_vla_canli_karar_v1 import Observation

DEFAULT_INSTRUCTION = 'Onundeki alan uygunsa kisa mesafe ilerle ve dur.'
SECTORS = {
    'ON': (-18, 18),
    'SOL_ON': (18, 55),
    'SOL': (55, 125),
    'SOL_ARKA': (125, 162),
    'ARKA_SOL': (162, 180),
    'ARKA_SAG': (-180, -162),
    'SAG_ARKA': (-162, -125),
    'SAG': (-125, -55),
    'SAG_ON': (-55, -18),
}


def get_sectors(msg):
    values = np.asarray(msg.ranges, dtype=np.float64)
    angles = np.degrees(msg.angle_min + np.arange(values.size) * msg.angle_increment)
    angles = (angles + 180.0) % 360.0 - 180.0
    allowed = np.isposinf(values) | (np.isfinite(values) & (values >= msg.range_min) & (values <= msg.range_max))
    out = {}
    for name, (lo, hi) in SECTORS.items():
        mask = (angles >= lo) & (angles < hi)
        sample = values[mask]
        valid = allowed[mask]
        sample = sample[valid]
        sample = np.where(np.isposinf(sample), msg.range_max, sample)
        if sample.size:
            out[name] = {
                'min_m': round(float(sample.min()), 4),
                'p10_m': round(float(np.percentile(sample, 10)), 4),
                'open_over_1_25_fraction': round(float(np.mean(sample > 1.25)), 4),
                'valid_beams': int(sample.size),
                'total_beams': int(mask.sum()),
            }
        else:
            out[name] = {'min_m': None, 'p10_m': None, 'open_over_1_25_fraction': None, 'valid_beams': 0, 'total_beams': int(mask.sum())}
    return out


class Snapshot(Observation):
    def __init__(self):
        super().__init__()
        self.scan_message = None
        self.scan_sectors = None

    def on_scan(self, msg):
        super().on_scan(msg)
        if 'scan' in self.seen_at:
            self.scan_message = msg
            self.scan_sectors = get_sectors(msg)

    def fresh(self):
        keys = ('camera', 'scan', 'odom')
        now = time.monotonic()
        if not self.ready() or self.scan_sectors is None:
            return False
        ages = [now - self.seen_at[key] for key in keys]
        return max(ages) < 0.75 and max(self.seen_at[key] for key in keys) - min(self.seen_at[key] for key in keys) < 0.35


def get_snapshot(timeout):
    rclpy.init()
    node = Snapshot()
    start = time.monotonic()
    try:
        while rclpy.ok() and time.monotonic() - start < timeout:
            rclpy.spin_once(node, timeout_sec=0.1)
            if node.fresh():
                scan = node.scan_message
                return {
                    'frame': node.camera.copy(),
                    'encoding': node.encoding,
                    'front_m': float(node.front),
                    'odom': dict(node.odom),
                    'sectors': node.scan_sectors,
                    'laser': {
                        'range_min_m': float(scan.range_min),
                        'range_max_m': float(scan.range_max),
                        'angle_min_rad': float(scan.angle_min),
                        'angle_increment_rad': float(scan.angle_increment),
                        'ranges_m': [float(v) if math.isfinite(v) else ('inf' if math.isinf(v) else 'nan') for v in scan.ranges],
                    },
                    'receive_skew_ms': round(1000 * (max(node.seen_at.values()) - min(node.seen_at.values())), 2),
                }
        raise RuntimeError('Guncel kamera, scan ve odometri birlikte alinamadi')
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', default='belirtilmedi')
    parser.add_argument('--instruction', default=DEFAULT_INSTRUCTION)
    parser.add_argument('--label', choices=['UNLABELED', 'ILERI', 'SOLA', 'SAGA', 'DUR'], default='UNLABELED')
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('--timeout pozitif olmali')
    if not args.scenario.strip():
        parser.error('--scenario bos olamaz')
    print('=== RESCUE-VLA V4 VERI KAYDI ===', flush=True)
    print('Robot hareket ettirilmez. Model yeniden egitilmez.', flush=True)
    data = get_snapshot(args.timeout)
    created = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    out = BASE / 'runs' / 'rescue_vla_v4' / 'observations' / created
    out.mkdir(parents=True, exist_ok=False)
    image_path = out / 'camera.png'
    if not cv2.imwrite(str(image_path), data['frame']):
        raise RuntimeError('Kamera goruntusu kaydedilemedi')
    record = {
        'schema': 'rescue_vla_v4_snapshot_v1',
        'created_utc': created,
        'scenario': args.scenario,
        'instruction': args.instruction,
        'candidate_action_label': None if args.label == 'UNLABELED' else args.label,
        'annotation_state': 'UNREVIEWED',
        'annotation_note': 'Etiket manuel adaydir; guvenli hareket kaniti ve nihai egitim onayi degildir',
        'image_file': 'camera.png',
        'image_width': int(data['frame'].shape[1]),
        'image_height': int(data['frame'].shape[0]),
        'image_encoding': data['encoding'],
        'front_lidar_m': data['front_m'],
        'lidar_sectors': data['sectors'],
        'laser': data['laser'],
        'odometry': data['odom'],
        'receive_skew_ms': data['receive_skew_ms'],
        'movement_command_sent': False,
        'dataset_split': None,
    }
    report_path = out / 'observation.json'
    report_path.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    print('Senaryo:', args.scenario)
    print('Aday etiket:', args.label)
    print('Kamera:', f"{record['image_width']}x{record['image_height']}")
    print('Odometri:', data['odom'])
    for name in ('ON', 'SOL_ON', 'SOL', 'SAG_ON', 'SAG', 'ARKA_SOL', 'ARKA_SAG'):
        sector = data['sectors'][name]
        print(f"{name:9s} min={sector['min_m']} m p10={sector['p10_m']} m")
    print('RAPOR:', report_path)
    print('KAMERA:', image_path)
    print('Robot hareketi: YOK')
    print('Etiket onayi: HENUZ YOK')


if __name__ == '__main__':
    main()
