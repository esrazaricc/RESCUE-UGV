import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import cv2

from rescue_vla_canli_karar_v1 import BASE, capture, infer, load_model, DEFAULT_INSTRUCTION

FORWARD_START_CLEARANCE_M = 1.80


def evaluate_candidate(action, raw_action, lidar_front_m, stop_probability, stop_threshold):
    if not math.isfinite(lidar_front_m) or lidar_front_m <= 0.0:
        return 'DUR', 'LIDAR_GECERSIZ'
    if stop_probability >= stop_threshold or action == 'DUR' or raw_action == 'DUR':
        return 'DUR', 'MODEL_DUR_KARARI'
    if lidar_front_m < FORWARD_START_CLEARANCE_M:
        return 'DUR', 'ON_MESAFE_YETERSIZ'
    if action in ('SOLA', 'SAGA'):
        return 'DUR', 'DONUS_ICIN_TAM_LIDAR_KONTROLU_GEREKLI'
    if action == 'ILERI':
        return 'HAREKET_ETME', 'ILERI_ADAYI_AYRINTILI_GUVENLIK_KONTROLU_GEREKLI'
    return 'DUR', 'BILINMEYEN_EYLEM'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instruction', default=DEFAULT_INSTRUCTION)
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()

    print('=== RESCUE-VLA V3 CANLI GUVENLIK DENETIMI ===', flush=True)
    print('Bu program hareket komutu GONDERMEZ.', flush=True)
    frame, front, odom, encoding = capture(args.timeout)
    print(f'Kamera: {frame.shape[1]}x{frame.shape[0]} ({encoding})')
    print(f'On LiDAR: {front:.2f} m')
    model, checkpoint = load_model()
    prediction = infer(model, checkpoint, frame, front, args.instruction)
    action = prediction['selected_action']
    stop_prob = prediction['stop_probability']
    stop_threshold = prediction['stop_threshold']
    outcome, reason = evaluate_candidate(action, prediction['raw_action'], front, stop_prob, stop_threshold)

    output_dir = BASE / 'runs' / 'rescue_vla_v3' / ('guvenlik_denetimi_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output_dir.mkdir(parents=True, exist_ok=False)
    image_path = output_dir / 'kamera.png'
    if not cv2.imwrite(str(image_path), frame):
        raise RuntimeError('Kamera goruntusu kaydedilemedi')

    report = {
        'test': 'Canli VLA karari ve hareket emri vermeyen on guvenlik denetimi',
        'instruction': args.instruction,
        'camera': str(image_path),
        'front_lidar_m': round(float(front), 4),
        'odometry': odom,
        'vla_result': prediction,
        'safety': {
            'forward_start_clearance_m': FORWARD_START_CLEARANCE_M,
            'audit_result': outcome,
            'reason': reason,
            'motion_command_published': False,
            'disclaimer': 'Anlik on denetimdir. Hareket izni degildir. Hareket icin taze tam LiDAR, odometri, Watchdog, surtunme/robot boyutu ve sure siniri gerekir.'
        }
    }
    report_path = output_dir / 'rapor.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    print('=== MODEL ===')
    for name, value in prediction['action_probabilities'].items():
        print(f'{name:5s}: {value:.4f}')
    print('Durma olasiligi:', stop_prob)
    print('VLA eylemi:', action)
    print('=== EMNIYET DENETIMI ===')
    print('On kontrol sonucu:', outcome)
    print('Neden:', reason)
    print('Robot hareketi: YOK')
    print('RAPOR:', report_path)
    print('KAMERA:', image_path)


if __name__ == '__main__':
    main()
