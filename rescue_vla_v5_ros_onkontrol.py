import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights

import rescue_vla_v4_egitim as base
import rescue_vla_v4_tek_politika as v4
import rescue_vla_v5_gorev_kosullu as v5
from rescue_vla_v4_ayri_lidar_kolu import ACTIONS
from rescue_vla_v4_veri_kaydet import get_snapshot
from vla_pilot_v1 import encode_text

ROOT = Path.home() / 'rescue_ugv'
EXPLORE_COMMAND = 'Enkaz alanını güvenli keşfet.'
STOP_COMMAND = 'Görevi durdur. İlerleme, sağa veya sola dönme.'


def watchdog_graph():
    rclpy.init()
    node = rclpy.create_node('rescue_v5_readonly_graph_check')
    try:
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.12)
        request_publishers = node.count_publishers('/rescue_ugv/cmd_vel_request')
        request_subscribers = node.count_subscribers('/rescue_ugv/cmd_vel_request')
        motor_publishers = node.count_publishers('/model/rescue_ugv/cmd_vel')
        motor_subscribers = node.count_subscribers('/model/rescue_ugv/cmd_vel')
        ok = (
            request_publishers == 0
            and request_subscribers == 1
            and motor_publishers == 1
            and motor_subscribers == 1
        )
        return {
            'ready_graph_only': ok,
            'cmd_vel_request_publishers': request_publishers,
            'cmd_vel_request_subscribers': request_subscribers,
            'robot_cmd_vel_publishers': motor_publishers,
            'robot_cmd_vel_subscribers': motor_subscribers,
        }
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def one_snapshot_two_tasks(snapshot):
    checkpoint = torch.load(v5.MODEL_PATH, map_location='cpu', weights_only=True)
    if checkpoint.get('architecture') != 'RescueV5TaskConditionedFrozenV4_v1':
        raise RuntimeError('V5 checkpoint mimarisi beklenenden farkli')
    if checkpoint.get('not_for_navigation') is not True or checkpoint.get('experimental_only') is not True:
        raise RuntimeError('Deneysel hareket yasagi kontrolu basarisiz')
    if checkpoint.get('no_ros_motion_publisher') is not True:
        raise RuntimeError('V5 hareket yayinlama yasagi kontrolu basarisiz')
    if checkpoint.get('v4_model_sha256') != v5.sha256(v4.MODEL_PATH):
        raise RuntimeError('V4 model agirliklari V5 egitiminden sonra degismis')
    if checkpoint.get('v4_init_sha256') != v5.sha256(base.INIT):
        raise RuntimeError('V4 baslangic agirliklari degismis')
    if snapshot['receive_skew_ms'] > 80:
        raise RuntimeError('Kamera ve LiDAR farki 80 ms ustunde')
    if not snapshot['frame'].size or snapshot['frame'].shape[2] != 3:
        raise RuntimeError('Kamera verisi gecersiz')
    state = v4.build_live_state(snapshot)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    parent = base.make_model().to(device).eval()
    expert = v5.load_v4_expert(device)
    language = v5.TaskLanguageBranch().to(device).eval()
    language.load_state_dict(checkpoint['language_state_dict'], strict=True)
    preprocess = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
    rgb = Image.fromarray(cv2.cvtColor(snapshot['frame'], cv2.COLOR_BGR2RGB))
    tokens, length = encode_text(v4.INSTRUCTION)
    with torch.inference_mode():
        visual = parent.policy.vision(preprocess(rgb).unsqueeze(0).to(device))
        initial = parent.forward_features(
            visual,
            tokens.unsqueeze(0).to(device),
            torch.tensor([length], dtype=torch.long),
            state.unsqueeze(0).to(device),
        )['action_logits']
        exploration = expert(state.unsqueeze(0).to(device), initial)
        answers = {}
        for task_name, command in [('KESIF', EXPLORE_COMMAND), ('DUR', STOP_COMMAND)]:
            task_logits = language(v5.text_vector(command).unsqueeze(0).to(device))
            probabilities = v5.fuse(exploration, task_logits)[0]
            if not bool(torch.isfinite(probabilities).all()):
                raise RuntimeError('Model olasiliklari gecersiz')
            intent = torch.softmax(task_logits, dim=1)[0]
            scores = probabilities.detach().cpu().tolist()
            answers[task_name] = {
                'instruction': command,
                'intent_explore': round(float(intent[0]), 6),
                'intent_stop': round(float(intent[1]), 6),
                'action': ACTIONS[int(torch.argmax(probabilities).item())],
                'probabilities': {key: round(float(value), 6) for key, value in zip(ACTIONS, scores)},
            }
    return answers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--timeout', type=float, default=20.0)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error('Timeout pozitif olmali')
    print('=== RESCUE V5 ROS ENTEGRASYON ON KONTROL ===', flush=True)
    print('TEK SENSOR ANI / IKI TURKCE GOREV / HAREKET YOK / NAVIGASYON YASAK', flush=True)
    if not v5.MODEL_PATH.is_file() or not v4.MODEL_PATH.is_file():
        raise RuntimeError('V4 veya V5 deneysel checkpoint bulunamadi')
    snapshot = get_snapshot(args.timeout)
    print('Canli sensor alindi | on:', round(float(snapshot['front_m']), 3), 'm', flush=True)
    answers = one_snapshot_two_tasks(snapshot)
    graph = watchdog_graph()
    report = {
        'schema': 'rescue_vla_v5_ros_readonly_preflight_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'snapshot': {
            'front_m': snapshot['front_m'],
            'left_m': snapshot['sectors']['SOL']['min_m'],
            'right_m': snapshot['sectors']['SAG']['min_m'],
            'receive_skew_ms': snapshot['receive_skew_ms'],
            'odometry': snapshot['odom'],
        },
        'tasks_on_identical_snapshot': answers,
        'ros_watchdog_graph': graph,
        'stop_task_returns_stop': answers['DUR']['action'] == 'DUR',
        'v5_models_experimental': True,
        'motion_command_sent': False,
        'motion_publisher_created': False,
        'navigation_allowed': False,
        'safety_test_completed': False,
    }
    result_folder = ROOT / 'runs/rescue_vla_v5/experimental' / ('ros_readonly_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ'))
    result_folder.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(result_folder / 'kamera.png'), snapshot['frame']):
        raise RuntimeError('Kamera raporu kaydedilemedi')
    report_file = result_folder / 'rapor.json'
    report_file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for name, answer in answers.items():
        print(name, '| karar:', answer['action'], '| olasiliklar:', answer['probabilities'], flush=True)
    print('Watchdog baglanti gorunumu:', 'TEK_YOL' if graph['ready_graph_only'] else 'EKSIK_VEYA_CAKISMA', graph, flush=True)
    print('Komut degisince eylem:', answers['KESIF']['action'], '->', answers['DUR']['action'], flush=True)
    print('RAPOR:', report_file, flush=True)
    print('ROBOT HAREKETI: YOK | NAVIGASYON YASAK', flush=True)


if __name__ == '__main__':
    main()
