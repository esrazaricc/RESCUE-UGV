import argparse
import json
import math
import re
import subprocess
from pathlib import Path

WORLD = 'rescue_disaster_world_v5'
MODELS = [
    ('vla_v4_sol_on_duvar', -2.60, 0.00, 0.70, 0.40, 1.60, 1.40, '0.65 0.31 0.18 1'),
    ('vla_v4_sol_sag_barikat', -4.00, -1.60, 0.70, 1.50, 0.40, 1.40, '0.24 0.34 0.57 1'),
]


def call(args, timeout=12):
    result = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    return result.returncode, (result.stdout + result.stderr).strip()


def model_xml(name, x, y, z, sx, sy, sz, color):
    return f'''<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{name}">
    <static>true</static>
    <pose>{x} {y} {z} 0 0 0</pose>
    <link name="body">
      <collision name="collision">
        <geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
      </collision>
      <visual name="visual">
        <geometry><box><size>{sx} {sy} {sz}</size></box></geometry>
        <material><ambient>{color}</ambient><diffuse>{color}</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>
'''


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--remove', action='store_true')
    args = parser.parse_args()

    code, services = call(['gz', 'service', '-l'])
    if code != 0 or f'/world/{WORLD}/create' not in services:
        if not args.remove:
            raise SystemExit('HATA: Gazebo V5 create servisi yok. V5 dunyasini ac.')
    if code != 0 or f'/world/{WORLD}/remove' not in services:
        if args.remove:
            raise SystemExit('HATA: Gazebo V5 remove servisi yok.')

    code, listed = call(['gz', 'model', '--list'])
    if code != 0 or 'rescue_ugv' not in listed:
        raise SystemExit('HATA: V5 dunyasinda rescue_ugv bulunamadi.')

    if args.remove:
        for name, *_ in MODELS:
            if re.search(r'^\s*-\s*' + re.escape(name) + r'\s*$', listed, re.M):
                _, reply = call([
                    'gz', 'service', '-s', f'/world/{WORLD}/remove',
                    '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean',
                    '--timeout', '3000', '--req', f'name: "{name}", type: 2'
                ])
                print(name, reply)
        print('Orijinal V5 dosyasi degistirilmedi.')
        return

    code, pose = call(['gz', 'model', '-m', 'rescue_ugv', '--pose'])
    xyz_match = re.search(r'Pose\s*\[\s*XYZ\s*\(m\)\s*\].*?\[\s*RPY\s*\(rad\)\s*\]\s*:\s*\[([^\]]+)\]\s*\[([^\]]+)\]', pose, re.S)
    if code != 0 or not xyz_match:
        raise SystemExit('HATA: Robot dunya konumu okunamadi. ' + pose[:400])
    xyz = [float(v) for v in xyz_match.group(1).split()]
    rpy = [float(v) for v in xyz_match.group(2).split()]
    print(f'Robot konumu: X={xyz[0]:.2f} Y={xyz[1]:.2f} yaw={math.degrees(rpy[2]):.1f} derece')
    if abs(xyz[0] + 4) > 0.20 or abs(xyz[1]) > 0.20 or abs(rpy[2]) > 0.15:
        raise SystemExit('HATA: Bu senaryo yalnizca robot (-4,0), yaw=0 civarindayken kurulabilir.')

    path = Path('runs/rescue_vla_v4/scenario_models')
    path.mkdir(parents=True, exist_ok=True)
    for entry in MODELS:
        name = entry[0]
        sdf_path = (path / (name + '.sdf')).resolve()
        sdf_path.write_text(model_xml(*entry), encoding='utf-8')
        if re.search(r'^\s*-\s*' + re.escape(name) + r'\s*$', listed, re.M):
            print(f'MEVCUT: {name}')
            continue
        _, reply = call([
            'gz', 'service', '-s', f'/world/{WORLD}/create',
            '--reqtype', 'gz.msgs.EntityFactory', '--reptype', 'gz.msgs.Boolean',
            '--timeout', '3000', '--req', f'sdf_filename: "{sdf_path}", name: "{name}"'
        ])
        print(f'{name}: {reply}')
        if 'data: true' not in reply:
            raise SystemExit('HATA: Model olusturulamadi; Gazebo terminalini kontrol et.')
    manifest = {
        'scenario': 'on_kapali_sol_acik',
        'world': WORLD,
        'robot_world_pose': {'x': xyz[0], 'y': xyz[1], 'yaw_rad': rpy[2]},
        'scenario_models': [
            {'name': name, 'position': [x, y, z], 'size': [sx, sy, sz]}
            for name, x, y, z, sx, sy, sz, _ in MODELS
        ],
        'movement_command_sent': False,
        'expected_label': 'SOLA',
        'annotation_state': 'UNREVIEWED'
    }
    (path / 'sol_senaryo_manifest.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    print('SOLA TEST SAHNESI KURULDU')
    print('Robot hareket ettirilmedi. Simdi LiDAR yon analizini ve kamera kaydini kontrol et.')
    print('Is bitince engelleri kaldirmak icin: python3 rescue_vla_v4_sol_senaryo.py --remove')


if __name__ == '__main__':
    main()
