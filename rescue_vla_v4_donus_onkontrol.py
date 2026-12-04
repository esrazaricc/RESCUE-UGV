import json
import math
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / 'rescue_ugv'
MODEL = ROOT / 'models/rescue_ugv/model.sdf'
OBSERVATIONS = ROOT / 'runs/rescue_vla_v4/observations'
OUTPUT = ROOT / 'runs/rescue_vla_v4/turn_precheck_v1.json'
MARGIN_M = 0.25
MIN_VALID_FRAC = 0.95


def pose_data(parent):
    tag = parent.find('pose')
    if tag is None:
        return [0.0] * 6
    if tag.get('relative_to'):
        raise ValueError('relative_to pose gerekiyor: ' + str(tag.get('relative_to')))
    values = [float(v) for v in tag.text.split()]
    if len(values) != 6 or not all(math.isfinite(v) for v in values):
        raise ValueError('Gecersiz pose: ' + str(tag.text))
    return values


def horizontal_offset(p, q):
    cr, sr = math.cos(p[3]), math.sin(p[3])
    cp, sp = math.cos(p[4]), math.sin(p[4])
    cy, sy = math.cos(p[5]), math.sin(p[5])
    x, y, z = q[:3]
    rotated_x = (cy * cp) * x + (cy * sp * sr - sy * cr) * y + (cy * sp * cr + sy * sr) * z
    rotated_y = (sy * cp) * x + (sy * sp * sr + cy * cr) * y + (sy * sp * cr - cy * sr) * z
    return p[0] + rotated_x, p[1] + rotated_y


def bounding_radius(geometry):
    box = geometry.find('box/size')
    if box is not None:
        dims = [float(x) for x in box.text.split()]
        if len(dims) != 3 or any(v <= 0 for v in dims):
            raise ValueError('Gecersiz box geometrisi')
        return math.sqrt(sum((v / 2.0) ** 2 for v in dims)), 'box'
    radius = geometry.find('sphere/radius')
    if radius is not None:
        r = float(radius.text)
        if r <= 0:
            raise ValueError('Gecersiz sphere')
        return r, 'sphere'
    cylinder = geometry.find('cylinder')
    if cylinder is not None:
        r = float(cylinder.findtext('radius'))
        h = float(cylinder.findtext('length'))
        if r <= 0 or h <= 0:
            raise ValueError('Gecersiz cylinder')
        return math.hypot(r, h / 2), 'cylinder'
    raise ValueError('Desteklenmeyen collision geometry (mesh/plane/other)')


def robot_bounds():
    root = ET.parse(MODEL).getroot()
    model = root.find('model')
    if model is None:
        raise ValueError('Model SDF bulunamadi')
    model_radius = 0.0
    scans = []
    seen = []
    for link in model.findall('link'):
        link_pose = pose_data(link)
        for col in link.findall('collision'):
            geometry = col.find('geometry')
            if geometry is None:
                raise ValueError('Collision geometrisi eksik')
            local_radius, shape = bounding_radius(geometry)
            center = horizontal_offset(link_pose, pose_data(col))
            effective = math.hypot(center[0], center[1]) + local_radius
            model_radius = max(model_radius, effective)
            seen.append({'name': col.get('name'), 'shape': shape, 'radius_bound_m': round(effective, 4)})
        for sensor in link.findall('sensor'):
            if sensor.get('type') in ('gpu_lidar', 'lidar', 'ray', 'gpu_ray'):
                x, y = horizontal_offset(link_pose, pose_data(sensor))
                scans.append({'name': sensor.get('name'), 'xy_offset_m': math.hypot(x, y)})
    if not seen:
        raise ValueError('Modelde collision bulunamadi')
    if len(scans) != 1:
        raise ValueError('LiDAR sensoru sayisi 1 olmali, bulunan: ' + str(len(scans)))
    return model_radius, scans[0]['xy_offset_m'], seen


def sample_scan(record):
    laser = record['laser']
    raw = laser['ranges_m']
    low, high = float(laser['range_min_m']), float(laser['range_max_m'])
    inc = float(laser['angle_increment_rad'])
    if not (0 < low < high and len(raw) >= 100 and abs(inc) * len(raw) >= 2 * math.pi - 0.12):
        raise ValueError('TAM_360_LIDAR_TARAMASI_YOK')
    valid = []
    invalid_near = False
    for value in raw:
        try:
            d = float(value)
        except (ValueError, TypeError):
            continue
        if math.isinf(d) and d > 0:
            valid.append(high)
        elif math.isfinite(d) and low <= d <= high:
            valid.append(d)
        elif math.isfinite(d) and 0 <= d < low:
            invalid_near = True
    fraction = len(valid) / len(raw)
    if invalid_near:
        raise ValueError('MENZIL_ALTINDA_OLCUM_VAR')
    if fraction < MIN_VALID_FRAC:
        raise ValueError('YETERSIZ_GECERLI_ISIN: ' + str(round(fraction, 3)))
    return min(valid), fraction, len(valid)


def check_observation(path, robot_r, sensor_offset):
    record = json.loads(path.read_text(encoding='utf-8'))
    result = {'id': path.parent.name, 'scenario': record.get('scenario'), 'status': 'BELIRSIZ',
              'verified_for_training': False}
    if record.get('scenario') not in ('on_kapali_sol_acik', 'on_kapali_sag_acik'):
        result['reason'] = 'DONUS_SENARYOSU_DEGIL'
        return result
    try:
        closest, fraction, rays = sample_scan(record)
    except (ValueError, KeyError, TypeError) as error:
        result['reason'] = str(error)
        return result
    origin_lower_bound = max(0.0, closest - sensor_offset)
    margin_left = origin_lower_bound - robot_r
    result.update({'scan_min_m': round(closest, 4), 'valid_ray_fraction': round(fraction, 4),
                   'valid_rays': rays, 'robot_radius_upper_bound_m': round(robot_r, 4),
                   'sensor_offset_m': round(sensor_offset, 4),
                   'rotation_clearance_lower_bound_m': round(margin_left, 4),
                   'required_margin_m': MARGIN_M})
    if margin_left >= MARGIN_M:
        result['status'] = 'ON_KONTROL_UYGUN'
        result['reason'] = 'LIDAR_SEVIYESINDE_DAIRESEL_BOSLUK_ADAYI'
    else:
        result['status'] = 'ON_KONTROL_UYGUN_DEGIL'
        result['reason'] = 'DONUS_KAPSAMINDA_BOSLUK_YETERSIZ_VEYA_BELIRSIZ'
    return result


def main():
    print('=== RESCUE-VLA V4 DONUS ON KONTROL ===')
    print('Hareket: YOK | Egitim onayi: YOK | Internet: YOK')
    try:
        radius, sensor_offset, collisions = robot_bounds()
    except (OSError, ValueError, TypeError, ET.ParseError) as exc:
        print('ROBOT_GEOMETRISI_DENETLENEMEDI:', exc)
        print('Collision veya sensor modelini manuel incelemek gerekiyor.')
        return
    print('Robot collision ust yaricap siniri:', round(radius, 3), 'm')
    print('LiDAR sensor ofseti:', round(sensor_offset, 3), 'm')
    print('Istenen on kontrol guvenlik payi:', MARGIN_M, 'm')
    records = [check_observation(p, radius, sensor_offset) for p in sorted(OBSERVATIONS.glob('*/observation.json'))]
    for item in records:
        if item['scenario'] in ('on_kapali_sol_acik', 'on_kapali_sag_acik'):
            print(item['id'], '|', item['scenario'], '|', item['status'], '|', item['reason'])
            if 'rotation_clearance_lower_bound_m' in item:
                print('  hesaplanan asgari pay:', item['rotation_clearance_lower_bound_m'], 'm')
    report = {
        'schema': 'rescue_vla_v4_turn_precheck_v1',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'method': 'Collision geometri ust siniri ve 360 LiDAR asgari mesafesi',
        'disclaimer': 'Bu yalnızca LiDAR yuksekligindeki geometrik on kontroldur. 3D carpisma, dusuk engel, kayma, dinamik engel ve gercek donus guvenligi kanitlanmamistir.',
        'robot_radius_upper_bound_m': radius,
        'sensor_offset_m': sensor_offset,
        'collision_geometries': collisions,
        'required_clearance_margin_m': MARGIN_M,
        'records': records,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('RAPOR:', OUTPUT)
    print('turn_safety_verified alanlari degistirilmedi.')
    print('Gercek donus testi ve insan onayi olmadan egitime alinmaz.')


if __name__ == '__main__':
    main()
