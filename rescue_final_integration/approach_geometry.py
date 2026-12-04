import math

IMAGE_WIDTH = 320
IMAGE_HEIGHT = 240
HFOV_RAD = math.radians(80.0)


def bearing_from_bbox(bbox, width=IMAGE_WIDTH, hfov=HFOV_RAD):
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError('Gecersiz YOLO bbox')
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError('Gecersiz YOLO bbox sayisi')
    if x1 < 0 or x2 > width or x1 >= x2 or y1 >= y2:
        raise ValueError('Gecersiz YOLO kutu geometrisi')
    u = (x1 + x2) / 2
    focal = width / (2 * math.tan(hfov / 2))
    return math.atan((width / 2 - u) / focal)


def get_box_height(bbox):
    return float(bbox[3]) - float(bbox[1])


def corridor_clearance(scan, bearing_rad, half_width_rad=math.radians(22)):
    candidates = []
    for i, distance in enumerate(scan.ranges):
        angle = scan.angle_min + scan.angle_increment * i
        delta = math.atan2(math.sin(angle - bearing_rad), math.cos(angle - bearing_rad))
        if abs(delta) > half_width_rad:
            continue
        if math.isinf(distance) and distance > 0:
            candidates.append(float(scan.range_max))
        elif math.isfinite(distance) and scan.range_min <= distance <= scan.range_max:
            candidates.append(float(distance))
    if len(candidates) < 8:
        return None
    return min(candidates)


def odom_yaw(q):
    return math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2*(q.y*q.y + q.z*q.z))


def normalize_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def target_point(x, y, yaw, bearing_rad, step):
    theta = normalize_angle(yaw + bearing_rad)
    return x + step * math.cos(theta), y + step * math.sin(theta), theta
