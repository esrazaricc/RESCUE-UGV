import argparse
import json
import math
import os
import sys
import time
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose, ComputePathToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
from tf2_ros import Buffer, TransformListener

ROOT = Path.home() / 'rescue_ugv'
MAP = '/map'
SCAN = '/rescue_ugv/scan'
ODOM = '/model/rescue_ugv/odometry'
CAMERA = '/rescue_ugv/camera'
REQUEST = '/rescue_ugv/cmd_vel_request'
BASE_FRAME = 'rescue_ugv/chassis'


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def angle_of(x):
    return math.atan2(math.sin(x), math.cos(x))


class FrontierPlanner:
    def __init__(self, safe_radius=0.85, camera_fov=70.0):
        self.safe_radius = float(safe_radius)
        self.camera_fov = math.radians(camera_fov)
        self.seen = None
        self.seen_key = None
        self.seen_geometry = None
        self.blacklist = []
        self.visited_goals = []
        self.travel_cells = set()
        self.last_stats = {}
        self.aerial_guide = None

    def map_geometry(self, msg):
        info = msg.info
        w, h, res = int(info.width), int(info.height), float(info.resolution)
        if w < 10 or h < 10 or res <= 0:
            raise ValueError('Harita geometrisi gecersiz')
        q = info.origin.orientation
        yaw = yaw_of(q)
        return w, h, res, float(info.origin.position.x), float(info.origin.position.y), yaw

    def world_cell(self, geom, x, y):
        w, h, res, ox, oy, yaw = geom
        dx, dy = x - ox, y - oy
        lx = math.cos(yaw) * dx + math.sin(yaw) * dy
        ly = -math.sin(yaw) * dx + math.cos(yaw) * dy
        c, r = int(math.floor(lx / res)), int(math.floor(ly / res))
        if 0 <= c < w and 0 <= r < h:
            return r, c
        return None

    def cell_world(self, geom, r, c):
        _, _, res, ox, oy, yaw = geom
        lx, ly = (c + 0.5) * res, (r + 0.5) * res
        return ox + math.cos(yaw) * lx - math.sin(yaw) * ly, oy + math.sin(yaw) * lx + math.cos(yaw) * ly

    def arrays(self, msg):
        g = self.map_geometry(msg)
        w, h, _, _, _, _ = g
        a = np.asarray(msg.data, dtype=np.int16)
        if a.size != w * h:
            raise ValueError('Harita veri uzunlugu gecersiz')
        a = a.reshape(h, w)
        key = (h, w, round(g[2], 6), round(g[3], 3), round(g[4], 3), round(g[5], 4))
        if self.seen_key != key:
            preserved = np.zeros((h, w), dtype=bool)
            if self.seen is not None and self.seen_geometry is not None:
                old = self.seen_geometry
                old_rows, old_cols = np.nonzero(self.seen)
                if len(old_rows):
                    lx = (old_cols + 0.5) * old[2]
                    ly = (old_rows + 0.5) * old[2]
                    wx = old[3] + np.cos(old[5]) * lx - np.sin(old[5]) * ly
                    wy = old[4] + np.sin(old[5]) * lx + np.cos(old[5]) * ly
                    dx = wx - g[3]
                    dy = wy - g[4]
                    nc = np.floor((np.cos(g[5]) * dx + np.sin(g[5]) * dy) / g[2]).astype(np.int64)
                    nr = np.floor((-np.sin(g[5]) * dx + np.cos(g[5]) * dy) / g[2]).astype(np.int64)
                    inside = (nr >= 0) & (nr < h) & (nc >= 0) & (nc < w)
                    preserved[nr[inside], nc[inside]] = True
            self.seen = preserved
            self.seen_key = key
            self.seen_geometry = g
        return g, a

    def best_camera_heading(self, geom, grid, x, y, travel_yaw):
        best_yaw = float(travel_yaw)
        best_score = -1e12
        for delta in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            heading = angle_of(float(delta))
            # Avoid turning back 180 degrees at every exploration goal.
            if abs(angle_of(heading - travel_yaw)) > math.pi / 2:
                continue
            viewed = set()
            score = 0.0
            cam_x = x + 0.36 * math.cos(heading)
            cam_y = y + 0.36 * math.sin(heading)
            for offset in np.linspace(-self.camera_fov * 0.5, self.camera_fov * 0.5, 13):
                ray = heading + float(offset)
                for distance in np.arange(0.20, 4.05, 0.18):
                    cell = self.world_cell(geom, cam_x + distance * math.cos(ray), cam_y + distance * math.sin(ray))
                    if cell is None:
                        break
                    r, c = cell
                    value = int(grid[r, c])
                    if value < 0:
                        score += 0.20
                        break
                    unique = (r, c) not in viewed
                    viewed.add((r, c))
                    if value > 20:
                        if unique:
                            score += 2.0 if not self.seen[r, c] else 0.28
                        break
                    if unique:
                        score += 0.07 if not self.seen[r, c] else 0.006
            score -= 0.22 * abs(angle_of(heading - travel_yaw)) / math.pi
            if score > best_score:
                best_score, best_yaw = score, heading
        return float(best_yaw), round(float(best_score), 3)

    def camera_observe(self, msg, pose):
        g, a = self.arrays(msg)
        x, y, yaw = pose
        # Coverage memory in map coordinates; independent of grid resizing.
        self.travel_cells.add((math.floor(x / 0.75), math.floor(y / 0.75)))
        x += 0.36 * math.cos(yaw)
        y += 0.36 * math.sin(yaw)
        for angle in np.linspace(-self.camera_fov / 2, self.camera_fov / 2, 25):
            theta = yaw + angle
            for distance in np.arange(0.2, 4.01, max(0.08, g[2])):
                cell = self.world_cell(g, x + distance * math.cos(theta), y + distance * math.sin(theta))
                if cell is None:
                    break
                r, c = cell
                if a[r, c] < 0:
                    break
                self.seen[r, c] = True
                if a[r, c] > 20:
                    break

    def save_visual_map(self, msg, pose, goals, path):
        g, a = self.arrays(msg)
        h, w = a.shape
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = (85, 85, 85)
        canvas[(a >= 0) & (a <= 20)] = (224, 224, 224)
        canvas[a >= 65] = (35, 35, 35)
        canvas[self.seen & (a >= 0)] = (220, 178, 110)
        for goal in goals:
            point = goal.get('goal', {})
            if not point or 'x' not in point:
                continue
            cell = self.world_cell(g, point['x'], point['y'])
            if cell is not None:
                cv2.circle(canvas, (cell[1], cell[0]), 3, (55, 180, 55), -1)
        robot_cell = self.world_cell(g, pose[0], pose[1])
        if robot_cell is not None:
            cv2.circle(canvas, (robot_cell[1], robot_cell[0]), 5, (40, 40, 240), -1)
            tip = self.world_cell(g, pose[0] + 0.8 * math.cos(pose[2]), pose[1] + 0.8 * math.sin(pose[2]))
            if tip is not None:
                cv2.arrowedLine(canvas, (robot_cell[1], robot_cell[0]), (tip[1], tip[0]), (0, 0, 220), 2, tipLength=0.28)
        canvas = cv2.flip(canvas, 0)
        scale = min(4, max(1, int(900 / max(h, w))))
        cv2.imwrite(str(path), cv2.resize(canvas, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST))
        return {'visual_seen_cells': int(np.count_nonzero(self.seen)), 'known_cells': int(np.count_nonzero(a >= 0))}

    def save_diagnostic_map(self, msg, pose, path):
        g, a = self.arrays(msg)
        h, w = a.shape
        free = (a >= 0) & (a <= 20)
        hard = a > 20
        hard[a < 0] = False
        src = np.where(hard, 0, 255).astype(np.uint8)
        src[0, :] = 0
        src[-1, :] = 0
        src[:, 0] = 0
        src[:, -1] = 0
        dist = cv2.distanceTransform(src, cv2.DIST_L2, 5) * g[2]
        img = np.full((h, w, 3), (80, 80, 80), np.uint8)
        img[free] = (196, 196, 196)
        img[hard] = (12, 12, 12)
        img[free & (dist >= 0.56)] = (75, 150, 85)
        img[free & (dist >= 0.70)] = (65, 195, 80)
        img[free & (dist >= 0.85)] = (40, 235, 65)
        cell = self.world_cell(g, pose[0], pose[1])
        if cell is not None:
            cv2.circle(img, (cell[1], cell[0]), 4, (0, 0, 255), -1)
        img = cv2.flip(img, 0)
        scale = min(4, max(1, int(850 / max(h, w))))
        result = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
        return bool(cv2.imwrite(str(path), result))

    def choose(self, msg, pose, vla_action):
        g, a = self.arrays(msg)
        h, w = a.shape
        x, y, yaw = pose
        robot_cell = self.world_cell(g, x, y)
        if robot_cell is None:
            self.last_stats = {'reason': 'ROBOT_HARITA_DISINDA', 'pose': [round(x, 3), round(y, 3)]}
            return []
        r0, c0 = robot_cell
        free = (a >= 0) & (a <= 20)
        occupied = a >= 65
        uncertain = (a > 20) & (a < 65)
        unknown = a < 0
        hard = occupied | uncertain
        obstacle_source = np.where(hard, 0, 255).astype(np.uint8)
        obstacle_source[0, :] = 0
        obstacle_source[-1, :] = 0
        obstacle_source[:, 0] = 0
        obstacle_source[:, -1] = 0
        dist_obstacle = cv2.distanceTransform(obstacle_source, cv2.DIST_L2, 5) * g[2]
        stats = {
            'map_size': [w, h], 'resolution_m': round(g[2], 4),
            'free_cells': int(np.count_nonzero(free)),
            'occupied_cells': int(np.count_nonzero(occupied)),
            'uncertain_cells': int(np.count_nonzero(uncertain)),
            'unknown_cells': int(np.count_nonzero(unknown)),
            'robot_cell': [int(r0), int(c0)], 'robot_cell_value': int(a[r0, c0]),
            'robot_obstacle_clearance_m': round(float(dist_obstacle[r0, c0]), 3),
            'obstacle_distance_excludes_unknown': True, 'start_snap_is_not_a_path': True,
            'nav2_path_check_required': True, 'thresholds': []
        }
        if np.count_nonzero(free) < 30:
            stats['reason'] = 'YETERSIZ_HARITA'
            self.last_stats = stats
            return []
        free_labels_count, free_labels = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
        start_cell = robot_cell
        if not free[r0, c0]:
            rr, cc = np.where(free)
            if not len(rr):
                stats['reason'] = 'ROBOT_CEVRESINDE_BILINEN_BOS_ALAN_YOK'
                self.last_stats = stats
                return []
            sq = (rr - r0) ** 2 + (cc - c0) ** 2
            nearest = int(np.argmin(sq))
            start_distance = float(np.sqrt(sq[nearest]) * g[2])
            stats['nearest_known_free_m'] = round(start_distance, 3)
            if start_distance > 0.25:
                stats['reason'] = 'ROBOT_HUCRESI_BOS_DEGIL_YAKIN_BOS_HUCRE_YOK'
                self.last_stats = stats
                return []
            start_cell = (int(rr[nearest]), int(cc[nearest]))
        free_component = (free_labels == free_labels[start_cell])
        stats['known_free_component_cells'] = int(np.count_nonzero(free_component))
        unknown_gain = cv2.boxFilter(unknown.astype(np.float32), -1, (max(5, int(round(2.4 / g[2])) | 1),) * 2, normalize=True)
        visible_gain = cv2.boxFilter((free & ~self.seen).astype(np.float32), -1, (max(5, int(round(2.4 / g[2])) | 1),) * 2, normalize=True)
        frontier = free & (cv2.dilate(unknown.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0)
        stats['frontier_cells_all'] = int(np.count_nonzero(frontier))
        preferred = 0.0 if vla_action == 'ILERI' else math.pi / 2 if vla_action == 'SOLA' else -math.pi / 2 if vla_action == 'SAGA' else 0.0
        floors = [self.safe_radius, 0.70, 0.56]
        thresholds = []
        for value in floors:
            value = round(float(value), 3)
            if value >= 0.55 and value not in thresholds and value <= self.safe_radius:
                thresholds.append(value)
        for threshold in thresholds:
            step = {'clearance_m': threshold}
            allowed = free_component & (dist_obstacle >= threshold)
            step['safe_cells_total'] = int(np.count_nonzero(free & (dist_obstacle >= threshold)))
            step['safe_cells_robot_free_region'] = int(np.count_nonzero(allowed))
            if not np.any(allowed):
                step['reason'] = 'BOS_BOLGEDE_YETERLI_ENGEL_ACIKLIGI_YOK'
                stats['thresholds'].append(step)
                continue
            rr, cc = np.where(allowed)
            sd2 = (rr - r0) ** 2 + (cc - c0) ** 2
            nearest = int(np.argmin(sd2))
            sr, sc = int(rr[nearest]), int(cc[nearest])
            snap_distance = float(np.sqrt(sd2[nearest]) * g[2])
            step['nearest_start_clearance_m'] = round(float(dist_obstacle[sr, sc]), 3)
            step['nearest_start_distance_m'] = round(snap_distance, 3)
            if snap_distance > 1.8:
                step['reason'] = 'BASLANGICA_1_8M_ICINDE_UYGUN_HUCRE_YOK'
                stats['thresholds'].append(step)
                continue
            _, labels = cv2.connectedComponents(allowed.astype(np.uint8), connectivity=4)
            reachable = allowed & (labels == labels[sr, sc])
            step['reachable_cells'] = int(np.count_nonzero(reachable))
            step['reachable_frontier_cells'] = int(np.count_nonzero(frontier & reachable))
            rows, cols = np.where(reachable)
            world_x = g[3] + np.cos(g[5]) * (cols + 0.5) * g[2] - np.sin(g[5]) * (rows + 0.5) * g[2]
            world_y = g[4] + np.sin(g[5]) * (cols + 0.5) * g[2] + np.cos(g[5]) * (rows + 0.5) * g[2]
            d = np.hypot(world_x - x, world_y - y)
            distance_ok = (d >= 0.8) & (d <= 4.5)
            step['distance_ok_cells'] = int(np.count_nonzero(distance_ok))
            if not np.any(distance_ok):
                step['reason'] = 'HEDEF_MESAFE_ARALIGI_BOS'
                stats['thresholds'].append(step)
                continue
            rows, cols, world_x, world_y, d = [arr[distance_ok] for arr in (rows, cols, world_x, world_y, d)]
            gain_u = unknown_gain[rows, cols]
            gain_v = visible_gain[rows, cols]
            eligible = (gain_u >= 0.025) | (gain_v >= 0.055)
            if self.aerial_guide is not None:
                target = self.aerial_guide.target
                td = np.hypot(world_x-target[0], world_y-target[1])
                eligible |= (td >= 2.0) & (td <= 3.5)
            for gx, gy in self.blacklist:
                eligible &= np.hypot(world_x - gx, world_y - gy) >= 0.6
            step['information_gain_candidates'] = int(np.count_nonzero(eligible))
            if not np.any(eligible):
                step['reason'] = 'YENI_GORUS_ALANI_VEYA_FRONTIER_ADAYI_YOK'
                stats['thresholds'].append(step)
                continue
            rows, cols, world_x, world_y, d, gain_u, gain_v = [arr[eligible] for arr in (rows, cols, world_x, world_y, d, gain_u, gain_v)]
            heading = np.arctan2(world_y - y, world_x - x) - yaw
            heading = np.arctan2(np.sin(heading), np.cos(heading))
            bias = 0.35 * np.cos(heading - preferred)
            # Prefer new viewpoints and new regions rather than distance alone.
            score = 2.2 * gain_u + 3.0 * gain_v + 0.12 * np.minimum(d, 3.5) + bias + 0.40 * frontier[rows, cols]
            near_visit = np.zeros(len(d), dtype=bool)
            for gx, gy in self.visited_goals:
                near_visit |= np.hypot(world_x - gx, world_y - gy) < 1.0
            near_travel = np.zeros(len(d), dtype=bool)
            for cx, cy in self.travel_cells:
                near_travel |= np.hypot(world_x - (cx + 0.5)*0.75, world_y - (cy + 0.5)*0.75) < 0.9
            score -= 1.8 * near_visit + 0.8 * near_travel
            if self.aerial_guide is not None:
                score += self.aerial_guide.boost(world_x, world_y, pose)
            # Revisited viewpoints remain fallback options if no novel route works.
            step['novel_candidates'] = int(np.count_nonzero(~near_visit & ~near_travel))
            selected = []
            for i in np.lexsort((-score, near_visit.astype(int))):
                gx, gy = float(world_x[i]), float(world_y[i])
                MIN_GOAL_CLEARANCE_V6 = 1.40
                if float(dist_obstacle[rows[i], cols[i]]) < MIN_GOAL_CLEARANCE_V6:
                    continue
                if any(math.hypot(gx - item['x'], gy - item['y']) < 1.10 for item in selected):
                    continue
                travel_yaw = math.atan2(gy - y, gx - x)
                look_yaw, look_score = self.best_camera_heading(g, a, gx, gy, travel_yaw)
                selected.append({'x': round(gx, 3), 'y': round(gy, 3), 'yaw': round(look_yaw, 5),
                                 'travel_yaw': round(travel_yaw, 5),
                                 'view_score': look_score,
                                 'goal_yaw_selects_camera_view': True,
                                 'score': round(float(score[i]), 4),
                                 'unknown_gain': round(float(gain_u[i]), 4),
                                 'visual_gain': round(float(gain_v[i]), 4),
                                 'euclidean_m': round(float(d[i]), 3),
                                 'obstacle_clearance_m': round(float(dist_obstacle[rows[i], cols[i]]), 3),
                                 'clearance_threshold_m': threshold,
                                 'is_frontier_cell': bool(frontier[rows[i], cols[i]])})
                if self.aerial_guide is not None:
                    selected[-1] = self.aerial_guide.decorate(selected[-1], pose, lambda x,y: self.world_cell(g,x,y), a)
                if len(selected) >= 12:
                    break
            step['candidate_goals'] = len(selected)
            step['reason'] = 'NAV2_ON_KONTROL_BEKLENIYOR' if selected else 'SECIMDEN_SONRA_ADAY_YOK'
            stats['thresholds'].append(step)
            if selected:
                stats['reason'] = 'ADAYLAR_BULUNDU_NAV2_KONTROLU_GEREKLI'
                stats['used_clearance_m'] = threshold
                stats['candidates'] = len(selected)
                stats['reachable_cells'] = step['reachable_cells']
                stats['visible_cells'] = int(np.count_nonzero(self.seen))
                self.last_stats = stats
                return selected
        stats['reason'] = 'TUM_ESIKLERDE_HEDEF_BULUNAMADI'
        self.last_stats = stats
        return []


class SearchNode(Node):
    def __init__(self):
        super().__init__('rescue_vla_nav2_search', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.lock = threading.Lock()
        self.data = {}
        self.received = {}
        from collections import deque

        self.sensor_history = {
            k: deque(maxlen=128)
            for k in ('frame', 'scan', 'odom')
        }
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.nav = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.plan = ActionClient(self, ComputePathToPose, '/compute_path_to_pose')
        map_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, MAP, lambda m: self.accept('map', m), map_qos)
        self.create_subscription(LaserScan, SCAN, lambda m: self.accept('scan', m), qos_profile_sensor_data)
        self.create_subscription(Odometry, ODOM, lambda m: self.accept('odom', m), qos_profile_sensor_data)
        self.create_subscription(Image, CAMERA, self.on_image, qos_profile_sensor_data)

    def accept(self, name, msg):
        with self.lock:
            self.data[name] = msg
            self.received[name] = time.monotonic()

            if name in self.sensor_history:
                stamp = msg.header.stamp
                ns = stamp.sec * 1000000000 + stamp.nanosec

                self.sensor_history[name].append(
                    (ns, self.received[name], msg)
                )

    def on_image(self, msg):
        enc = msg.encoding.lower()
        formats = {'rgb8': (3, cv2.COLOR_RGB2BGR), 'bgr8': (3, None), 'rgba8': (4, cv2.COLOR_RGBA2BGR), 'bgra8': (4, cv2.COLOR_BGRA2BGR)}
        if enc not in formats:
            return
        bands, transform = formats[enc]
        if not msg.width or not msg.height or msg.step < msg.width * bands:
            return
        raw = np.frombuffer(msg.data, dtype=np.uint8)
        if raw.size < msg.step * msg.height:
            return
        frame = raw[:msg.step * msg.height].reshape(msg.height, msg.step)[:, :msg.width * bands].reshape(msg.height, msg.width, bands)
        frame = cv2.cvtColor(frame, transform) if transform is not None else frame.copy()
        with self.lock:
            self.data['frame'] = frame
            self.received['frame'] = time.monotonic()

            stamp = msg.header.stamp
            ns = stamp.sec * 1000000000 + stamp.nanosec

            self.sensor_history['frame'].append(
                (ns, self.received['frame'], frame)
            )

    def sensor_buffers(self):
        with self.lock:
            return {
                k: list(values)
                for k, values in self.sensor_history.items()
            }

    def snapshot(self):
        with self.lock:
            return self.data.copy(), self.received.copy()

    def ready(self, need_map=True):
        data, seen = self.snapshot()
        need = ['scan', 'odom', 'frame'] + (['map'] if need_map else [])
        now = time.monotonic()
        return all(k in data and now - seen.get(k, 0) < (12 if k == 'map' else 1.7) for k in need)

    def pose(self):
        tf = self.buffer.lookup_transform('map', BASE_FRAME, Time())
        p = tf.transform.translation
        q = tf.transform.rotation
        return float(p.x), float(p.y), yaw_of(q)

    def graph_ok(self):
        def names(topic):
            return [p.node_name for p in self.get_publishers_info_by_topic(topic)]
        src = names('/cmd_vel')
        request = names(REQUEST)
        return (src == ['collision_monitor'] and request == ['rescue_nav2_watchdog_bridge'] and
                self.count_subscribers(REQUEST) == 1 and self.count_publishers('/clock') == 1 and
                self.count_publishers(SCAN) == 1 and self.count_publishers(ODOM) == 1 and
                self.count_publishers('/model/rescue_ugv/cmd_vel') == 1)


def make_goal(node, x, y, yaw):
    p = PoseStamped()
    p.header.frame_id = 'map'
    p.header.stamp = node.get_clock().now().to_msg()
    p.pose.position.x = float(x)
    p.pose.position.y = float(y)
    p.pose.orientation.z = math.sin(yaw / 2)
    p.pose.orientation.w = math.cos(yaw / 2)
    return p


def await_future(future, timeout):
    deadline = time.monotonic() + timeout
    while rclpy.ok() and not future.done() and time.monotonic() < deadline:
        time.sleep(0.04)
    return future.done()



def _route_clearance_v63(candidate):
    import os
    import math

    if os.getenv("RESCUE_SIM_ROUTE_V63") != "1":
        return 1.0

    try:
        threshold = float(
            candidate.get("clearance_threshold_m", 0.85)
        )
        if not math.isfinite(threshold):
            return 1.0
        return max(0.85, threshold)
    except (ValueError, TypeError, AttributeError):
        return 1.0

def validate_full_route(node, path, candidate):
    from nav2_msgs.srv import GetCostmap

    if not node.ready() or not node.graph_ok():
        return False, {'reason': 'ROTA_SENSOR_GUVENLIK_KAYBI'}

    client = node.create_client(
        GetCostmap,
        '/global_costmap/get_costmap'
    )

    try:
        if not client.wait_for_service(timeout_sec=3.0):
            return False, {'reason': 'ROTA_COSTMAP_SERVIS_YOK'}

        future = client.call_async(GetCostmap.Request())

        if not await_future(future, 5.0):
            return False, {'reason': 'ROTA_COSTMAP_TIMEOUT'}

        response = future.result()

        if response is None:
            return False, {'reason': 'ROTA_COSTMAP_BOS'}

        cm = response.map

    finally:
        node.destroy_client(client)

    if cm.header.frame_id != 'map' or path.header.frame_id != 'map':
        return False, {'reason': 'ROTA_FRAME_HATASI'}

    w = int(cm.metadata.size_x)
    h = int(cm.metadata.size_y)
    res = float(cm.metadata.resolution)

    if w <= 0 or h <= 0 or not math.isfinite(res) or res <= 0:
        return False, {'reason': 'ROTA_HARITA_GECERSIZ'}

    if len(cm.data) != w * h:
        return False, {'reason': 'ROTA_HARITA_BOYUT_HATASI'}

    origin = cm.metadata.origin.position
    origin_yaw = yaw_of(cm.metadata.origin.orientation)

    if abs(origin_yaw) > 0.001:
        return False, {'reason': 'ROTA_HARITA_ROTASYONU'}

    grid = np.asarray(
        cm.data, dtype=np.uint8
    ).reshape(h, w)

    free = (grid != 254).astype(np.uint8)
    unknown = grid == 255

    padded = np.pad(
        free,
        1,
        mode='constant',
        constant_values=1
    )

    distances = cv2.distanceTransform(
        padded,
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE
    )[1:-1, 1:-1] * res

    required_clearance = _route_clearance_v63(candidate)
    cell_margin = math.sqrt(2) * res

    # Same rectangle as Nav2 (including its 1 cm padding).
    footprint_radius = math.hypot(0.58, 0.57)
    known_radius = footprint_radius + res / 4

    def known_footprint(x, y):
        gx = (x - origin.x) / res
        gy = (y - origin.y) / res

        radius_cells = known_radius / res

        if (
            gx - radius_cells < 0
            or gy - radius_cells < 0
            or gx + radius_cells >= w
            or gy + radius_cells >= h
        ):
            return False

        c0 = max(0, math.floor(gx - radius_cells))
        c1 = min(w, math.ceil(gx + radius_cells) + 1)
        r0 = max(0, math.floor(gy - radius_cells))
        r1 = min(h, math.ceil(gy + radius_cells) + 1)

        rows, cols = np.nonzero(
            unknown[r0:r1, c0:c1]
        )

        rows = rows + r0
        cols = cols + c0

        dx = np.maximum(
            np.abs(cols + 0.5 - gx) - 0.5,
            0.0
        )

        dy = np.maximum(
            np.abs(rows + 0.5 - gy) - 0.5,
            0.0
        )

        return not bool(
            np.any(
                np.hypot(dx, dy) <= radius_cells
            )
        )

    points = [tuple(node.pose()[:2])]

    for stamped in path.poses:
        if stamped.header.frame_id not in ('', 'map'):
            return False, {'reason': 'ROTA_NOKTA_FRAME_HATASI'}

        pos = stamped.pose.position

        points.append((
            float(pos.x),
            float(pos.y)
        ))

    # Navfn may return a path to a different pose than the requested goal.
    # Check the actual endpoint before appending the desired goal.
    goal_xy = (float(candidate['x']), float(candidate['y']))
    endpoint = points[-1]
    endpoint_error = math.hypot(endpoint[0]-goal_xy[0], endpoint[1]-goal_xy[1])
    if not math.isfinite(endpoint_error) or endpoint_error > 0.12:
        return False, {'reason': 'GOAL_ENDPOINT_MISMATCH',
                       'endpoint_error_m': round(endpoint_error, 3)}
    # Account for the 15 cm goal checker tolerance, discretization and drift.
    terminal_required = required_clearance + 0.30
    for label, (ex, ey) in (('planned', endpoint), ('requested', goal_xy)):
        ec = math.floor((ex-origin.x)/res)
        er = math.floor((ey-origin.y)/res)
        if not (0 <= ec < w and 0 <= er < h):
            return False, {'reason': 'GOAL_ENDPOINT_OUTSIDE', 'endpoint': label}
        terminal_clearance = max(0.0, float(distances[er, ec])-cell_margin)
        if grid[er, ec] >= 253 or terminal_clearance < terminal_required:
            return False, {'reason': 'GOAL_STOP_ZONE_UNSAFE', 'endpoint': label,
                           'clearance_m': round(terminal_clearance, 3),
                           'required_m': round(terminal_required, 3)}
    print('GOAL_STOP_ZONE_OK:', round(endpoint_error, 3), flush=True)
    points.append(goal_xy)

    import os

    escape_enabled = (
        os.getenv("RESCUE_SIM_ROUTE_V63") == "1"
        and os.getenv("RESCUE_SIM_ESCAPE_V64") == "1"
    )

    escape_limit = 1.50
    escape_floor = max(0.60, footprint_radius + 0.05)
    escape_active = False
    escape_finished = False
    escape_peak = 0.0
    escape_samples = 0
    start_clearance = None

    minimum = math.inf
    checked = 0
    route_length = 0.0
    unknown_footprint_samples = 0
    first_unknown_footprint = None

    for first, second in zip(points, points[1:]):

        if not all(
            math.isfinite(v)
            for v in (*first, *second)
        ):
            return False, {'reason': 'ROTA_KOORDINAT_GECERSIZ'}

        length = math.hypot(
            second[0] - first[0],
            second[1] - first[1]
        )

        route_length += length

        steps = max(
            1,
            math.ceil(length / (res / 2))
        )

        for i in range(steps + 1):
            ratio = i / steps

            x = first[0] + ratio * (second[0] - first[0])
            y = first[1] + ratio * (second[1] - first[1])

            c = math.floor((x - origin.x) / res)
            r = math.floor((y - origin.y) / res)

            if not (0 <= c < w and 0 <= r < h):
                return False, {'reason': 'ROTA_HARITA_DISI'}

            clearance = max(
                0.0,
                float(distances[r, c]) - cell_margin
            )

            minimum = min(minimum, clearance)
            checked += 1

            if grid[r, c] >= 253:
                return False, {
                    'reason': 'ROTA_GECILEMEZ_HUCRE',
                    'x': round(x, 3),
                    'y': round(y, 3),
                    'cost': int(grid[r, c])
                }

            footprint_known = known_footprint(x, y)

            if not footprint_known:
                unknown_footprint_samples += 1

                if first_unknown_footprint is None:
                    first_unknown_footprint = {
                        'x': round(x, 3),
                        'y': round(y, 3)
                    }

            distance_from_start = (
                route_length - length + ratio * length
            )

            if checked == 1:
                start_clearance = clearance
                escape_active = (
                    escape_enabled
                    and clearance < required_clearance
                )
                escape_peak = clearance

            if escape_active and clearance >= required_clearance:
                escape_finished = True

            if clearance < required_clearance:
                escape_ok = (
                    escape_active
                    and not escape_finished
                    and distance_from_start <= escape_limit
                    and int(grid[r, c]) < 128
                    and footprint_known
                    and clearance >= escape_floor
                    and clearance + res / 2 >= escape_peak
                )

                if escape_ok:
                    escape_samples += 1
                    escape_peak = max(escape_peak, clearance)
                    continue

                return False, {
                    'reason': 'ROTA_FIZIKSEL_ENGEL_YAKIN',
                    'x': round(x, 3),
                    'y': round(y, 3),
                    'cost': int(grid[r, c]),
                    'clearance_m': round(clearance, 3),
                    'required_m': required_clearance
                }

    if escape_active and not escape_finished:
        return False, {
            'reason': 'ESCAPE_ACIK_ALANA_ULASAMADI',
            'start_clearance_m': start_clearance
        }

    if not node.ready() or not node.graph_ok():
        return False, {'reason': 'ROTA_SON_GUVENLIK_KAYBI'}

    if escape_samples:
        print(
            'ROUTE_ESCAPE_V64: KONTROLLU_CIKIS_ROTASI',
            '| baslangic:', round(start_clearance, 3),
            '| alt_sinir:', round(escape_floor, 3),
            '| ornek:', escape_samples,
            flush=True
        )

    if unknown_footprint_samples:
        print(
            'ROTA_BILINMEYEN_CEVRE_UYARISI:',
            json.dumps({
                'unknown_footprint_samples': unknown_footprint_samples,
                'checked_samples': checked,
                'first_unknown': first_unknown_footprint
            }, ensure_ascii=False),
            flush=True
        )

    return True, {
        'reason': 'ROTA_ACIKLIK_UYGUN',
        'minimum_clearance_m': round(minimum, 3),
        'known_footprint_verified': unknown_footprint_samples == 0,
        'unknown_footprint_samples': unknown_footprint_samples,
        'first_unknown_footprint': first_unknown_footprint,
        'known_radius_m': round(known_radius, 3),
        'checked_points': checked,
        'escape_used': escape_samples > 0,
        'escape_samples': escape_samples,
        'start_clearance_m': start_clearance,
        'escape_completed': escape_finished,
        'route_length_m': round(route_length, 3)
    }


def preflight_path(node, candidate):
    if hasattr(node, '_v9_route_checks'):
        node._v9_route_checks.append(None)
    g = ComputePathToPose.Goal()
    g.goal = make_goal(
        node,
        candidate['x'],
        candidate['y'],
        candidate['yaw']
    )
    g.planner_id = 'GridBased'
    g.use_start = False

    def finish(ok, reason, **details):
        print(
            'ROTA_TESHIS:',
            json.dumps({
                'x': candidate['x'],
                'y': candidate['y'],
                'backtrack': bool(candidate.get('backtrack')),
                'accepted': ok,
                'reason': reason,
                **details
            }, ensure_ascii=False),
            flush=True
        )
        return ok, reason

    send = node.plan.send_goal_async(g)

    if not await_future(send, 5.0):
        return finish(False, 'PLAN_KABUL_ZAMAN_ASIMI')

    handle = send.result()

    if handle is None or not handle.accepted:
        return finish(False, 'PLAN_REDDEDILDI')

    fut = handle.get_result_async()

    if not await_future(fut, 10.0):
        handle.cancel_goal_async()
        return finish(False, 'PLAN_ZAMAN_ASIMI')

    result = fut.result()

    if result is None:
        return finish(False, 'PLAN_SONUCU_YOK')

    payload = result.result
    code = int(getattr(payload, 'error_code', -1))
    message = str(getattr(payload, 'error_msg', ''))
    count = len(payload.path.poses)

    details = {
        'action_status': int(result.status),
        'error_code': code,
        'error_msg': message,
        'path_points': count
    }

    if result.status != GoalStatus.STATUS_SUCCEEDED or count < 2 or code not in (0, -1):
        return finish(
            False,
            f'NAV2_ROTA_RED_{code}: {message}',
            **details
        )

    safe, route_check = validate_full_route(
        node,
        payload.path,
        candidate
    )

    print(
        'ROTA_GUVENLIK_ANALIZI:',
        json.dumps(route_check, ensure_ascii=False),
        flush=True
    )

    details['route_safety'] = route_check

    if getattr(node, '_v9_route_checks', None):
        node._v9_route_checks[-1] = dict(route_check)

    if safe and candidate.get('strict_known_route'):
        if not route_check.get('known_footprint_verified'):
            return finish(
                False,
                'YENI_HEDEF_BILINMEYEN_GOVDE_ALANI',
                **details
            )

        limit = float(candidate.get('max_route_length_m',3.0))

        if route_check.get('route_length_m',float('inf')) > limit:
            return finish(
                False,
                'YENI_HEDEF_ROTA_COK_UZUN',
                **details
            )

        recovery_escape_ok = (
            candidate.get('allow_recovery_escape_v10') is True
            and route_check.get('escape_completed') is True
            and route_check.get('known_footprint_verified') is True
            and route_check.get('unknown_footprint_samples') == 0
            and route_check.get('minimum_clearance_m',0) >= 0.60
            and node.ready()
            and node.graph_ok()
        )

        if route_check.get('escape_used') and recovery_escape_ok:
            print(
                'RECOVERY_ESCAPE_V10: KONTROLLU_CIKIS_ONAYI',
                flush=True
            )

        if route_check.get('escape_used') and not recovery_escape_ok:
            return finish(
                False,
                'YENI_HEDEF_ESCAPE_KABUL_EDILMEDI',
                **details
            )

    if not safe:
        return finish(
            False,
            route_check['reason'],
            **details
        )

    return finish(True, 'NAV2_PLAN_HAZIR', **details)


def vla_snapshot(data, stamps):
    from rescue_vla_v4_veri_kaydet import get_sectors
    scan = data['scan']
    sectors = get_sectors(scan)
    if sectors['ON']['min_m'] is None:
        raise RuntimeError('On LiDAR gecersiz')
    p = data['odom'].pose.pose
    return {
        'frame': data['frame'],
        'front_m': float(sectors['ON']['min_m']),
        'sectors': sectors,
        'laser': {'range_max_m': float(scan.range_max)},
        'odom': {'x': float(p.position.x), 'y': float(p.position.y), 'yaw_rad': yaw_of(p.orientation)},
        'receive_skew_ms': 1000 * (max(stamps[k] for k in ('scan', 'odom', 'frame')) - min(stamps[k] for k in ('scan', 'odom', 'frame'))),
    }


class VisualDetector:
    def __init__(self, weights=None):
        self.model = None
        self.type = 'RENK_ADAYI'
        if weights:
            path = Path(weights).expanduser()
            if not path.is_file():
                raise FileNotFoundError('Yerel insan dedektor agirligi yok: ' + str(path))
            from ultralytics import YOLO
            self.model = YOLO(str(path))
            self.type = 'YOLO_INSAN_ADAYI'

    def detect(self, frame):
        if self.model is not None:
            result = self.model.predict(source=frame, classes=[0], conf=0.55, verbose=False, imgsz=320, device='cpu')[0]
            confs = [float(b.conf.item()) for b in result.boxes]
            return (len(confs) > 0), {'type': self.type, 'confidence': max(confs, default=0.0), 'boxes': len(confs)}
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, (5, 100, 85), (26, 255, 255))
        blue = cv2.inRange(hsv, (91, 90, 50), (132, 255, 255))
        h, w = frame.shape[:2]
        o_pixels = int(cv2.countNonZero(orange))
        b_pixels = int(cv2.countNonZero(blue))
        candidate = o_pixels > h * w * 0.005 and b_pixels > h * w * 0.005
        return candidate, {'type': self.type, 'orange_fraction': round(o_pixels / (h * w), 5), 'blue_fraction': round(b_pixels / (h * w), 5), 'not_human_recognition': True}


def stop_recovery_geometry(snapshot, prediction, graph_ok):
    from rescue_vla_v5_gorev_kontrolcusu_sim_pilot_v3 import evaluate_snapshot

    gate = evaluate_snapshot(
        snapshot,
        prediction,
        'kesif',
        {'ready_graph_only': graph_ok},
        sync_basis='header'
    )

    if not graph_ok:
        return None, gate

    if prediction['intent_stop'] > 0.05:
        return None, gate

    if gate['gate_reason'] != 'VLA_DUR_KARARI':
        return None, gate

    if gate['min_forward_3sectors_m'] is None:
        return None, gate

    if gate['min_forward_3sectors_m'] >= 1.80:
        return None, gate

    sectors = snapshot['sectors']

    left = min(
        float(sectors[k]['min_m'])
        for k in ('SOL_ON', 'SOL', 'SOL_ARKA')
    )

    right = min(
        float(sectors[k]['min_m'])
        for k in ('SAG_ON', 'SAG', 'SAG_ARKA')
    )

    gate['recovery_left_m'] = left
    gate['recovery_right_m'] = right

    if max(left, right) < 1.80:
        return None, gate

    return ('SOLA' if left >= right else 'SAGA'), gate


def wait_synced_stop_recovery(
    node, policy, pose, previous_frame, mission_deadline
):
    from itertools import product
    from rescue_vla_v5_gorev_kontrolcusu_sim_pilot_v3 import MAX_SENSOR_SKEW_MS

    started = time.monotonic()
    sim_start = node.get_clock().now().nanoseconds
    deadline = min(started + 12.0, mission_deadline)

    max_age = 0.65
    keys = ('frame', 'scan', 'odom')

    tested = set()
    attempts = 0
    best_skew = None

    gate = {
        'gate_reason': 'HEADER_SYNC_TIMEOUT',
        'motion_allowed': False
    }

    def stationary():
        current = node.pose()
        data, stamps = node.snapshot()

        if not all(
            k in stamps and
            0 <= time.monotonic() - stamps[k] <= max_age
            for k in keys
        ):
            return False

        velocity = data['odom'].twist.twist

        speeds = (
            float(velocity.linear.x),
            float(velocity.linear.y),
            float(velocity.angular.z)
        )

        return (
            all(math.isfinite(v) for v in speeds)
            and math.hypot(speeds[0], speeds[1]) <= 0.02
            and abs(speeds[2]) <= 0.03
            and math.hypot(
                current[0] - pose[0],
                current[1] - pose[1]
            ) <= 0.03
            and abs(
                angle_of(current[2] - pose[2])
            ) <= math.radians(3)
        )

    def fresh(group):
        wall_now = time.monotonic()
        sim_now = node.get_clock().now().nanoseconds

        return (
            sim_now >= sim_start > 0
            and all(
                0 <= wall_now - item[1] <= max_age
                and 0 <= (sim_now - item[0]) / 1e9 <= max_age
                for item in group
            )
        )

    def spread(group):
        times = [item[0] for item in group]
        return (max(times) - min(times)) / 1e6

    while time.monotonic() < deadline:

        if not node.ready() or not node.graph_ok():
            gate['gate_reason'] = 'SENSOR_VEYA_WATCHDOG_KAYBI'
            return None, gate

        buffers = node.sensor_buffers()
        now = time.monotonic()

        for key in keys:
            buffers[key] = [
                item for item in buffers[key]
                if item[0] >= sim_start > 0
                and item[1] > started
                and 0 <= now - item[1] <= max_age
                and (
                    key != 'frame'
                    or item[1] > previous_frame
                )
            ]

        if not all(buffers.values()):
            time.sleep(0.02)
            continue

        matches = []

        for group in product(
            buffers['frame'],
            buffers['scan'],
            buffers['odom']
        ):
            if not fresh(group):
                continue

            skew = spread(group)

            best_skew = (
                skew if best_skew is None
                else min(best_skew, skew)
            )

            identity = tuple(item[1] for item in group)

            if skew <= MAX_SENSOR_SKEW_MS and identity not in tested:
                matches.append(group)

        if not matches:
            time.sleep(0.02)
            continue

        group = max(
            matches,
            key=lambda g: (
                min(item[0] for item in g),
                -spread(g)
            )
        )

        tested.add(tuple(item[1] for item in group))
        attempts += 1

        if not stationary():
            time.sleep(0.02)
            continue

        matched_data, matched_stamps = node.snapshot()

        for key, item in zip(keys, group):
            matched_data[key] = item[2]
            matched_stamps[key] = item[1]

        snapshot = vla_snapshot(
            matched_data,
            matched_stamps
        )

        snapshot['header_skew_ms'] = spread(group)

        prediction = policy.predict(snapshot, 'kesif')

        if (
            not node.ready()
            or not node.graph_ok()
        ):
            gate['gate_reason'] = 'SYNC_SONRASI_GUVENLIK_KAYBI'
            return None, gate

        if not fresh(group) or not stationary():
            continue

        if (
            prediction['action'] != 'DUR'
            or prediction['intent_explore'] < 0.95
            or prediction['intent_stop'] > 0.05
        ):
            gate['gate_reason'] = 'SYNC_SONRASI_VLA_KARARI_DEGISTI'
            gate['prediction'] = prediction
            return None, gate

        direction, gate = stop_recovery_geometry(
            snapshot,
            prediction,
            node.ready() and node.graph_ok()
        )

        if not fresh(group) or not stationary():
            continue

        if time.monotonic() >= mission_deadline:
            gate['gate_reason'] = 'TOPLAM_SURE_SINIRI'
            return None, gate

        gate['header_skew_ms'] = round(
            snapshot['header_skew_ms'], 3
        )
        gate['arrival_skew_ms'] = round(
            snapshot['receive_skew_ms'], 3
        )
        gate['sync_attempts'] = attempts
        gate['prediction'] = prediction
        gate['sync_method'] = 'CALLBACK_HEADER_BUFFER_V1'

        print(
            'SENSOR_HEADER_SYNC_PASS:',
            gate['header_skew_ms'],
            'ms | arrival:',
            gate['arrival_skew_ms'],
            'ms',
            flush=True
        )

        return direction, gate

    gate['sync_attempts'] = attempts
    gate['best_header_skew_ms'] = best_skew

    print(
        'SENSOR_HEADER_SYNC_FAIL:',
        json.dumps(gate, ensure_ascii=False),
        flush=True
    )

    return None, gate


def backtrack_point_clear(msg, x, y, radius):
    info = msg.info
    resolution = float(info.resolution)

    if resolution <= 0:
        return False

    origin = info.origin.position
    yaw = yaw_of(info.origin.orientation)

    dx = x - origin.x
    dy = y - origin.y

    gx = (math.cos(yaw) * dx + math.sin(yaw) * dy) / resolution
    gy = (-math.sin(yaw) * dx + math.cos(yaw) * dy) / resolution

    cells = radius / resolution + math.sqrt(2) / 2

    width = int(info.width)
    height = int(info.height)

    for r in range(math.floor(gy - cells), math.ceil(gy + cells) + 1):
        for c in range(math.floor(gx - cells), math.ceil(gx + cells) + 1):

            if math.hypot(c + 0.5 - gx, r + 0.5 - gy) > cells:
                continue

            if not (0 <= r < height and 0 <= c < width):
                return False

            if msg.data[r * width + c] != 0:
                return False

    return True


def backtrack_candidates(msg, pose, history, used, radius):
    candidates = []
    seen = set()

    for record in reversed(history):

        if record.get('status') != 'SUCCESS':
            continue

        previous = record.get('final_pose')

        if not previous or len(previous) != 3:
            continue

        x, y, yaw = map(float, previous)

        if not all(math.isfinite(v) for v in (x, y, yaw)):
            continue

        key = (round(x, 1), round(y, 1))
        distance = math.hypot(x - pose[0], y - pose[1])

        if key in used or key in seen:
            continue

        if not 0.8 <= distance <= 10.0:
            continue

        if not backtrack_point_clear(msg, x, y, radius):
            continue

        goal = dict(record.get('goal', {}))

        goal.update({
            'x': x,
            'y': y,
            'yaw': yaw,
            'unknown_gain': 0.0,
            'visual_gain': 0.0,
            'backtrack': True
        })

        seen.add(key)
        candidates.append(goal)

    return candidates[:5]


def costmap_recovery_candidates(node, used, radius=0.85):
    from collections import deque
    from nav2_msgs.srv import GetCostmap

    if not node.ready() or not node.graph_ok():
        return []

    client = node.create_client(
        GetCostmap,
        '/global_costmap/get_costmap'
    )

    try:
        if not client.wait_for_service(timeout_sec=5.0):
            print('COSTMAP_SERVIS_YOK', flush=True)
            return []

        future = client.call_async(GetCostmap.Request())

        if not await_future(future, 8.0):
            print('COSTMAP_ZAMAN_ASIMI', flush=True)
            return []

        response = future.result()

        if response is None:
            return []

        cm = response.map

    finally:
        node.destroy_client(client)

    if cm.header.frame_id != 'map':
        return []

    if not node.ready() or not node.graph_ok():
        return []

    pose = node.pose()
    px, py = pose[:2]

    w = int(cm.metadata.size_x)
    h = int(cm.metadata.size_y)
    res = float(cm.metadata.resolution)

    origin = cm.metadata.origin.position
    origin_yaw = yaw_of(cm.metadata.origin.orientation)

    ox, oy = origin.x, origin.y
    grid = cm.data

    if res <= 0 or w <= 0 or h <= 0 or len(grid) != w * h:
        return []

    if abs(origin_yaw) > 0.001:
        print('COSTMAP_ORIGIN_ROTASYON_DESTEKLENMIYOR', flush=True)
        return []

    def cell(x, y):
        return (
            math.floor((x - ox) / res),
            math.floor((y - oy) / res)
        )

    def cost(c, r):
        if not (0 <= c < w and 0 <= r < h):
            return 255
        return int(grid[r * w + c])

    def world(c, r):
        return (
            ox + (c + 0.5) * res,
            oy + (r + 0.5) * res
        )

    sc, sr = cell(px, py)

    if cost(sc, sr) >= 253:
        print('COSTMAP_BASLANGIC_GECERSIZ', flush=True)
        return []

    queue = deque([(sc, sr)])
    visited = {(sc, sr)}

    while queue:
        c, r = queue.popleft()

        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            q = (c + dc, r + dr)

            if q in visited or cost(*q) >= 253:
                continue

            visited.add(q)
            queue.append(q)

    print(
        'COSTMAP_ERISILEBILIR_HUCRE:',
        len(visited),
        flush=True
    )

    radius = radius + 0.30
    n = math.ceil(radius / res + 1)

    offsets = [
        (dc, dr)
        for dr in range(-n, n + 1)
        for dc in range(-n, n + 1)
        if math.hypot(dc, dr) * res <= radius + res
    ]

    def clearance_ok(c, r):
        return all(
            cost(c + dc, r + dr) < 254
            for dc, dr in offsets
        )

    sectors = {}

    for c, r in visited:
        x, y = world(c, r)
        distance = math.hypot(x - px, y - py)

        if not 0.8 <= distance <= 3.0:
            continue

        if any(
            math.hypot(x - ux, y - uy) < 0.40
            for ux, uy in used
        ):
            continue

        if not clearance_ok(c, r):
            continue

        yaw = math.atan2(y - py, x - px)
        sector = int((yaw + math.pi) / (math.pi / 4)) % 8

        score = cost(c, r) + 10 * abs(distance - 1.5)

        candidate = {
            'x': float(x),
            'y': float(y),
            'yaw': float(yaw),
            'unknown_gain': 0.0,
            'visual_gain': 0.0,
            'costmap_recovery': True,
            'costmap_cost': cost(c, r),
            'recovery_distance_m': round(distance, 3)
        }

        if sector not in sectors or score < sectors[sector][0]:
            sectors[sector] = (score, candidate)

    candidates = [
        pair[1]
        for pair in sorted(
            sectors.values(),
            key=lambda pair: pair[0]
        )
    ]

    print(
        'COSTMAP_RECOVERY_ADAY:',
        len(candidates),
        flush=True
    )

    return candidates


def main():
    import os
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute-sim', action='store_true')
    parser.add_argument('--max-goals', type=int, default=12)
    parser.add_argument('--max-minutes', type=float, default=12.0)
    parser.add_argument('--goal-seconds', type=float, default=100.0)
    parser.add_argument('--safe-radius', type=float, default=0.85)
    parser.add_argument('--camera-fov-deg', type=float, default=70.0)
    parser.add_argument('--person-weights', default=None)
    parser.add_argument('--no-vla', action='store_true')
    parser.add_argument('--output', default=None)
    args = parser.parse_args()
    if not 1 <= args.max_goals <= 60 or not 1 <= args.max_minutes <= 60 or not 30 <= args.goal_seconds <= 240 or not 0.75 <= args.safe_radius <= 1.2:
        parser.error('Gorev sinirlari gecersiz')
    when = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = Path(args.output) if args.output else ROOT / 'runs' / 'rescue_vla_nav2' / 'search' / when
    output.mkdir(parents=True, exist_ok=True)
    report = {'schema': 'rescue_vla_nav2_visual_viewpoints_v1', 'created_utc': when, 'execute_sim': args.execute_sim,
              'vla_experimental': not args.no_vla, 'victim_confirmed': False, 'victim_detector': 'none',
              'world_ground_truth_used_for_navigation': False, 'robot_speed_control': os.getenv('RESCUE_CONTROLLER_REPORT', 'NAV2_MPPI_COLLISION_MONITOR_WATCHDOG'),
              'camera_visual_coverage_approximate': True, 'camera_viewpoints_enabled': True,
              'goals': [], 'termination': 'BASLAMADI'}
    node = None
    executor = None
    spin_thread = None
    active_goal = None
    start = time.monotonic()
    try:
        rclpy.init()
        node = SearchNode()

        thermal_priority = None

        if (
            args.execute_sim
            and os.getenv('RESCUE_THERMAL_PRIORITY') == '1'
        ):
            from rescue_final_integration.thermal_priority import ThermalPriority
            if os.getenv('RESCUE_THERMAL_V11') == '1':
                from rescue_final_integration.thermal_priority_v11 import ThermalPriorityV11
                thermal_priority = ThermalPriorityV11(node)
            else:
                thermal_priority = ThermalPriority(node)

        observer = None
        if (
            args.execute_sim
            and __import__('os').environ.get(
                'RESCUE_ACTIVE_OBSERVE'
            ) == '1'
        ):
            from rescue_final_integration.active_observer import ActiveObserver
            observer = ActiveObserver(node)
            report['active_observations'] = []
            print('ACTIVE_OBSERVER_V1: AKTIF', flush=True)
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spin_thread = threading.Thread(target=executor.spin, daemon=True)
        spin_thread.start()
        planner = FrontierPlanner(args.safe_radius, args.camera_fov_deg)
        detector = VisualDetector(args.person_weights)
        report['victim_detector'] = detector.type
        policy = None
        if not args.no_vla:
            sys.path.insert(0, str(ROOT))
            from rescue_vla_v5_gorev_kontrolcusu_sim_pilot_v3 import ReadOnlyV5
            policy = ReadOnlyV5()
            report['vla_checkpoint_sha256'] = policy.checkpoint_sha256
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and not node.ready():
            time.sleep(0.2)
        if not node.ready():
            raise RuntimeError('Harita, kamera, LiDAR veya odometri taze degil')
        if args.execute_sim and not node.graph_ok():
            raise RuntimeError('Nav2 CollisionMonitor -> Watchdog baglantisi uygun degil')
        if args.execute_sim and (not node.nav.wait_for_server(timeout_sec=4.0) or not node.plan.wait_for_server(timeout_sec=4.0)):
            raise RuntimeError('Nav2 NavigateToPose / ComputePathToPose aktif degil')
        print('=== RESCUE OTONOM ARAMA / VLA + NAV2 ===', flush=True)
        print('Mod:', 'EXECUTE_SIM' if args.execute_sim else 'GOZLEM_VE_PLAN', '| VLA:', 'KONTROLLU' if policy else 'KAPALI', '| algilama:', detector.type, flush=True)
        if os.getenv('RESCUE_AERIAL_GUIDE'):
            from rescue_final_integration.aerial_guide import AerialGuide
            data0, _ = node.snapshot()
            planner.aerial_guide = AerialGuide(os.environ['RESCUE_AERIAL_GUIDE'], node.pose(), data0['odom'], node.get_clock().now().nanoseconds)
            report['aerial_prior'] = planner.aerial_guide.meta
            report['aerial_initial_map_targets'] = [p.tolist() for p in planner.aerial_guide.targets]
        last_img_stamp = 0.0
        candidate_count = 0
        missing_goals = 0
        recovery_attempts = 0
        recovery_total = 0
        recovery_requested = False
        recovery_frame_after = None
        report['recovery_version'] = 'INVESTIGATION_PROGRESS_V1'
        report['recoveries'] = []
        backtrack_used = set()
        costmap_used = set()
        backtrack_history = []
        resume_backtrack = False

        import os

        history_file = os.environ.get('RESCUE_RECOVERY_HISTORY')

        if history_file and args.execute_sim:
            old_report = json.loads(Path(history_file).read_text())
            old_goals = old_report.get('goals', [])

            last_pose = (
                old_goals[-1].get('final_pose')
                if old_goals else None
            )

            current_pose = node.pose()

            if (
                old_report.get('termination') == 'RECOVERY_LIMITI_GUVENLI_DUR'
                and last_pose
                and math.hypot(
                    last_pose[0] - current_pose[0],
                    last_pose[1] - current_pose[1]
                ) <= 0.35
                and abs(angle_of(
                    last_pose[2] - current_pose[2]
                )) <= math.radians(15)
            ):
                backtrack_history = old_goals
                recovery_requested = True
                resume_backtrack = True

                for record in old_goals:
                    goal = record.get('goal', {})

                    if 'x' not in goal or 'y' not in goal:
                        continue

                    point = (goal['x'], goal['y'])

                    if record.get('status') == 'SUCCESS':
                        planner.visited_goals.append(point)
                    else:
                        planner.blacklist.append(point)

                print('BACKTRACK_GECMIS_YUKLENDI', flush=True)

            else:
                report['termination'] = 'BACKTRACK_GECMIS_KONUM_UYUSMAZLIGI'
                raise RuntimeError('Onceki gorev konumu dogrulanamadi')
        while len(report['goals']) < args.max_goals and time.monotonic() - start < args.max_minutes * 60:
            data, stamps = node.snapshot()
            recovery_mode = False
            dur_recovery = False
            dur_direction = None

            if recovery_frame_after is not None:
                fresh_deadline = time.monotonic() + 3.0

                while stamps['frame'] <= recovery_frame_after:
                    if time.monotonic() >= fresh_deadline:
                        break
                    if not node.ready() or not node.graph_ok():
                        break
                    time.sleep(0.15)
                    data, stamps = node.snapshot()

                if stamps['frame'] <= recovery_frame_after:
                    report['termination'] = 'RECOVERY_YENI_KAMERA_YOK'
                    break

                recovery_frame_after = None

            if not node.ready():
                report['termination'] = 'SENSOR_HARITA_ESKI_GUVENLI_DUR'
                break
            if args.execute_sim and not node.graph_ok():
                report['termination'] = 'WATCHDOG_KOPRU_KESILDI_GUVENLI_DUR'
                break
            pose = node.pose()
            planner.camera_observe(data['map'], pose)
            prediction = None
            direction = 'ILERI'
            if policy:
                snapshot = vla_snapshot(data, stamps)
                prediction = policy.predict(snapshot, 'kesif')
                print('VLA:', prediction['action'], 'guven:', round(prediction['confidence'], 3), 'kesif:', round(prediction['intent_explore'], 3), flush=True)
                if prediction['action'] == 'DUR' and args.execute_sim:

                    print('VLA_STATE: OBSERVE', flush=True)

                    observations = []
                    observe_pose = tuple(pose)
                    observe_ok = True

                    for observe_index in range(3):
                        previous_stamp = stamps['frame']
                        observe_deadline = time.monotonic() + 3.0
                        fresh = False

                        while time.monotonic() < observe_deadline:
                            time.sleep(0.15)

                            if not node.ready() or not node.graph_ok():
                                break

                            data, stamps = node.snapshot()

                            if stamps['frame'] > previous_stamp:
                                fresh = True
                                break

                        if not fresh:
                            observe_ok = False
                            break

                        observed_pose = node.pose()

                        if (
                            math.hypot(
                                observed_pose[0] - observe_pose[0],
                                observed_pose[1] - observe_pose[1]
                            ) > 0.03
                            or abs(
                                angle_of(observed_pose[2] - observe_pose[2])
                            ) > math.radians(3)
                        ):
                            observe_ok = False
                            break

                        snapshot = vla_snapshot(data, stamps)
                        prediction = policy.predict(snapshot, 'kesif')

                        observations.append(prediction)

                        print(
                            'VLA_OBSERVE:',
                            observe_index + 1,
                            prediction['action'],
                            round(prediction['confidence'], 3),
                            flush=True
                        )

                    report.setdefault(
                        'vla_observations', []
                    ).append(observations)

                    if not observe_ok or len(observations) != 3:
                        report['termination'] = 'OBSERVE_SENSOR_GUVENLI_DUR'
                        break

                    stable_motion = (
                        observations[-1]['action'] != 'DUR'
                        and observations[-1]['action'] == observations[-2]['action']
                        and all(
                            q['confidence'] >= 0.70
                            and q['intent_explore'] >= 0.95
                            and q['intent_stop'] <= 0.05
                            for q in observations[-2:]
                        )
                    )

                    persistent_stop = all(
                        q['action'] == 'DUR'
                        and q['intent_explore'] >= 0.95
                        and q['intent_stop'] <= 0.05
                        for q in observations
                    )

                    if stable_motion:
                        print('VLA_STATE: EXPLORE', flush=True)

                    elif persistent_stop:
                        dur_direction, gate = wait_synced_stop_recovery(
                            node,
                            policy,
                            pose,
                            stamps['frame'],
                            start + args.max_minutes * 60
                        )

                        data, stamps = node.snapshot()
                        pose = node.pose()

                        report.setdefault(
                            'dur_recovery_gates', []
                        ).append(gate)

                        print(
                            'DUR_RECOVERY_GATE:',
                            json.dumps(gate, ensure_ascii=False),
                            flush=True
                        )

                        if dur_direction is None:

                            if (
                                args.execute_sim
                                and os.getenv('RESCUE_MICRO_RECOVERY') == '1'
                                and os.getenv('RESCUE_SIM_BACKUP') == '1'
                                and (
                                    gate.get('gate_reason') == 'DAIRESEL_BOSLUK_YETERSIZ'
                                    or (
                                        gate.get('gate_reason') == 'VLA_DUR_KARARI'
                                        and 0 < gate.get('min_forward_3sectors_m', 0) < 1.8
                                        and 0 < gate.get('recovery_left_m', 0) < 1.8
                                        and 0 < gate.get('recovery_right_m', 0) < 1.8
                                    )
                                )
                                and gate.get('prediction', {}).get('action') == 'DUR'
                                and gate.get('prediction', {}).get('intent_explore', 0) >= 0.95
                                and gate.get('prediction', {}).get('intent_stop', 1) <= 0.05
                                and (
                                    not report.get('micro_recoveries')
                                    or (
                                        report['micro_recoveries'][-1]['success']
                                        and gate.get('min_all_sectors_m', 0)
                                        >= report['micro_recoveries'][-1]['gate'].get('min_all_sectors_m', 0) + 0.05
                                    )
                                )
                                and prediction['intent_explore'] >= 0.95
                                and prediction['intent_stop'] <= 0.05
                                and len(report.get('micro_recoveries', [])) < 3
                                and time.monotonic()-start < args.max_minutes*60-40
                            ):
                                from rescue_final_integration.backup_recovery import backup_recovery

                                ok = backup_recovery(node, observer)

                                report.setdefault(
                                    'micro_recoveries', []
                                ).append({
                                    'success': ok,
                                    'gate': gate
                                })

                                if ok:
                                    _, new_stamps = node.snapshot()
                                    recovery_frame_after = new_stamps['frame']

                                    print(
                                        'BACKUP_RECOVERY: VLA_YENIDEN_DEGERLENDIR',
                                        flush=True
                                    )
                                    continue

                            report['termination'] = 'DUR_RECOVERY_GUVENLI_ALTERNATIF_YOK'
                            break

                        dur_recovery = True

                        print(
                            'VLA_STATE: GEOMETRIC_RECOVERY',
                            '| yon:', dur_direction,
                            flush=True
                        )

                    else:
                        report['termination'] = 'VLA_OBSERVE_BELIRSIZ_GUVENLI_DUR'
                        break

                    pose = node.pose()
                    planner.camera_observe(data['map'], pose)

                if (
                    not node.ready()
                    or (args.execute_sim and not node.graph_ok())
                    or (prediction['action'] == 'DUR' and not dur_recovery)
                    or prediction['intent_stop'] > 0.05
                    or not math.isfinite(prediction['intent_explore'])
                    or not math.isfinite(prediction['confidence'])
                    or prediction['intent_explore'] < 0.95
                ):
                    report['termination'] = 'VLA_DUR_VEYA_SENSOR_GUVENLI_DUR'
                    break

                if (
                    prediction['confidence'] < 0.70
                    or recovery_requested
                    or dur_recovery
                ):

                    if (
                        not args.execute_sim
                        or recovery_attempts >= 3
                        or recovery_total >= 12
                    ):
                        report['termination'] = 'RECOVERY_LIMITI_GUVENLI_DUR'
                        break

                    recovery_mode = True
                    recovery_requested = True
                    recovery_attempts += 1
                    recovery_total += 1

                    direction = (
                        dur_direction if dur_recovery
                        else prediction['action']
                    )

                    report['recoveries'].append({
                        'attempt': recovery_attempts,
                        'total': recovery_total,
                        'confidence': prediction['confidence'],
                        'vla_action': prediction['action'],
                        'pose': [float(v) for v in pose]
                    })

                    print(
                        'VLA_RECOVERY:',
                        recovery_attempts,
                        '/3 | toplam:', recovery_total,
                        '| alternatif gozlem noktasi aranacak',
                        flush=True
                    )

                else:
                    direction = prediction['action']

            if (
                args.execute_sim
                and os.getenv('RESCUE_PANORAMA') == '1'
                and not recovery_mode
                and not dur_recovery
                and active_goal is None
                and observer is not None
                and prediction is not None
                and prediction.get('action') != 'DUR'
                and prediction.get('intent_explore',0) >= 0.95
                and prediction.get('intent_stop',1) <= 0.05
                and prediction.get('confidence',0) >= 0.70
            ):
                panoramas = report.setdefault('panoramas', [])

                if (
                    len(panoramas) < 4
                    and time.monotonic()-start < args.max_minutes*60-60
                    and all(
                        math.hypot(
                            pose[0]-r['anchor'][0],
                            pose[1]-r['anchor'][1]
                        ) >= 3.0
                        for r in panoramas
                    )
                ):
                    from rescue_final_integration.panorama_scanner import scan_and_observe

                    print('VLA_STATE: PANORAMA_SCAN', flush=True)

                    panorama = scan_and_observe(
                        node,
                        observer,
                        planner,
                        start+args.max_minutes*60
                    )

                    panorama['anchor'] = list(pose)
                    panoramas.append(panorama)

                    if panorama['status'] == 'FATAL':
                        report['termination'] = 'PANORAMA_GUVENLI_DUR'
                        break

                    if panorama['status'] == 'CONFIRMED':
                        report['human_candidate_by_camera'] = True
                        report['termination'] = 'GORSEL_ADAY_INCELEME_GEREKIYOR'
                        break

                    _, new_stamps = node.snapshot()
                    recovery_frame_after = new_stamps['frame']

                    # Yeni kamera goruntusu ile VLA
                    # kararini tekrar uret.
                    continue

            candidates = planner.choose(data['map'], pose, direction)

            # RESCUE_DEMO_VLA_PLANNER
            if (
                os.getenv('RESCUE_DEMO') == '1'
                and args.execute_sim
                and not recovery_mode
                and not dur_recovery
                and prediction is not None
                and prediction.get('action') in ('ILERI','SOLA','SAGA')
                and prediction.get('confidence',0) >= 0.70
                and prediction.get('intent_explore',0) >= 0.95
                and prediction.get('intent_stop',1) <= 0.05
                and node.ready()
                and node.graph_ok()
            ):
                from rescue_final_integration.demo_vla_planner import demo_candidates

                local_goals = demo_candidates(
                    planner,
                    data['map'],
                    pose,
                    prediction['action']
                )

                print(
                    'DEMO_VLA_GOALS:',
                    prediction['action'],
                    len(local_goals),
                    flush=True
                )

                candidates = local_goals + candidates


            if recovery_mode:
                nearby = []

                for goal in candidates:
                    distance = math.hypot(
                        goal['x'] - pose[0],
                        goal['y'] - pose[1]
                    )

                    heading_change = abs(
                        angle_of(goal['yaw'] - pose[2])
                    )

                    if (
                        0.80 <= distance <= 4.0
                        and (
                            heading_change >= math.radians(30)
                            or distance >= 1.0
                        )
                    ):
                        nearby.append(goal)

                if dur_recovery:
                    alternatives = []

                    for goal in nearby:
                        bearing = angle_of(
                            math.atan2(
                                goal['y'] - pose[1],
                                goal['x'] - pose[0]
                            ) - pose[2]
                        )

                        camera_change = abs(
                            angle_of(goal['yaw'] - pose[2])
                        )

                        correct_side = (
                            bearing > 0 if dur_direction == 'SOLA'
                            else bearing < 0
                        )

                        if (
                            correct_side
                            and abs(bearing) >= math.radians(60)
                            and camera_change >= math.radians(60)
                        ):
                            alternatives.append(goal)

                    nearby = alternatives

                # Preserve coverage ranking; DUR side constraints above still apply.
                candidates = nearby

                print(
                    'RECOVERY_ADAY_SAYISI:',
                    len(candidates),
                    flush=True
                )
            report.setdefault('planner_diagnostics', []).append(planner.last_stats)
            print('HARITA_TESHIS:', json.dumps(planner.last_stats, ensure_ascii=False), flush=True)
            if recovery_mode and not dur_recovery:
                if not candidates or resume_backtrack:

                    candidates = backtrack_candidates(
                        data['map'],
                        pose,
                        backtrack_history + report['goals'],
                        backtrack_used,
                        max(0.85, args.safe_radius)
                    )

                    resume_backtrack = False

                    print(
                        'BACKTRACK_ADAY_SAYISI:',
                        len(candidates),
                        flush=True
                    )

                    if not candidates:
                        print(
                            'BACKTRACK_YOK_COSTMAP_DENENECEK',
                            flush=True
                        )

            nearby_allowed = (
                args.execute_sim
                and not dur_recovery
                and os.getenv('RESCUE_NEARBY_FALLBACK') == '1'
                and prediction is not None
                and prediction.get('action') != 'DUR'
                and prediction.get('intent_explore',0) >= 0.95
                and prediction.get('intent_stop',1) <= 0.05
                and prediction.get('confidence',0) >= 0.70
            )

            # THERMAL_GUIDED_SEARCH_V11
            if (
                os.getenv('RESCUE_THERMAL_V11') == '1'
                and thermal_priority is not None
                and observer is not None
                and prediction is not None
                and prediction.get('intent_explore', 0) >= 0.95
                and prediction.get('intent_stop', 1) <= 0.05
                and (nearby_allowed or dur_recovery or (recovery_mode and prediction.get('action') != 'DUR'))
                and active_goal is None
                and node.ready()
                and node.graph_ok()
                and time.monotonic()-start < args.max_minutes*60-30
            ):
                thermal_hint = thermal_priority.latest()

                if thermal_hint is not None:

                    stop_deadline = time.monotonic()+3.0

                    while (
                        not observer.stationary()
                        and node.ready()
                        and node.graph_ok()
                        and time.monotonic() < stop_deadline
                    ):
                        time.sleep(0.1)

                    if (
                        observer.stationary()
                        and node.ready()
                        and node.graph_ok()
                    ):
                        alternatives = costmap_recovery_candidates(
                            node,
                            thermal_priority.used,
                            max(0.85,args.safe_radius)
                        )

                        thermal_goals = thermal_priority.prioritize(
                            alternatives + candidates,
                            node.pose(),
                            thermal_hint,
                            dur_recovery,
                            dur_direction if dur_recovery else None
                        )

                        print(
                            'V11_GOZLEM_NOKTALARI:',
                            len(thermal_goals),
                            flush=True
                        )

                        candidates = thermal_goals[:4] + candidates

            if not candidates and not (
                args.execute_sim and recovery_mode and not dur_recovery
            ) and not nearby_allowed:
                if dur_recovery:
                    report['termination'] = 'DUR_RECOVERY_GUVENLI_HEDEF_YOK'
                    break

                if recovery_mode:
                    print('RECOVERY_GUVENLI_NOKTA_YOK', flush=True)
                    continue

                missing_goals += 1
                report['termination'] = 'ULASILABILIR_KESIF_VEYA_GORUS_NOKTASI_YOK'
                report['last_planner_reason'] = planner.last_stats.get('reason')
                print('Hedef yok:', planner.last_stats, flush=True)
                break
            choice = None
            last_path_result = 'PLAN_KONTROL_EDILMEDI'

            node._v9_route_checks = []
            v9_blacklist_mark = len(planner.blacklist)
            v9_costmap_used = set(costmap_used)
            if (
                thermal_priority is not None
                and os.getenv('RESCUE_THERMAL_V11') != '1'
                and nearby_allowed
                and observer is not None
                and observer.stationary()
                and node.ready()
                and node.graph_ok()
            ):
                thermal_candidate = thermal_priority.latest()

                if thermal_candidate is not None:

                    print(
                        'THERMAL_PRIORITY_ADAY:',
                        json.dumps(thermal_candidate),
                        flush=True
                    )

                    thermal_alternatives = costmap_recovery_candidates(
                        node,
                        thermal_priority.used,
                        max(0.85,args.safe_radius)
                    )

                    thermal_alternatives = thermal_priority.prioritize(
                        thermal_alternatives,
                        pose,
                        thermal_candidate
                    )

                    print(
                        'THERMAL_GOZLEM_NOKTALARI:',
                        len(thermal_alternatives),
                        flush=True
                    )

                    for goal in thermal_alternatives[:4]:

                        if (
                            not node.ready()
                            or not node.graph_ok()
                            or not observer.stationary()
                            or time.monotonic()-start >= args.max_minutes*60
                        ):
                            break

                        thermal_priority.used.add(
                            (goal['x'],goal['y'])
                        )

                        ok, last_path_result = preflight_path(
                            node,goal
                        )

                        latest = thermal_priority.latest()

                        if (
                            ok
                            and latest is not None
                            and latest['track_id'] == thermal_candidate['track_id']
                            and abs(latest['bearing']-thermal_candidate['bearing']) < math.radians(5)
                            and observer.stationary()
                        ):
                            choice = goal

                            print(
                                'THERMAL_GOZLEM_HEDEFI:',
                                json.dumps(goal),
                                flush=True
                            )

                            break

            for goal in ([] if choice is not None else candidates[:12]):

                if goal.get('backtrack'):
                    backtrack_used.add((
                        round(goal['x'], 1),
                        round(goal['y'], 1)
                    ))

                    print(
                        'BACKTRACK_ROTA_KONTROLU:',
                        goal['x'],
                        goal['y'],
                        flush=True
                    )

                if not args.execute_sim:
                    choice = goal
                    break
                ok, last_path_result = preflight_path(node, goal)
                if ok:
                    choice = goal
                    break
                planner.blacklist.append((goal['x'], goal['y']))
            if (
                choice is None
                and args.execute_sim
                and (recovery_mode or nearby_allowed)
                and not dur_recovery
            ):
                print(
                    'VLA_STATE: COSTMAP_RECOVERY',
                    flush=True
                )

                alternatives = costmap_recovery_candidates(
                    node,
                    costmap_used,
                    max(0.85, args.safe_radius)
                )

                if planner.aerial_guide is not None:
                    alternatives.sort(key=lambda g: float(planner.aerial_guide.cost(g['x'],g['y'])))
                for goal in alternatives:

                    if (
                        not node.ready()
                        or not node.graph_ok()
                        or time.monotonic() - start >= args.max_minutes * 60
                    ):
                        break

                    costmap_used.add((goal['x'], goal['y']))

                    if nearby_allowed:
                        goal = dict(goal)
                        goal['strict_known_route'] = True
                        goal['max_route_length_m'] = 3.5

                        goal['allow_recovery_escape_v10'] = bool(
                            not dur_recovery
                            and observer is not None
                            and observer.stationary()
                            and node.ready()
                            and node.graph_ok()
                        )

                    print(
                        'COSTMAP_ESCAPE_V12_GATE:',
                        {
                            'nearby_allowed': bool(nearby_allowed),
                            'recovery_mode': bool(recovery_mode),
                            'dur_recovery': bool(dur_recovery),
                            'escape_allowed': goal.get(
                                'allow_recovery_escape_v10', False
                            )
                        },
                        flush=True
                    )

                    ok, last_path_result = preflight_path(
                        node, goal
                    )

                    report.setdefault(
                        'costmap_recovery_checks', []
                    ).append({
                        'goal': goal,
                        'accepted': ok,
                        'reason': last_path_result
                    })

                    if ok:
                        choice = goal

                        print(
                            'COSTMAP_RECOVERY_ROTA_HAZIR:',
                            goal['x'],
                            goal['y'],
                            flush=True
                        )

                        break

                    planner.blacklist.append(
                        (goal['x'], goal['y'])
                    )

            if (
                choice is None
                and nearby_allowed
                and os.getenv('RESCUE_START_LOCK_RECOVERY') == '1'
                and os.getenv('RESCUE_SIM_BACKUP') == '1'
                and observer is not None
                and active_goal is None
                and observer.stationary()
                and node.ready()
                and node.graph_ok()
                and time.monotonic()-start < args.max_minutes*60-60
            ):
                checks = node._v9_route_checks
                current_pose = node.pose()

                start_locked = (
                    len(checks) >= 3
                    and all(
                        isinstance(c, dict)
                        and c.get('reason') == 'ROTA_FIZIKSEL_ENGEL_YAKIN'
                        and math.hypot(
                            c.get('x',float('inf'))-current_pose[0],
                            c.get('y',float('inf'))-current_pose[1]
                        ) <= 0.08
                        and 0.60 <= c.get('clearance_m',0) < c.get('required_m',0)
                        for c in checks
                    )
                )

                attempts = report.setdefault(
                    'start_lock_recoveries', []
                )

                if start_locked:

                    print(
                        'START_LOCK_V9: BASLANGIC_ROTA_KILIDI',
                        '| rota_sayisi:',len(checks),
                        '| aciklik:',checks[-1]['clearance_m'],
                        flush=True
                    )

                    if attempts or len(report.get('micro_recoveries',[])) >= 3:
                        report['termination'] = 'START_LOCK_RECOVERY_LIMITI'
                        break

                    fresh_data, fresh_stamps = node.snapshot()

                    fresh_prediction = policy.predict(
                        vla_snapshot(fresh_data,fresh_stamps),
                        'kesif'
                    )

                    if (
                        fresh_prediction.get('action') not in ('ILERI','SOLA','SAGA')
                        or fresh_prediction.get('intent_explore',0) < 0.95
                        or fresh_prediction.get('intent_stop',1) > 0.05
                        or fresh_prediction.get('confidence',0) < 0.70
                        or not node.ready()
                        or not node.graph_ok()
                        or not observer.stationary()
                    ):
                        report['termination'] = 'START_LOCK_YENI_KARAR_UYGUN_DEGIL'
                        break

                    from rescue_final_integration.backup_recovery import backup_recovery as start_lock_backup

                    ok = start_lock_backup(node,observer)

                    attempts.append({
                        'success':bool(ok),
                        'before_pose':list(current_pose),
                        'start_clearance_m':checks[-1]['clearance_m'],
                        'rejected_routes':len(checks)
                    })

                    if not ok:
                        report['termination'] = 'START_LOCK_GERI_CEKILME_BASARISIZ'
                        break

                    # Ortak baslangic nedeniyle reddedilen
                    # bu turun hedeflerini tekrar degerlendir.
                    del planner.blacklist[v9_blacklist_mark:]

                    costmap_used.clear()
                    costmap_used.update(v9_costmap_used)

                    missing_goals = 0

                    _, fresh_stamps = node.snapshot()
                    recovery_frame_after = fresh_stamps['frame']

                    print(
                        'START_LOCK_V9: YENIDEN_PLANLA',
                        flush=True
                    )

                    continue

            if choice is None:
                missing_goals += 1
                report['goals'].append({'status': 'NAV2_ROTA_BULUNAMADI', 'reason': last_path_result, 'frontier_stats': planner.last_stats})
                if missing_goals >= 3:
                    report['termination'] = 'UC_KERE_ROTA_BULUNAMADI_GUVENLI_DUR'
                    break
                continue
            missing_goals = 0
            if (
                os.getenv('RESCUE_THERMAL_V11') == '1'
                and thermal_priority is not None
                and choice.get('thermal_memory_v11')
            ):
                thermal_priority.mark_selected(choice)

            item = {'goal_index': len(report['goals']) + 1, 'goal': choice, 'frontier_stats': planner.last_stats,
                    'vla_prediction': prediction, 'initial_pose': [round(v, 3) for v in pose], 'status': 'PLANLANDI'}
            item['recovery_goal'] = recovery_mode
            item['dur_recovery_goal'] = dur_recovery
            item['backtrack_goal'] = bool(choice.get('backtrack'))
            item['costmap_recovery_goal'] = bool(
                choice.get('costmap_recovery')
            )

            if item['backtrack_goal']:
                print(
                    'VLA_STATE: BACKTRACK',
                    choice['x'],
                    choice['y'],
                    flush=True
                )
            if planner.aerial_guide is not None:
                item['aerial_target_map_estimate'] = planner.aerial_guide.target.tolist()
                print('AERIAL_GOAL:', json.dumps({'target': item['aerial_target_map_estimate'], 'goal': [choice['x'],choice['y']], 'candidate_ids': planner.aerial_guide.meta['candidates'][planner.aerial_guide.index]['ids'], 'distance_to_hint_m': round(math.hypot(pose[0]-planner.aerial_guide.target[0], pose[1]-planner.aerial_guide.target[1]),3)},ensure_ascii=False),flush=True)
            report['goals'].append(item)
            print('HEDEF', item['goal_index'], '| nokta:', choice['x'], choice['y'], '| bakis_yonu_deg:', round(math.degrees(choice['yaw']), 1), '| bilinmeyen:', choice['unknown_gain'], '| gorulmemis:', choice['visual_gain'], flush=True)
            if not args.execute_sim:
                report['termination'] = 'SADECE_PLAN_GORUNTULENDI_HAREKET_YOK'
                break
            if dur_recovery:
                fresh_data, fresh_stamps = node.snapshot()

                fresh_direction, fresh_gate = wait_synced_stop_recovery(
                    node,
                    policy,
                    pose,
                    fresh_stamps['frame'],
                    start + args.max_minutes * 60
                )

                item['dur_recovery_final_gate'] = fresh_gate

                print(
                    'DUR_RECOVERY_FINAL_GATE:',
                    json.dumps(fresh_gate, ensure_ascii=False),
                    flush=True
                )

                if (
                    fresh_direction != dur_direction
                    or time.monotonic() - start >= args.max_minutes * 60
                ):
                    item['status'] = 'RECOVERY_ONKONTROL_DEGISTI'
                    report['termination'] = 'RECOVERY_HAREKET_ONAYLANMADI'
                    break

            if (
                not node.ready()
                or not node.graph_ok()
                or time.monotonic() - start >= args.max_minutes * 60
            ):
                report['termination'] = 'HAREKET_ONCESI_GUVENLIK_KAYBI'
                break

            # INVESTIGATION_PROGRESS_V1: compare actual odometry, not SLAM map jumps.
            odom_before, _ = node.snapshot()
            odom_before = odom_before['odom'].pose.pose.position
            odom_start_xy = (float(odom_before.x), float(odom_before.y))
            goal_msg = NavigateToPose.Goal()
            goal_msg.pose = make_goal(node, choice['x'], choice['y'], choice['yaw'])
            send_future = node.nav.send_goal_async(goal_msg)
            if not await_future(send_future, 8.0):
                item['status'] = 'GOAL_GONDERME_ZAMAN_ASIMI'
                report['termination'] = 'GOAL_KABUL_ZAMAN_ASIMI_GUVENLI_DUR'
                break
            active_goal = send_future.result()
            if active_goal is None or not active_goal.accepted:
                active_goal = None
                item['status'] = 'NAV2_HEDEF_RED'
                recovery_requested = policy is not None
                planner.blacklist.append((choice['x'], choice['y']))
                continue
            result_future = active_goal.get_result_async()
            started_goal = time.monotonic()
            last_progress = started_goal
            last_motion = started_goal
            last_progress_log = started_goal
            motion_anchor = tuple(pose)
            last_distance = math.hypot(choice['x'] - pose[0], choice['y'] - pose[1])
            last_check = 0.0
            stop_reason = None
            inspection_candidate = None
            last_processed = 0.0
            while not result_future.done():
                time.sleep(0.12)
                now = time.monotonic()
                if now - start > args.max_minutes * 60:
                    stop_reason = 'TOPLAM_SURE_SINIRI'
                    break
                if now - started_goal > args.goal_seconds:
                    stop_reason = 'HEDEF_SURE_SINIRI'
                    break
                if now - last_check > 1.0:
                    last_check = now
                    if not node.ready() or not node.graph_ok():
                        stop_reason = 'SENSOR_VEYA_WATCHDOG_KAYBI'
                        break
                    try:
                        current = node.pose()
                        remaining = math.hypot(choice['x'] - current[0], choice['y'] - current[1])
                        displacement = math.hypot(
                            current[0] - motion_anchor[0],
                            current[1] - motion_anchor[1]
                        )

                        rotation = abs(
                            angle_of(current[2] - motion_anchor[2])
                        )

                        if displacement >= 0.10 or rotation >= math.radians(10):
                            last_motion = now
                            motion_anchor = tuple(current)

                        if last_distance - remaining >= 0.12:
                            last_distance = remaining
                            last_progress = now

                        if now - last_progress_log >= 5.0:
                            print(
                                'PROGRESS_V2:',
                                '| hedefe kalan:', round(remaining, 3),
                                '| hareketsiz_s:', round(now - last_motion, 1),
                                '| hedef_ilerleme_yok_s:', round(now - last_progress, 1),
                                flush=True
                            )
                            last_progress_log = now

                        if now - last_motion > 20.0:
                            stop_reason = 'KONUM_VE_YON_DEGISIMI_YOK'
                            break

                        if now - last_progress > 65.0 and remaining > 0.45:
                            stop_reason = 'UZUN_SURE_HEDEF_ILERMESI_YOK'
                            break
                        live, live_stamps = node.snapshot()
                        planner.camera_observe(live['map'], current)

                        if observer is not None:
                            inspection_candidate = observer.take_candidate(
                                allow_thermal=not (
                                    choice.get('thermal_memory_v11')
                                    and choice.get('hint_source') == 'THERMAL'
                                )
                            )

                            if inspection_candidate is not None:
                                print(
                                    'ACTIVE_OBSERVE: KALICI_ADAY',
                                    inspection_candidate['fusion']['track_id'],
                                    flush=True
                                )
                                stop_reason = 'ACTIVE_OBSERVE_REQUEST'
                                break
                        if live_stamps['frame'] > last_processed and now - started_goal > 1.0:
                            last_processed = live_stamps['frame']
                            detected, evidence = detector.detect(live['frame'])
                            candidate_count = candidate_count + 1 if detected else 0
                            if detected:
                                item['visual_candidate'] = evidence
                            if (candidate_count >= 3) and __import__('os').environ.get('RESCUE_FUSED_VICTIM') != '1':
                                image_file = output / f"insan_adayi_{item['goal_index']:03d}.png"
                                cv2.imwrite(str(image_file), live['frame'])
                                item['evidence_image'] = str(image_file)
                                report['human_candidate_by_camera'] = True
                                report['victim_confirmed'] = False
                                stop_reason = 'GORSEL_ADAY_INCELEME_GEREKIYOR'
                                break
                    except Exception as exc:
                        stop_reason = 'ANLIK_KONUM_VEYA_GORSEL_HATA_' + type(exc).__name__
                        break
            if stop_reason:
                cancel = active_goal.cancel_goal_async()
                canceled = await_future(cancel, 6.0)
                finished = await_future(result_future, 6.0)
                item['status'] = stop_reason
                if (
                    not canceled
                    or not finished
                    or result_future.result() is None
                    or int(result_future.result().status) not in (4, 5, 6)
                ):
                    report['termination'] = 'NAV2_IPTAL_DOGRULANAMADI_GUVENLI_DUR'
                    break
                active_goal = None

                if stop_reason == 'ACTIVE_OBSERVE_REQUEST':
                    observation = observer.observe(
                        inspection_candidate,
                        start + args.max_minutes*60
                    )

                    report['active_observations'].append(
                        observation
                    )

                    item['active_observation'] = observation

                    print(
                        'ACTIVE_OBSERVE_RESULT:',
                        json.dumps(
                            observation,
                            ensure_ascii=False
                        ),
                        flush=True
                    )

                    if observation['confirmed']:
                        report['termination'] = 'GORSEL_ADAY_INCELEME_GEREKIYOR'
                        break

                    if observation['status'] != 'BELIRSIZ_KESFE_DON':
                        report['termination'] = observation['status']
                        break

                    # A deliberate, verified observation is not a navigation failure.
                    if not node.ready() or not node.graph_ok() or not observer.stationary():
                        report['termination'] = 'OBSERVE_GUVENLIK_KAYBI'
                        break
                    after_data, after_stamps = node.snapshot()
                    end_odom = after_data['odom'].pose.pose.position
                    moved = math.hypot(end_odom.x-odom_start_xy[0], end_odom.y-odom_start_xy[1])
                    item['observation_moved_m'] = round(moved, 3)
                    if math.isfinite(moved) and moved >= 0.35 and not dur_recovery:
                        recovery_attempts = 0
                        recovery_requested = False
                        print('INVESTIGATION_PROGRESS_V1: OBSERVE_PROGRESS', round(moved,3), flush=True)
                    recovery_frame_after = after_stamps['frame']
                    print('ACTIVE_OBSERVE: VLA_KESFE_DON', flush=True)
                    continue

                if stop_reason in (
                    'HEDEF_SURE_SINIRI',
                    'ILERI_ILGILI_PROGRESS_YOK',
                    'KONUM_VE_YON_DEGISIMI_YOK',
                    'UZUN_SURE_HEDEF_ILERMESI_YOK'
                ):
                    planner.blacklist.append((choice['x'], choice['y']))

                    if not node.ready() or not node.graph_ok():
                        report['termination'] = 'RECOVERY_SENSOR_VEYA_KOPRU_KAYBI'
                        break

                    try:
                        canceled_pose = node.pose()
                    except Exception:
                        report['termination'] = 'RECOVERY_KONUM_DOGRULANAMADI'
                        break

                    moved = math.hypot(
                        canceled_pose[0] - pose[0],
                        canceled_pose[1] - pose[1]
                    )

                    turned = abs(
                        angle_of(canceled_pose[2] - pose[2])
                    )

                    view_changed = (
                        moved >= 0.35
                        or (dur_recovery and turned >= math.radians(25))
                    )

                    item['final_pose'] = [
                        round(float(v), 3) for v in canceled_pose
                    ]

                    item['canceled_moved_m'] = round(moved, 3)
                    item['canceled_turned_deg'] = round(
                        math.degrees(turned), 2
                    )

                    if recovery_mode:
                        item['recovery_view_changed'] = view_changed
                        recovery_requested = not view_changed
                        _, current_stamps = node.snapshot()
                        recovery_frame_after = current_stamps['frame']
                    else:
                        recovery_requested = policy is not None

                    print(
                        'RECOVERY_V2_IPTAL_ANALIZI:',
                        stop_reason,
                        '| hareket_m:', round(moved, 3),
                        '| donus_deg:', round(math.degrees(turned), 2),
                        '| bakis_degisti:', view_changed,
                        flush=True
                    )

                    continue
                report['termination'] = stop_reason
                break
            result = result_future.result()
            active_goal = None
            code = int(result.status) if result is not None else -1
            item['status'] = 'SUCCESS' if code == GoalStatus.STATUS_SUCCEEDED else f'NAV2_STATUS_{code}'
            try:
                final_pose = node.pose()
                item['final_pose'] = [round(v, 3) for v in final_pose]
                item['target_distance_m'] = round(math.hypot(choice['x'] - final_pose[0], choice['y'] - final_pose[1]), 3)
            except Exception:
                item['target_distance_m'] = None
            if code == GoalStatus.STATUS_SUCCEEDED and (
                item['target_distance_m'] is None or item['target_distance_m'] > 0.25
            ):
                code = -1
                item['status'] = 'GOAL_ACTUAL_POSE_MISMATCH'
                planner.blacklist.append((choice['x'], choice['y']))
            print('SONUC:', item['status'], '| hedefe kalan:', item['target_distance_m'], flush=True)
            if code != GoalStatus.STATUS_SUCCEEDED:
                recovery_requested = policy is not None

            if code == GoalStatus.STATUS_SUCCEEDED:

                if recovery_mode:
                    recovered_pose = node.pose()

                    moved = math.hypot(
                        recovered_pose[0] - pose[0],
                        recovered_pose[1] - pose[1]
                    )

                    turned = abs(
                        angle_of(recovered_pose[2] - pose[2])
                    )

                    view_changed = (
                        moved >= 0.35
                        or (dur_recovery and turned >= math.radians(25))
                    )

                    recovery_requested = not view_changed
                    if view_changed:
                        after_data, _ = node.snapshot()
                        end_odom = after_data['odom'].pose.pose.position
                        odom_moved = math.hypot(end_odom.x-odom_start_xy[0], end_odom.y-odom_start_xy[1])
                        if math.isfinite(odom_moved) and odom_moved >= 0.35:
                            recovery_attempts = 0
                            print('INVESTIGATION_PROGRESS_V1: RECOVERY_SUCCESS', round(odom_moved,3), flush=True)

                    item['recovery_view_changed'] = view_changed
                    item['recovery_moved_m'] = round(moved, 3)
                    item['recovery_turned_deg'] = round(math.degrees(turned), 2)

                    _, recovery_stamps = node.snapshot()
                    recovery_frame_after = recovery_stamps['frame']

                    print(
                        'RECOVERY_BAKIS_DEGISIMI:',
                        view_changed,
                        '| mesafe:', round(moved, 3),
                        '| donus:', round(math.degrees(turned), 2),
                        flush=True
                    )

                else:
                    recovery_attempts = 0
                    recovery_requested = False

                planner.visited_goals.append((choice['x'], choice['y']))
                if planner.aerial_guide is not None and choice.get('aerial_prior'):
                    planner.aerial_guide.record_view(choice)
                consecutive = 0
                for inspect_index in range(3):
                    time.sleep(0.40)
                    if not node.ready() or not node.graph_ok():
                        report['termination'] = 'GORSEL_INCELEMEDE_SENSOR_VEYA_KOPRU_KAYBI'
                        break
                    try:
                        view, _ = node.snapshot()
                        current_pose = node.pose()
                        planner.camera_observe(view['map'], current_pose)
                        image = view['frame']
                        evidence_found, evidence = detector.detect(image)
                        consecutive = consecutive + 1 if evidence_found else 0
                        if inspect_index == 2:
                            image_file = output / f"kamera_hedef_{item['goal_index']:02d}.png"
                            if cv2.imwrite(str(image_file), image):
                                item['camera_image'] = str(image_file)
                            item['camera_heading_error_deg'] = round(math.degrees(angle_of(current_pose[2] - choice['yaw'])), 2)
                            item['camera_evidence'] = evidence
                            print('KAMERA', item['goal_index'], '| bakis_hatasi_deg:', item['camera_heading_error_deg'], '| aday:', evidence_found, flush=True)
                        if (consecutive >= 3) and __import__('os').environ.get('RESCUE_FUSED_VICTIM') != '1':
                            image_file = output / f"insan_adayi_{item['goal_index']:03d}.png"
                            cv2.imwrite(str(image_file), image)
                            item['evidence_image'] = str(image_file)
                            report['human_candidate_by_camera'] = True
                            report['victim_confirmed'] = False
                            report['termination'] = 'GORSEL_ADAY_INCELEME_GEREKIYOR'
                            break
                    except Exception as exc:
                        item['camera_inspection_error'] = type(exc).__name__ + ': ' + str(exc)
                        break
                if report['termination'] != 'BASLAMADI':
                    break
            else:
                planner.blacklist.append((choice['x'], choice['y']))
        if report['termination'] == 'BASLAMADI':
            report['termination'] = 'HEDEF_SINIRI_VEYA_GOREV_SURESI'
    except KeyboardInterrupt:
        report['termination'] = 'KULLANICI_DURDURDU'
    except Exception as exc:
        report['termination'] = 'HATA_ILE_GUVENLI_DUR'
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        print('HATA:', report['error'], flush=True)
    finally:
        if active_goal is not None:
            try:
                future = active_goal.cancel_goal_async()
                await_future(future, 4.0)
            except Exception:
                pass
        if node is not None and 'planner' in locals():
            try:
                last, _ = node.snapshot()
                if 'map' in last and 'frame' in last:
                    cv2.imwrite(str(output / 'kamera_son.png'), last['frame'])
                    last_pose = node.pose()
                    report['map_coverage'] = planner.save_visual_map(last['map'], last_pose, report['goals'], output / 'kesif_haritasi.png')
                    if planner.save_diagnostic_map(last['map'], last_pose, output / 'teshis.png'):
                        report['diagnostic_map_file'] = str(output / 'teshis.png')
            except Exception as exc:
                report['map_export_error'] = type(exc).__name__ + ': ' + str(exc)
        report['elapsed_wall_s'] = round(time.monotonic() - start, 1)
        report['goal_records'] = len(report['goals'])
        report_path = output / 'gorev_raporu.json'
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print('GOREV:', report['termination'], '| Rapor:', report_path, flush=True)
        if executor is not None:
            executor.shutdown(timeout_sec=2)
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0 if report['termination'] in ('HEDEF_SINIRI_VEYA_GOREV_SURESI', 'SADECE_PLAN_GORUNTULENDI_HAREKET_YOK', 'GORSEL_ADAY_INCELEME_GEREKIYOR') else 2


if __name__ == '__main__':
    raise SystemExit(main())

# ROUTE_CLEARANCE_V63

# ROUTE_ESCAPE_V64

# ACTIVE_OBSERVER_V1

# MICRO_RECOVERY_V1

# THERMAL_PRIORITY_V8

# START_LOCK_RECOVERY_V9

# COVERAGE_PLANNER_V10

# PANORAMA_INTEGRATION_V10

# RECOVERY_COMPATIBILITY_V10
