import argparse
import heapq
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist

from rescue_vla_ros_entegrasyon_v1 import GuardedRobot, watchdog_check
from rescue_vla_v5_gorev_kontrolcusu_sim_pilot_v3 import (
    ReadOnlyV5,
    evaluate_snapshot,
    min_scan_clearance,
    micro_forward_sim,
    sahne_tutarliligi,
    sim_forward_safety_gate,
    wait_snapshot,
)
from rescue_vla_v5_cok_yonlu_pilot import micro_turn_sim, strict_360_clearance
from rescue_vla_v4_donus_onkontrol import robot_bounds
from rescue_vla_v5_arama_gorevi import (
    WORLD,
    ROOT,
    TARGET_MODEL,
    model_pose,
    remove_old_trial_obstacles,
    sim_distance,
    verify_one_world,
)


class ExplorationMap:
    def __init__(self, resolution=0.4, size=80, initial_pose=None):
        if initial_pose is None:
            raise ValueError('Baslangic pozu gereklidir')
        self.resolution = float(resolution)
        self.size = int(size)
        self.origin_x = float(initial_pose['x']) - self.size * self.resolution / 2.0
        self.origin_y = float(initial_pose['y']) - self.size * self.resolution / 2.0
        self.log_odds = np.zeros((size, size), dtype=np.float32)
        self.visits = np.zeros((size, size), dtype=np.uint16)
        self.goal = None
        self.blocked_goals = {}
        self.updates = 0
        self.start = (float(initial_pose['x']), float(initial_pose['y']))
        self.current = None
        self.current_yaw = 0.0
        self.current_xy = None
        self.rejected_headings = []
        self.committed_waypoint = None
        self.committed_goal = None

    def cell(self, x, y):
        c = int(math.floor((x - self.origin_x) / self.resolution))
        r = int(math.floor((y - self.origin_y) / self.resolution))
        return (r, c) if 0 <= c < self.size and 0 <= r < self.size else None

    def point(self, cell):
        r, c = cell
        return self.origin_x + (c + 0.5) * self.resolution, self.origin_y + (r + 0.5) * self.resolution

    def observe(self, pose, scan):
        if scan is None or len(scan.ranges) < 180:
            raise ValueError('360 LiDAR verisi eksik')
        if not math.isfinite(float(scan.angle_min)) or not math.isfinite(float(scan.angle_increment)) or scan.angle_increment == 0:
            raise ValueError('LiDAR acilari gecersiz')
        if float(scan.range_max) <= float(scan.range_min):
            raise ValueError('LiDAR mesafe araligi gecersiz')
        values = np.asarray(scan.ranges, dtype=np.float64)
        valid = np.isposinf(values) | (np.isfinite(values) & (values >= scan.range_min) & (values <= scan.range_max))
        if valid.mean() < 0.85:
            raise ValueError('LiDAR isin gecerliligi dusuk')
        x, y, yaw = float(pose['x']), float(pose['y']), float(pose['yaw_rad'])
        if not all(math.isfinite(v) for v in (x, y, yaw)):
            raise ValueError('Robot dunya pozu gecersiz')
        center = self.cell(x, y)
        if center is None:
            raise ValueError('Robot harita sinirinin disinda')
        free_cells = set()
        hit_cells = set()
        max_used = min(8.0, float(scan.range_max))
        for idx in range(0, len(values), 2):
            if not valid[idx]:
                continue
            raw = float(values[idx])
            hit = math.isfinite(raw) and raw < min(max_used, float(scan.range_max)) - 0.12
            distance = min(raw if math.isfinite(raw) else max_used, max_used)
            angle = yaw + float(scan.angle_min) + idx * float(scan.angle_increment)
            dx, dy = math.cos(angle), math.sin(angle)
            free_to = max(0.0, distance - (0.30 if hit else 0.0))
            steps = max(1, int(free_to / 0.20))
            for k in range(1, steps + 1):
                d = free_to * k / steps
                cell = self.cell(x + d * dx, y + d * dy)
                if cell is not None:
                    free_cells.add(cell)
            if hit:
                cell = self.cell(x + distance * dx, y + distance * dy)
                if cell is not None:
                    hit_cells.add(cell)
        free_cells.difference_update(hit_cells)
        for cell in free_cells:
            self.log_odds[cell] = max(-3.5, float(self.log_odds[cell]) - 0.55)
        for cell in hit_cells:
            self.log_odds[cell] = min(3.5, float(self.log_odds[cell]) + 1.30)
        self.log_odds[center] = -3.5
        self.visits[center] = min(65535, int(self.visits[center]) + 1)
        self.current = center
        self.current_xy = (x, y)
        self.current_yaw = yaw
        self.updates += 1
        known = int(np.count_nonzero(np.abs(self.log_odds) >= 0.25))
        return {'known_cells': known, 'visited_cells': int(np.count_nonzero(self.visits)),
                'hits': len(hit_cells), 'free_rays': int(valid.sum())}

    def traversable(self, margin=0.75):
        obstacle = self.log_odds >= 0.65
        free = self.log_odds <= -0.25
        forbidden = obstacle.copy()
        radius = int(math.ceil(margin / self.resolution))
        ys, xs = np.where(obstacle)
        offsets = [(dy, dx) for dy in range(-radius, radius + 1)
                   for dx in range(-radius, radius + 1)
                   if math.hypot(dx * self.resolution, dy * self.resolution) <= margin]
        for y, x in zip(ys.tolist(), xs.tolist()):
            for dy, dx in offsets:
                nr, nc = y + dy, x + dx
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    forbidden[nr, nc] = True
        return free & ~forbidden

    def _segment_is_clear(self, allowed, x, y):
        if self.current_xy is None:
            return False
        px, py = self.current_xy
        distance = math.hypot(x - px, y - py)
        samples = max(2, int(math.ceil(distance / 0.12)))
        for i in range(samples + 1):
            t = i / samples
            cell = self.cell(px + (x - px) * t, py + (y - py) * t)
            if cell is None or not allowed[cell]:
                return False
        return True

    def _waypoint_plan(self, waypoint, distances, parents, allowed, held):
        if waypoint is None or waypoint not in distances:
            return None
        wx, wy = self.point(waypoint)
        if not self._segment_is_clear(allowed, wx, wy):
            return None
        sx, sy = self.current_xy
        remaining = math.hypot(wx - sx, wy - sy)
        if remaining < 0.48:
            return None
        delta = math.atan2(math.sin(math.atan2(wy - sy, wx - sx) - self.current_yaw),
                           math.cos(math.atan2(wy - sy, wx - sx) - self.current_yaw))
        route = [waypoint]
        while route[-1] != self.current:
            if route[-1] not in parents:
                return None
            route.append(parents[route[-1]])
        route.reverse()
        gx, gy = self.point(self.committed_goal) if self.committed_goal else (wx, wy)
        return {
            'goal': [round(gx, 3), round(gy, 3)],
            'goal_cell': list(self.committed_goal or waypoint),
            'waypoint': [round(wx, 3), round(wy, 3)],
            'angular_error_deg': round(math.degrees(delta), 2),
            'path_length_m': round(max(remaining, float(distances[waypoint])), 3),
            'route': [list(c) for c in route],
            'reachable_cells': len(distances),
            'frontier_candidates': None,
            'excluded_forward_headings': len(self._active_rejected_headings()),
            'first_step_cell': list(route[1]) if len(route) > 1 else None,
            'waypoint_locked': held,
        }

    def reject_forward_heading(self):
        if self.current_xy is None or self.current is None:
            raise RuntimeError('Robot harita pozu olmadan yon dislanamaz')
        active = self._active_rejected_headings()
        self.committed_waypoint = None
        self.committed_goal = None
        marker = {
            'heading_rad': float(self.current_yaw),
            'origin_xy': [float(self.current_xy[0]), float(self.current_xy[1])],
            'expires_update': int(self.updates + 12),
            'half_width_deg': 35.0,
        }
        active.append(marker)
        self.rejected_headings = active[-6:]
        return marker

    def _active_rejected_headings(self):
        if self.current_xy is None:
            return []
        active = []
        for marker in self.rejected_headings:
            if self.updates > marker['expires_update']:
                continue
            ox, oy = marker['origin_xy']
            if math.hypot(self.current_xy[0] - ox, self.current_xy[1] - oy) > 0.85:
                continue
            active.append(marker)
        return active

    def _dijkstra(self, allowed):
        if self.current is None or not allowed[self.current]:
            return {}, {}
        moves = [(dr, dc, math.hypot(dr, dc) * self.resolution)
                 for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
        excluded = self._active_rejected_headings()
        distances = {self.current: 0.0}
        parents = {}
        queue = [(0.0, self.current)]
        while queue:
            distance, cell = heapq.heappop(queue)
            if distance > distances[cell] + 1e-7:
                continue
            r, c = cell
            for dr, dc, cost in moves:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.size and 0 <= nc < self.size and allowed[nr, nc]):
                    continue
                if dr and dc and (not allowed[r + dr, c] or not allowed[r, c + dc]):
                    continue
                if cell == self.current and excluded:
                    first_heading = math.atan2(dr, dc)
                    blocked = False
                    for marker in excluded:
                        delta = math.atan2(math.sin(first_heading - marker['heading_rad']),
                                           math.cos(first_heading - marker['heading_rad']))
                        if abs(math.degrees(delta)) < marker['half_width_deg']:
                            blocked = True
                            break
                    if blocked:
                        continue
                neighbor = (nr, nc)
                new_distance = distance + cost
                if new_distance + 1e-7 < distances.get(neighbor, float('inf')):
                    distances[neighbor] = new_distance
                    parents[neighbor] = cell
                    heapq.heappush(queue, (new_distance, neighbor))
        return distances, parents

    def plan(self, max_radius=14.0):
        allowed = self.traversable()
        distances, parents = self._dijkstra(allowed)
        if not distances:
            return None, 'BASLANGIC_HUCRESI_GUVENLI_YOLDA_DEGIL'
        if self.committed_waypoint is not None:
            hold = self._waypoint_plan(self.committed_waypoint, distances, parents, allowed, True)
            if hold is not None:
                return hold, 'SABIT_YEREL_HEDEFE_DEVAM'
            self.committed_waypoint = None
            self.committed_goal = None
        unknown = np.abs(self.log_odds) < 0.25
        candidates = []
        for cell, path_length in distances.items():
            if path_length < 1.20 or path_length > 18.0:
                continue
            x, y = self.point(cell)
            if math.hypot(x - self.start[0], y - self.start[1]) > max_radius - 0.5:
                continue
            r, c = cell
            neighbors = [(r + dr, c + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1)
                         if (dr or dc) and 0 <= r + dr < self.size and 0 <= c + dc < self.size]
            gain = sum(bool(unknown[n]) for n in neighbors)
            if gain < 2:
                continue
            if self.blocked_goals.get(cell, 0) > self.updates:
                continue
            seen = int(self.visits[cell])
            angular = abs(math.atan2(math.sin(math.atan2(y - self.point(self.current)[1], x - self.point(self.current)[0]) - self.current_yaw),
                                      math.cos(math.atan2(y - self.point(self.current)[1], x - self.point(self.current)[0]) - self.current_yaw)))
            score = 1.8 * gain - 0.22 * path_length - 1.1 * seen - 0.65 * angular
            candidates.append((score, cell))
        if self.goal not in distances:
            self.goal = None
        elif self.goal is not None:
            gx, gy = self.point(self.goal)
            if self.current_xy is not None and math.hypot(gx - self.current_xy[0], gy - self.current_xy[1]) < 0.65:
                self.goal = None
        if self.goal is None:
            if not candidates:
                return None, 'ERISILEBILIR_YENI_ALAN_YOK'
            self.goal = max(candidates)[1]
        goal = self.goal
        route = [goal]
        while route[-1] != self.current:
            if route[-1] not in parents:
                return None, 'HEDEFE_YOL_CIKARILAMADI'
            route.append(parents[route[-1]])
        route.reverse()
        excluded = self._active_rejected_headings()
        choices = route[1:min(len(route), 5)]
        if excluded:
            choices = choices[:1]
        valid_choices = []
        for cell in choices:
            wx, wy = self.point(cell)
            distance = math.hypot(wx - self.current_xy[0], wy - self.current_xy[1])
            if self._segment_is_clear(allowed, wx, wy) and distance >= 0.48:
                valid_choices.append(cell)
        if not valid_choices:
            return None, 'DOGRU_GORUS_HATTINDA_YEREL_HEDEF_YOK'
        waypoint = valid_choices[-1]
        self.committed_waypoint = waypoint
        self.committed_goal = goal
        result = self._waypoint_plan(waypoint, distances, parents, allowed, False)
        if result is None:
            self.committed_waypoint = None
            self.committed_goal = None
            return None, 'YEREL_HEDEF_KILITLENEMEDI'
        if excluded and abs(result['angular_error_deg']) <= 8.0:
            self.committed_waypoint = None
            self.committed_goal = None
            return None, 'ALTERNATIF_ILK_YON_BULUNAMADI'
        return result, 'YEREL_HEDEF_KILITLENDI'

    def reject_goal(self):
        if self.goal is not None:
            self.blocked_goals[self.goal] = self.updates + 6
        self.goal = None
        self.committed_waypoint = None
        self.committed_goal = None

    def save(self, folder, route=None):
        root = Path(folder)
        root.mkdir(parents=True, exist_ok=True)
        img = np.full((self.size, self.size, 3), 125, dtype=np.uint8)
        img[self.log_odds <= -0.25] = (223, 223, 223)
        img[self.log_odds >= 0.65] = (45, 45, 45)
        img[self.visits > 0] = (75, 185, 75)
        if route:
            for cell in route:
                r, c = int(cell[0]), int(cell[1])
                if 0 <= r < self.size and 0 <= c < self.size:
                    img[r, c] = (0, 190, 250)
        if self.goal:
            img[self.goal] = (0, 220, 255)
        if self.current:
            img[self.current] = (230, 75, 45)
        img = cv2.flip(img, 0)
        img = cv2.resize(img, (640, 640), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(root / 'kesif_haritasi.png'), img)
        state = {
            'schema': 'rescue_vla_v5_exploration_map_v2',
            'resolution_m': self.resolution,
            'origin_xy': [self.origin_x, self.origin_y],
            'initial_robot_xy': list(self.start),
            'log_odds': self.log_odds.round(3).tolist(),
            'visits': self.visits.tolist(),
            'goal_cell': list(self.goal) if self.goal else None,
            'updates': self.updates,
            'rejected_forward_headings': self.rejected_headings,
            'committed_waypoint': list(self.committed_waypoint) if self.committed_waypoint is not None else None,
            'victim_coordinates_used_for_navigation': False,
        }
        (root / 'kesif_haritasi.json').write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')


def independent_turn_gate(node, snapshot):
    reasons = []
    if not watchdog_check(node):
        reasons.append('WATCHDOG_TEK_YOL_DEGIL')
    if not node.sensor_fresh():
        reasons.append('SENSOR_GUNCEL_DEGIL')
    skew = float(snapshot.get('receive_skew_ms', float('nan')))
    if not math.isfinite(skew) or skew > 80:
        reasons.append('SENSOR_ESZAMANLILIK_HATASI')
    radius, offset, _ = robot_bounds()
    required = max(1.10, radius + offset + 0.25)
    closest = strict_360_clearance(node)
    if closest is None or closest < required:
        reasons.append('360_LIDAR_BOSLUGU_YETERSIZ')
    sectors = snapshot.get('sectors', {})
    for name in ('SOL', 'SAG', 'ON', 'SOL_ON', 'SAG_ON'):
        entry = sectors.get(name, {})
        value = entry.get('min_m')
        total = int(entry.get('total_beams', 0))
        valid = int(entry.get('valid_beams', 0))
        if value is None or not math.isfinite(float(value)) or total <= 0 or valid / total < 0.90:
            reasons.append('LIDAR_SEKTOR_GECERSIZ_' + name)
    return {'allowed': not reasons, 'reasons': reasons, 'required_min_scan_m': round(required, 3),
            'measured_min_scan_m': None if closest is None else round(closest, 3),
            'turn_verified_3d': False, 'simulation_only': True}


def forward_gate(node, snapshot, prediction):
    graph_ok = watchdog_check(node)
    readonly = evaluate_snapshot(snapshot, prediction, 'kesif', {'ready_graph_only': graph_ok})
    return sim_forward_safety_gate(snapshot, prediction, readonly, graph_ok, node, min_scan_clearance(node))


def adaptive_forward_sim(node, target, speed_cap):
    initial = dict(node.odom)
    started = time.monotonic()
    last_tick = started
    status = 'SURE_DOLDU'
    moved = 0.0
    last_speed = 0.0
    closest_seen = float('inf')
    commanded_peak = 0.0
    commands = 0
    max_seconds = max(7.0, target / 0.08 + 5.0)
    try:
        while rclpy.ok() and time.monotonic() - started < max_seconds:
            rclpy.spin_once(node, timeout_sec=0.04)
            now = time.monotonic()
            if not node.sensor_fresh() or not watchdog_check(node):
                status = 'SENSOR_VEYA_WATCHDOG_HATASI'
                break
            minimum = min_scan_clearance(node)
            forward = node.front_clearance()
            if minimum is None or forward is None:
                status = 'LIDAR_GECERSIZ'
                break
            closest_seen = min(closest_seen, minimum)
            if minimum < 0.944 or forward < 1.65:
                status = 'ENGEL_YAKIN'
                break
            pose = node.odom
            dx, dy = pose['x'] - initial['x'], pose['y'] - initial['y']
            moved = dx * math.cos(initial['yaw_rad']) + dy * math.sin(initial['yaw_rad'])
            lateral = abs(-dx * math.sin(initial['yaw_rad']) + dy * math.cos(initial['yaw_rad']))
            drift = abs(math.degrees(math.atan2(math.sin(pose['yaw_rad'] - initial['yaw_rad']), math.cos(pose['yaw_rad'] - initial['yaw_rad']))))
            if moved >= target:
                status = 'HEDEF_MESAFE'
                break
            if moved < -0.02 or lateral > 0.08 or drift > 7.0:
                status = 'BEKLENMEYEN_HAREKET'
                break
            if now - started > 3.5 and moved < 0.015:
                status = 'ILERLEME_YOK'
                break
            distance_remaining = max(0.0, target - moved)
            safe_from_front = max(0.0, forward - 1.65)
            if safe_from_front < 0.06:
                status = 'ON_BOSLUK_AZALDI'
                break
            desired = min(speed_cap, 0.08 + 0.22 * max(0.0, forward - 1.80))
            desired = min(desired, max(0.06, distance_remaining * 1.1))
            dt = max(0.01, min(now - last_tick, 0.18))
            last_speed = min(desired, last_speed + 0.45 * dt)
            node.command(last_speed)
            commanded_peak = max(commanded_peak, last_speed)
            last_tick = now
            commands += 1
    finally:
        node.emergency_stop()
        if node.odom:
            pose = node.odom
            dx, dy = pose['x'] - initial['x'], pose['y'] - initial['y']
            moved = dx * math.cos(initial['yaw_rad']) + dy * math.sin(initial['yaw_rad'])
    return {
        'status': status,
        'progress_m': round(moved, 4),
        'target_m': round(target, 3),
        'speed_cap_m_s': speed_cap,
        'commanded_peak_m_s': round(commanded_peak, 3),
        'min_scan_during_m': None if not math.isfinite(closest_seen) else round(closest_seen, 3),
        'commands_sent': commands,
    }


def adaptive_turn_sim(node, action, target_deg, required, speed_cap):
    initial = dict(node.odom)
    sign = 1 if action == 'SOLA' else -1
    target_deg = min(35.0, max(5.0, abs(float(target_deg))))
    started = time.monotonic()
    angle = 0.0
    drift = 0.0
    status = 'SURE_DOLDU'
    command_peak = 0.0
    max_seconds = max(8.0, math.radians(target_deg) / 0.10 + 5.0)
    count = 0
    try:
        while rclpy.ok() and time.monotonic() - started < max_seconds:
            rclpy.spin_once(node, timeout_sec=0.04)
            if not node.sensor_fresh() or not watchdog_check(node):
                status = 'SENSOR_VEYA_WATCHDOG_HATASI'
                break
            clearance = strict_360_clearance(node)
            if clearance is None or clearance < required:
                status = 'DAIRESEL_BOSLUK_YETERSIZ'
                break
            pose = node.odom
            diff = math.atan2(math.sin(pose['yaw_rad'] - initial['yaw_rad']), math.cos(pose['yaw_rad'] - initial['yaw_rad']))
            angle = sign * math.degrees(diff)
            drift = math.hypot(pose['x'] - initial['x'], pose['y'] - initial['y'])
            remaining = target_deg - angle
            if remaining <= 1.0:
                status = 'HEDEF_ACIYA_ULASILDI'
                break
            if angle < -3.0 or angle > target_deg + 4.0 or drift > 0.06:
                status = 'BEKLENMEYEN_HAREKET'
                break
            if time.monotonic() - started > 3.0 and angle < 0.75:
                status = 'DONUS_GERCEKLESMEDI'
                break
            speed = min(speed_cap, max(0.08, math.radians(remaining) * 0.75))
            cmd = Twist()
            cmd.angular.z = sign * speed
            node.publisher.publish(cmd)
            command_peak = max(command_peak, speed)
            count += 1
    finally:
        node.emergency_stop()
        if node.odom:
            pose = node.odom
            diff = math.atan2(math.sin(pose['yaw_rad'] - initial['yaw_rad']), math.cos(pose['yaw_rad'] - initial['yaw_rad']))
            angle = sign * math.degrees(diff)
            drift = math.hypot(pose['x'] - initial['x'], pose['y'] - initial['y'])
    if status == 'HEDEF_ACIYA_ULASILDI' and (angle < target_deg - 1.5 or angle > target_deg + 4.0 or drift > 0.06):
        status = 'SON_KONTROL_BASARISIZ'
    return {
        'status': status,
        'turn_deg': round(angle, 3),
        'target_deg': round(target_deg, 3),
        'drift_m': round(drift, 4),
        'speed_cap_rad_s': speed_cap,
        'commanded_peak_rad_s': round(command_peak, 3),
        'commands_sent': count,
    }


def run(args):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    folder = ROOT / 'runs' / 'rescue_vla_v5' / 'mapped_search' / stamp
    folder.mkdir(parents=True, exist_ok=False)
    report_path = folder / 'gorev_raporu.json'
    report = {
        'schema': 'rescue_vla_v5_mapped_search_v3_waypoint_lock',
        'mode': 'EXECUTE_SIM' if args.execute_sim else 'PLAN_HAREKET_YOK',
        'experimental_v5': True,
        'visual_victim_detector_connected': False,
        'victim_found_by_camera': False,
        'vla_navigation_not_independently_validated': True,
        'navigation_architecture': 'V5_GOREV_ONERISI + 2B_HARITA_FRONTIER_PLANLAYICI + GECICI_ILK_YON_DISLAMA + BAGIMSIZ_GUVENLIK + WATCHDOG',
        'planner_turns_are_not_vla_predictions': True,
        'forward_safety_thresholds_changed': False,
        'blocked_heading_is_planning_only_not_obstacle_measurement': True,
        'gazebo_ground_truth_only_for_evaluation': True,
        'navigation_map_frame': 'ROS_ODOMETRY',
        'max_actions': args.max_actions,
        'actions': [],
        'termination': 'BASLAMADI',
    }
    node = None
    ros_started = False
    explorer = None
    dummy = None
    initial = None
    last_seen = None
    last_known = 0
    no_discovery = 0
    no_forward = 0
    executed = 0
    start_time = time.monotonic()
    print('=== RESCUE V5 HARITALI KESIF ===', flush=True)
    print('Mod:', report['mode'], '| VLA + yeni alan haritasi + Watchdog', flush=True)
    print('Kazazede goruntu tespiti YOK; dummy konumu yalnizca sonuc degerlendirmesinde', flush=True)
    try:
        initial = verify_one_world()
        if args.execute_sim:
            report['removed_trial_obstacles'] = remove_old_trial_obstacles()
        dummy = model_pose(TARGET_MODEL)
        report['initial_robot_pose'] = initial
        report['initial_dummy_ground_truth_distance_m'] = round(sim_distance(initial, dummy), 3)
        policy = ReadOnlyV5()
        rclpy.init()
        ros_started = True
        node = GuardedRobot(execute=args.execute_sim)
        for step in range(1, args.max_actions + 1):
            if time.monotonic() - start_time > args.max_seconds:
                report['termination'] = 'GOREV_SURE_SINIRI'
                break
            original = wait_snapshot(node, args.sensor_timeout, after=last_seen)
            seen_before = dict(node.seen_at)
            prediction = policy.predict(original, 'kesif')
            fresh = wait_snapshot(node, args.sensor_timeout, after=seen_before)
            same, metrics = sahne_tutarliligi(original, fresh)
            if not same:
                report['termination'] = 'SAHNE_TUTARSIZ_HAREKET_DURDU'
                break
            pose = fresh['odom']
            if explorer is None:
                explorer = ExplorationMap(initial_pose=pose)
                report['initial_odom'] = pose
            if math.hypot(pose['x'] - explorer.start[0], pose['y'] - explorer.start[1]) > args.max_radius:
                report['termination'] = 'GOREV_CEVRE_SINIRI'
                break
            mapped = explorer.observe(pose, node.scan_message)
            plan, plan_status = explorer.plan(max_radius=args.max_radius)
            entry = {
                'step': step,
                'model_action': prediction['action'],
                'model_confidence': round(prediction['confidence'], 5),
                'model_intent_explore': round(prediction['intent_explore'], 5),
                'robot_odometry_pose': pose,
                'map_metrics': mapped,
                'plan_status': plan_status,
                'navigation_plan': plan,
                'sensor_comparison': metrics,
            }
            report['actions'].append(entry)
            if mapped['known_cells'] <= last_known + 1:
                no_discovery += 1
            else:
                no_discovery = 0
            last_known = mapped['known_cells']
            if prediction['action'] == 'DUR' or prediction['intent_explore'] < 0.95:
                entry['reason'] = 'V5_DUR_VEYA_GOREV_BELIRSIZ'
                report['termination'] = 'VLA_GOREVI_DURDURDU'
                break
            if plan is None:
                entry['reason'] = plan_status
                report['termination'] = 'YENI_ALAN_PLANLANAMADI_GUVENLI_DUR'
                break
            if no_discovery >= 24 or no_forward >= args.max_turns_without_forward:
                entry['reason'] = 'KAPSAMA_VEYA_ILERI_ILERMESI_YOK'
                report['termination'] = 'KESIF_TIKANDI_GUVENLI_DUR'
                break
            angle = float(plan['angular_error_deg'])
            need_turn = abs(angle) > 7.0
            selected = ('SOLA' if angle > 0 else 'SAGA') if need_turn else 'ILERI'
            if selected == 'ILERI' and prediction['action'] != 'ILERI':
                entry['reason'] = 'V5_ILERI_ONGORMUYOR_GUVENLI_DUR'
                report['termination'] = 'VLA_PLAN_UYUSMAZLIGI'
                break
            gate = independent_turn_gate(node, fresh) if need_turn else forward_gate(node, fresh, prediction)
            entry['selected_action'] = selected
            entry['selected_action_source'] = 'HARITA_FRONTIER_DONUSU_VLA_DEGIL' if need_turn else 'V5_ILERI_HARITA_ILE_UYUMLU'
            entry['safety'] = gate
            allowed = gate.get('allowed', gate.get('motion_allowed', False))
            if not allowed and not need_turn:
                entry['rejected_forward_gate'] = gate
                reasons = set(gate.get('reasons', []))
                recoverable = bool(reasons) and reasons <= {'GENIS_ON_LIDAR_YETERSIZ'}
                entry['route_recovery_allowed'] = recoverable
                if recoverable:
                    explorer.reject_goal()
                    entry['temporarily_excluded_heading'] = explorer.reject_forward_heading()
                    alternative, alt_status = explorer.plan(max_radius=args.max_radius)
                    entry['alternative_frontier_status'] = alt_status
                    if alternative is not None and abs(float(alternative['angular_error_deg'])) > 7.0:
                        alternative_gate = independent_turn_gate(node, fresh)
                        entry['alternative_turn_gate'] = alternative_gate
                        if alternative_gate['allowed']:
                            plan = alternative
                            angle = float(plan['angular_error_deg'])
                            selected = 'SOLA' if angle > 0 else 'SAGA'
                            need_turn = True
                            gate = alternative_gate
                            allowed = True
                            entry['navigation_plan'] = plan
                            entry['selected_action'] = selected
                            entry['selected_action_source'] = 'HARITA_ALTERNATIF_GORUS_DONUSU_VLA_DEGIL'
                            entry['safety'] = gate
                            entry['recovery_reason'] = 'ILERI_YONU_GECICI_DISLANDI_ALTERNATIF_ILK_ADIM_SECILDI'
                else:
                    entry['alternative_frontier_status'] = 'GUVENLIK_RED_NEDENI_TOPARLANMAYA_UYGUN_DEGIL'
            if not allowed:
                explorer.reject_goal()
                entry['reason'] = 'BAGIMSIZ_GUVENLIK_KAPISI_RED'
                print('ADIM', step, '| V5:', prediction['action'], '| HARITA:', selected, '| RET:', gate.get('reasons'), flush=True)
                report['termination'] = 'GUVENLIK_KAPISI_DURDURDU'
                break
            if not args.execute_sim:
                entry['reason'] = 'PLAN_MODU_HAREKET_YOK'
                report['termination'] = 'PLAN_HAZIR_HAREKET_YOK'
                print('V5:', prediction['action'], '| Harita:', selected, '| hedef:', plan['goal'], '| yon hatasi:', angle, flush=True)
                break
            before_motion = dict(node.seen_at)
            latest = wait_snapshot(node, min(args.sensor_timeout, 5.0), after=before_motion)
            unchanged, latest_diff = sahne_tutarliligi(fresh, latest)
            entry['last_scene_comparison'] = latest_diff
            if not unchanged:
                report['termination'] = 'HAREKET_ONCESI_SAHNE_DEGISTI'
                break
            final_gate = independent_turn_gate(node, latest) if need_turn else forward_gate(node, latest, prediction)
            entry['last_safety'] = final_gate
            if not final_gate.get('allowed', final_gate.get('motion_allowed', False)):
                report['termination'] = 'HAREKET_ONCESI_GUVENLIK_RED'
                break
            entry['image'] = f'kamera_{step:03d}.png' if step % args.photo_every == 0 else None
            if entry['image'] and not cv2.imwrite(str(folder / entry['image']), latest['frame']):
                raise RuntimeError('Kamera kaydi basarisiz')
            if need_turn:
                target_turn = min(args.max_turn_deg, abs(angle))
                motion = adaptive_turn_sim(node, selected, target_turn, final_gate['required_min_scan_m'], args.turn_speed)
                completed = motion['status'] == 'HEDEF_ACIYA_ULASILDI' and abs(motion['turn_deg'] - target_turn) <= 4.0 and motion['drift_m'] <= 0.06
                no_forward += 1
            else:
                front = node.front_clearance()
                if front is None or front <= 1.80:
                    motion = {'status': 'GENIS_ON_BOSLUK_YETERSIZ', 'progress_m': 0.0}
                    completed = False
                else:
                    target = max(0.12, min(args.forward_step, float(plan['path_length_m']) - 0.20, float(front) - 1.75))
                    motion = adaptive_forward_sim(node, target, args.speed_limit)
                    completed = motion['status'] == 'HEDEF_MESAFE' and 0.09 <= motion['progress_m'] <= target + 0.06
                if completed:
                    no_forward = 0
            entry['motion'] = motion
            entry['completed'] = bool(completed)
            executed += int(bool(completed))
            print('ADIM', step, '| V5:', prediction['action'], '| PLAN:', selected,
                  '|', motion['status'], '| yeni alan:', mapped['known_cells'], '| yol:', plan['path_length_m'], 'm', flush=True)
            if not completed:
                report['termination'] = 'HAREKET_BASARISIZ_GUVENLI_DUR'
                break
            if step % 5 == 0:
                explorer.save(folder, plan['route'])
            last_seen = dict(node.seen_at)
            if step % 5 == 0:
                try:
                    now_pose = model_pose('rescue_ugv', retries=1)
                    entry['dummy_ground_truth_distance_m'] = round(sim_distance(now_pose, dummy), 3)
                    if entry['dummy_ground_truth_distance_m'] <= args.proximity_threshold:
                        report['termination'] = 'DUMMY_YAKINLIK_SIM_GROUND_TRUTH_KAMERA_TESPITI_DEGIL'
                        break
                except Exception as exc:
                    entry['optional_world_evaluation_error'] = str(exc)
        else:
            report['termination'] = 'EYLEM_SINIRINA_ULASILDI'
    except KeyboardInterrupt:
        report['termination'] = 'KULLANICI_DURDURDU'
    except Exception as exc:
        report['termination'] = 'HATA_GUVENLI_DUR'
        report['error'] = type(exc).__name__ + ': ' + str(exc)
        print('HATA:', report['error'], flush=True)
    finally:
        if node is not None:
            try:
                node.emergency_stop()
            finally:
                node.destroy_node()
        if ros_started and rclpy.ok():
            rclpy.shutdown()
        if explorer is not None:
            try:
                explorer.save(folder, (report['actions'][-1].get('navigation_plan') or {}).get('route') if report['actions'] else None)
                report['map_png'] = str(folder / 'kesif_haritasi.png')
                report['map_json'] = str(folder / 'kesif_haritasi.json')
                report['mapped_cells'] = int(np.count_nonzero(np.abs(explorer.log_odds) >= 0.25))
                report['visited_cells'] = int(np.count_nonzero(explorer.visits))
            except Exception as exc:
                report['map_save_error'] = str(exc)
        report['actions_executed'] = executed
        report['vla_forward_actions'] = sum(1 for a in report['actions'] if a.get('completed') and a.get('selected_action_source') == 'V5_ILERI_HARITA_ILE_UYUMLU')
        report['planner_turn_actions'] = sum(1 for a in report['actions'] if a.get('completed') and a.get('selected_action_source') in ('HARITA_FRONTIER_DONUSU_VLA_DEGIL', 'HARITA_ALTERNATIF_GORUS_DONUSU_VLA_DEGIL'))
        report['duration_s'] = round(time.monotonic() - start_time, 2)
        if initial is not None:
            try:
                final_pose = model_pose('rescue_ugv', retries=1)
                report['final_robot_world_pose'] = final_pose
                if dummy is not None:
                    report['final_dummy_ground_truth_distance_m'] = round(sim_distance(final_pose, dummy), 3)
            except Exception as exc:
                report['final_pose_error'] = str(exc)
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        print('SONUC:', report['termination'], '| hareket:', executed,
              '| V5 ileri:', report['vla_forward_actions'], '| harita donusu:', report['planner_turn_actions'], flush=True)
        if report.get('map_png'):
            print('HARITA:', report['map_png'], flush=True)
        print('RAPOR:', report_path, flush=True)
        print('KAZAZEDE GORSEL ALGILAMA HENUZ YOK', flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--execute-sim', action='store_true')
    p.add_argument('--max-actions', type=int, default=120)
    p.add_argument('--max-seconds', type=int, default=900)
    p.add_argument('--max-radius', type=float, default=14.0)
    p.add_argument('--photo-every', type=int, default=5)
    p.add_argument('--sensor-timeout', type=float, default=12.0)
    p.add_argument('--proximity-threshold', type=float, default=1.5)
    p.add_argument('--max-turns-without-forward', type=int, default=7)
    p.add_argument('--speed-limit', type=float, default=0.20)
    p.add_argument('--forward-step', type=float, default=0.38)
    p.add_argument('--turn-speed', type=float, default=0.28)
    p.add_argument('--max-turn-deg', type=float, default=30.0)
    a = p.parse_args()
    if not 1 <= a.max_actions <= 180:
        p.error('max-actions 1..180 araliginda olmali')
    if not 60 <= a.max_seconds <= 1800:
        p.error('max-seconds 60..1800 olmali')
    if not 3 <= a.max_radius <= 15:
        p.error('max-radius 3..15 araliginda olmali')
    if not 1 <= a.photo_every <= 20:
        p.error('photo-every 1..20 araliginda olmali')
    if not 3 <= a.sensor_timeout <= 25:
        p.error('sensor-timeout 3..25 araliginda olmali')
    if not 5 <= a.max_turns_without_forward <= 24:
        p.error('max-turns-without-forward 5..24 araliginda olmali')
    if not 0.06 <= a.speed_limit <= 0.28:
        p.error('speed-limit 0.06..0.28 araliginda olmali')
    if not 0.12 <= a.forward_step <= 0.55:
        p.error('forward-step 0.12..0.55 araliginda olmali')
    if not 0.10 <= a.turn_speed <= 0.35:
        p.error('turn-speed 0.10..0.35 araliginda olmali')
    if not 10 <= a.max_turn_deg <= 35:
        p.error('max-turn-deg 10..35 araliginda olmali')
    run(a)


if __name__ == '__main__':
    main()
