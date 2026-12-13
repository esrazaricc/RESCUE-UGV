"""Deterministic benchmark and regressions. Run with Python unittest."""
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.sparse.csgraph import dijkstra

from exploration_memory import ExplorationMemory
from frontier_selector import mission_report, propose, snapshot_report
from information_gain import gain
from mission_graph_policy import graph_plans
from rescue_mission_plan import clearance, graph
from target_priority import Target
from traversability import Footprint, Traversability, project_aerial_floor


R = np.eye(2)
BODY = Footprint(.92, .42)
REG = {'world_from_map': {'xy_m': [0., 0.], 'yaw_deg': 0.}}


def cell_pose(row, col, heading=0.):
    return [(col + .5) * .1, (row + .5) * .1, heading]


def run(grid, pose, **kwargs):
    return propose(grid, .1, [0., 0.], R, pose, BODY,
                   route_clearance_m=0., stop_clearance_m=.32, **kwargs)


def narrow_scene():
    grid = np.full((48, 88), 100)
    grid[5:43, 4:27] = 0
    grid[20:27, 27:58] = 0
    grid[5:43, 58:79] = 0
    grid[5:43, 79:84] = -1
    return grid, cell_pose(23, 14)


def branch_scene():
    grid = np.full((66, 85), 100)
    grid[10:55, 12:57] = 0
    grid[10:55, 57:69] = -1
    grid[10:23, 57:69] = 100
    grid[42:55, 57:69] = 100
    grid[5:18, 22:45] = 0
    grid[1:5, 22:45] = -1
    return grid, cell_pose(34, 27)


def victim_scene():
    grid = np.full((84, 118), 100)
    grid[5:79, 5:108] = 0
    grid[5:79, 41:49] = 100
    pose = cell_pose(40, 33)
    targets = [Target('near_obstructed', tuple(cell_pose(40, 52)[:2]), .99),
               Target('reachable', tuple(cell_pose(66, 25)[:2]), .82)]
    return grid, pose, targets


def benchmark():
    grid, pose = narrow_scene()
    result = run(grid, pose, sensor_range_m=1.8)
    is_free = grid == 0
    disk = is_free & (clearance(is_free, .1) >= math.hypot(.46, .21))
    source = np.ravel_multi_index((23, 14), grid.shape)
    distance = dijkstra(graph(disk, np.ones_like(grid), .1), indices=source).reshape(grid.shape)
    branch, start = branch_scene()
    memory = ExplorationMemory(radius_m=1.)
    first = run(branch, start, memory=memory, sensor_range_m=2.5)
    goal = first['alternatives'][0]['pose'][:2]
    memory.record(goal, 'stalled', first['alternatives'][0]['site_revision'])
    second = run(branch, start, memory=memory, sensor_range_m=2.5)
    next_goal = second['alternatives'][0]['pose'][:2]
    victims, start, targets = victim_scene()
    ordered = run(victims, start, targets=targets)['targets']
    hall = np.zeros((80, 260), dtype=np.int16)
    hall[:, 220:] = -1
    row = dict(frame_local_id='A01', candidate_map_xy_m=[30., 4.],
               world_xy_m=[30., 4.], confidence=.9)
    args = (hall, .1, [0., 0.], R, [3., 4., 0.], [row])
    baseline, _ = graph_plans(*args, REG, {})
    new = mission_report(*args)
    reverse = Traversability(grid, .1, [0., 0.], R, cell_pose(23, 40), BODY)
    return {
        'narrow_corridor_disk_reaches_far_room': bool(np.isfinite(distance[23, 68])),
        'narrow_corridor_heading_reaches_far_room': bool(result['alternatives']),
        'narrow_first_view_gain_cells': result['alternatives'][0]['information_gain']['new_unknown_cells'],
        'narrow_return_route_exists': bool(np.isfinite(reverse.costs[0, 23, 14])),
        'stalled_without_memory_reselects': run(branch, cell_pose(34, 27), sensor_range_m=2.5
            )['alternatives'][0]['pose'][:2] == goal,
        'stalled_with_memory_separation_m': round(math.dist(goal, next_goal), 3),
        'nearest_victim_baseline': min(targets, key=lambda t: math.dist(t.xy, start[:2])).id,
        'reachability_rank_first': ordered[0]['id'],
        'remote_hall_current_graph_goals': sum(len(row['goals']) for row in baseline),
        'remote_hall_module_destinations': len(new['alternatives']),
        'remote_hall_module_verified_prefixes': sum(a['staging_prefix'] is not None for a in new['alternatives']),
    }


class ExplorationTests(unittest.TestCase):
    def test_comparison(self):
        r = benchmark()
        self.assertFalse(r['narrow_corridor_disk_reaches_far_room'])
        self.assertTrue(r['narrow_corridor_heading_reaches_far_room'])
        self.assertTrue(r['narrow_return_route_exists'])
        self.assertGreaterEqual(r['stalled_with_memory_separation_m'], 1.)
        self.assertTrue(r['stalled_without_memory_reselects'])
        self.assertEqual(r['reachability_rank_first'], 'reachable')
        self.assertEqual(r['nearest_victim_baseline'], 'near_obstructed')
        self.assertGreater(r['remote_hall_current_graph_goals'], 0)
        self.assertGreater(r['remote_hall_module_verified_prefixes'], 0)

    def test_corridor_dimensions_and_turn(self):
        grid, _ = narrow_scene()
        aligned = Traversability(grid, .1, [0., 0.], R, cell_pose(23, 40), BODY)
        crosswise = Traversability(grid, .1, [0., 0.], R, cell_pose(23, 40, math.pi / 2), BODY)
        self.assertTrue(np.isfinite(aligned.costs[0, 23, 15]))
        self.assertFalse(np.isfinite(aligned.costs[2, 23, 40]))
        self.assertEqual(crosswise.start_reason, 'START_UNSUPPORTED')
        reverse = aligned.route((0, 23, 15))
        self.assertLess(reverse[1][0], reverse[0][0])

    def test_aerial_floor_is_hint_only(self):
        grid, pose = narrow_scene()
        floor = grid == -1
        plain = run(grid, pose, sensor_range_m=1.8)
        fused = run(grid, pose, aerial_floor=floor, sensor_range_m=1.8)
        self.assertEqual(plain['diagnostics']['reachable_cells'], fused['diagnostics']['reachable_cells'])
        a, b = plain['alternatives'][0], fused['alternatives'][0]
        self.assertEqual(a['pose'], b['pose'])
        self.assertGreater(b['information_gain']['weighted_gain'], a['information_gain']['weighted_gain'])
        self.assertTrue(all(p[0] < 7.9 for p in b['route_hint']))
        aerial_obstacles = np.zeros(grid.shape, bool)
        aerial_obstacles[:, 44] = True
        cut = run(grid, pose, aerial_floor=floor, aerial_obstacles=aerial_obstacles, sensor_range_m=1.8)
        self.assertFalse(cut['alternatives'])
        self.assertEqual(cut['diagnostics']['ground_free_veto_cells'], 7)

    def test_occlusion(self):
        grid, pose = narrow_scene()
        grid[:, 69:71] = 100
        self.assertEqual(run(grid, pose, sensor_range_m=1.8)['alternatives'], [])
        terrain = Traversability(grid, .1, [0., 0.], R, pose, BODY)
        self.assertEqual(gain(terrain, (23, 67), 4.)['new_unknown_cells'], 0)

    def test_memory_revision_and_expiry(self):
        m = ExplorationMemory()
        xy = [2., 3.]
        m.record(xy, 'stalled', 'r1')
        self.assertIsNone(m.exclusion(xy, 'r2'))
        self.assertTrue(m.stalled('r1'))
        for _ in range(3):
            m.advance()
        self.assertIsNone(m.exclusion(xy, 'r1'))
        m.record(xy, 'observed', 'r1')
        self.assertEqual(m.exclusion(xy, 'r1'), 'observed')
        self.assertIsNone(m.exclusion(xy, 'r2'))

    def test_repeated_destination_does_not_break_transit(self):
        grid, pose = narrow_scene()
        m = ExplorationMemory()
        m.record([4.05, 2.35], 'observed', 'stable')
        result = run(grid, pose, memory=m, revision='stable', sensor_range_m=1.8)
        self.assertTrue(result['alternatives'])
        self.assertTrue(any(abs(p[0] - 4.05) < .01 for p in result['alternatives'][0]['route_hint']))

    def test_rigid_transform(self):
        grid, pose = narrow_scene()
        rotation = np.array([[0., -1.], [1., 0.]])
        origin = np.array([-42., 25.])
        turned = [*(rotation @ pose[:2] + origin), math.pi / 2]
        a = run(grid, pose, sensor_range_m=1.8)
        b = propose(grid, .1, origin, rotation, turned, BODY, sensor_range_m=1.8,
                    route_clearance_m=0., stop_clearance_m=.32)
        self.assertEqual(a['diagnostics']['reachable_cells'], b['diagnostics']['reachable_cells'])
        np.testing.assert_allclose(rotation @ a['alternatives'][0]['pose'][:2] + origin,
                                   b['alternatives'][0]['pose'][:2])

    def test_target_uncertainty_eliminates_stop_band(self):
        grid, pose, targets = victim_scene()
        uncertain = Target('wide', targets[1].xy, .9, .4)
        result = run(grid, pose, targets=[uncertain])
        self.assertEqual(result['targets'][0]['status'], 'NO_REACHABLE_OBSERVATION_STOP')

    def test_validation_and_clean_json(self):
        grid, pose = narrow_scene()
        with self.assertRaises(ValueError):
            run(grid, pose, aerial_floor=grid)
        grid[23, 14] = 100
        r = run(grid, pose)
        self.assertEqual(r['diagnostics']['reason'], 'START_UNSUPPORTED')
        json.dumps(r, allow_nan=False)

    def test_unrelated_map_change_does_not_clear_stalled_site(self):
        grid, pose = branch_scene()
        memory = ExplorationMemory()
        first = run(grid, pose, memory=memory, sensor_range_m=2.5)
        option = first['alternatives'][0]
        memory.record(option['pose'][:2], 'stalled', option['site_revision'])
        grid[65, 84] = -1
        updated = run(grid, pose, memory=memory, sensor_range_m=2.5)
        self.assertNotEqual(updated['map_revision'], first['map_revision'])
        alternative = updated['alternatives'][0]
        self.assertGreaterEqual(math.dist(option['pose'][:2], alternative['pose'][:2]), .55)
        self.assertEqual(alternative['reason'], 'ALTERNATIVE_AFTER_FAILED_PROGRESS')

    def test_snapshot_format_from_current_mission(self):
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory)
            capture = snapshot / 'capture'
            capture.mkdir()

            def save(folder, name, content):
                (folder / name).write_text(json.dumps(content))

            save(capture, 'MAP_REPORT.json', dict(map_chassis_xyz=[3., 4., 0.],
                 map_chassis_quat=[0., 0., 0., 1.]))
            grid = np.zeros((80, 100), dtype=np.int16)
            grid[:, 75:] = -1
            np.savez(capture / 'SLAM_MAP.npz', grid=grid, resolution=.1,
                     origin_xyz=[0., 0., 0.], origin_quaternion=[0., 0., 0., 1.])
            depth = np.full((20, 20), .60)
            depth[:10] = .15
            np.savez(capture / 'sample.npz', depth=depth)
            camera = dict(intrinsics=[15., 15., 10., 10.],
                          target_from_optical_quaternion_xyzw=[0., 0., 0., 1.],
                          target_from_optical_translation_m=[7.6, 4., 0.])
            sample = dict(target_frame='world', skew_ms=0, file='sample.npz',
                          stamps_ns={'depth': 42}, cameras={'depth': camera})
            save(capture, 'AERIAL_CANDIDATES_V1.json', dict(samples=[sample]))
            save(snapshot, 'REGISTRATION_GEOMETRY_V1_REPORT.json', dict(
                status='GEOMETRY_CANDIDATE', ground_truth_used=False, aerial_stamp_ns=42,
                world_from_map={'xy_m': [0., 0.], 'yaw_deg': 0.}))
            save(snapshot, 'SNAPSHOT_CHECK.json', dict(
                map_unchanged=True, clock_brackets_aerial=True,
                pose_endpoint_delta_m=0., pose_endpoint_delta_deg=0.))
            save(snapshot, 'AERIAL_MAP_PREVIEW.json', dict(
                status='PROVISIONAL_ONLY', aerial_stamp_ns=42,
                candidates=[dict(frame_local_id='A01', candidate_map_xy_m=[9., 4.])]))
            report = snapshot_report(snapshot)
            self.assertTrue(report['alternatives'])
            self.assertFalse(report['motion_authorized'])
            self.assertGreater(report['diagnostics']['aerial_floor_hint_cells'], 0)
            self.assertIsNone(report['targets'][0]['confidence'])
            json.dumps(report, allow_nan=False)

    def test_project_aerial_floor(self):
        g = np.full((3, 3), -1)
        layer = {'lo': np.array([.05, .05]), 'free': np.eye(3, dtype=bool), 'vals': g}
        np.testing.assert_array_equal(project_aerial_floor(layer, g, .1, [0., 0.], R, .1),
                                      layer['free'])


if __name__ == '__main__':
    print(json.dumps(benchmark(), indent=2, allow_nan=False))
