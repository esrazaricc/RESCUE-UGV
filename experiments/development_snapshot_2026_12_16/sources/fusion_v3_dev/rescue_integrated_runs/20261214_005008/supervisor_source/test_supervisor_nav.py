import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import supervisor_nav as sn


class NavigationInterfaceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.args = SimpleNamespace(stack=Path('/tmp'), operation='start', snapshot=Path('/tmp/snapshot'))
        self.request = dict(task_id='check', frame='map', goal=[3., 2., 0.])
        self.task = sn.Task(self.directory, 'check')
        self.grid = np.zeros((60, 80))
        self.terrain = sn.MapGuard(self.grid, .1, [0., 0.], 0.)

    def test_input_requires_map_and_observation_band(self):
        with self.assertRaises(ValueError):
            sn.parse_request(self.request | {'frame': 'odom'})
        with self.assertRaises(ValueError):
            sn.parse_request(self.request | {'goal': [0., 0., float('inf')]})
        with self.assertRaises(ValueError):
            sn.parse_request(self.request | {'victim': {'id': 'a', 'xy': [4., 2.]}})
        self.assertEqual(sn.parse_request(self.request | {'victim': {'id': 'a', 'xy': [5.2, 2.]}})[1],
                         [[5.2, 2.]])

    def test_cancellation_retains_first_timestamp(self):
        self.task.publish(dict(status='PREFLIGHT'))
        timestamp = self.task.cancel()
        self.assertEqual(timestamp, self.task.cancel())
        self.task.publish(dict(status='REACHED_AND_STOPPED'))
        with self.assertRaises(ValueError):
            self.task.cancel()

    def test_verified_abort_replans_and_new_task_completes(self):
        snapshot = dict(pose=[2., 2., 0.], min_clock_ns=100, targets=[])
        option = dict(staging_prefix={'pose': [4., 2., 0.]}, route_hint=[[4., 2., 0.]])
        calls = []

        def fake_live(stack, ref, archive, report, task, execute_sim=False, recovery_plan=False):
            calls.append((execute_sim, recovery_plan))
            if recovery_plan:
                report['status'] = 'PLAN_ONLY_PASSED'
            elif report['task_id'] == 'check':
                report.update(status='STOPPED_REPLAN_REQUIRED', motion_authorized=True, action_status=6,
                              final_idle_verified=True)
                return self.terrain, [2., 2., 0.], 123
            else:
                report.update(status='REACHED_AND_STOPPED', motion_authorized=True, action_status=4)
                return self.terrain, [4., 2., 0.], 500

        with patch.object(sn, 'live', fake_live), patch.object(sn, 'reference_from_snapshot',
                return_value=(snapshot, {})), patch.object(sn, 'mission_report',
                return_value={'alternatives': [option]}):
            report = sn.run(self.args, self.request, self.task)
            self.assertEqual(report['status'], 'STOPPED_ALTERNATIVE_PLANNED')
            self.assertEqual(report['recovery'][0]['goal'], [4., 2., 0.])
            follow = self.request | {'task_id': 'check-recovery', 'goal': report['recovery'][0]['goal']}
            second = sn.run(self.args, follow, sn.Task(self.directory, 'check-recovery'))
            self.assertEqual(second['status'], 'REACHED_AND_STOPPED')
        self.assertEqual(calls, [(True, False), (False, True), (True, False)])

    def test_unverified_stop_blocks_replan(self):
        def failed(stack, ref, archive, report, task, execute_sim):
            report['motion_authorized'] = True
            raise RuntimeError('STOP_OR_TERMINATION_UNVERIFIED')

        with patch.object(sn, 'reference_from_snapshot', return_value=({}, {})), patch.object(
                sn, 'live', failed), patch.object(sn, 'replan') as replan:
            self.assertEqual(sn.run(self.args, self.request, self.task)['status'],
                             'STOP_OR_NAVIGATION_UNVERIFIED')
            replan.assert_not_called()

    def test_arrival_evidence_bindings_and_freshness(self):
        recorded = dict(task_id='check', victim={'id': 'a', 'xy': [5.2, 2.]},
                        status='REACHED_AND_STOPPED', final_pose=[3., 2., 0.], arrival_clock_ns=100)
        view = dict(stamp_ns=200, xy=[5.2, 2.], robot_pose=[3., 2., 0.])
        data = dict(task_id='check', victim_id='a', frame='map', confirmed=True,
                    observations=[view, view | {'stamp_ns': 300}])
        self.assertEqual(sn.observe_arrival(recorded, data)['status'], 'OBSERVATION_CONFIRMED')
        for bad in (data | {'victim_id': 'b'}, data | {'observations': [view, view]},
                    data | {'observations': [view, view | {'stamp_ns': 20_000_000_000}]}):
            with self.assertRaises(ValueError):
                sn.observe_arrival(recorded, bad)


if __name__ == '__main__':
    unittest.main()
