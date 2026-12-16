#!/usr/bin/env python3
"""Offline STOP latch experiment. Never controls ROS, Nav2 or motors.
Caller flags in tests are synthetic, not authenticated live telemetry.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import tempfile
import unittest

ACTIONS = frozenset(('EXPLORE','VERIFY','APPROACH','REPORT','STOP',
                     'CHANGE_VIEWPOINT','REPLAN','NEXT_VICTIM'))
FLAGS = ('operator_stop','health_ok','target_verified','route_verified',
         'reset_requested','stopped_confirmed')

class PersistentShadowGuard:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state = self.directory / 'stop_state.json'

    def review(self, proposal, **flags):
        # Serialized reads and writes across cooperative processes on local Linux FS.
        with (self.directory / 'state.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = json.loads(self.state.read_text())
                valid = (type(state) is dict and set(state) == {'schema','latched'}
                         and type(state['schema']) is int and state['schema'] == 1
                         and type(state['latched']) is bool)
            except (OSError, ValueError):
                valid = False
            latched = state['latched'] if valid else True
            # No automatic unlock on missing/corrupt state or missing/malformed flags.
            if set(flags) != set(FLAGS) or any(type(flags[k]) is not bool for k in FLAGS):
                latched, status = True, 'STOP_REQUIRED_INVALID_INPUT'
            elif flags['operator_stop'] or not flags['health_ok'] or proposal == 'STOP':
                latched, status = True, 'STOP_REQUIRED'
            elif proposal is not None and (type(proposal) is not str or proposal not in ACTIONS):
                latched, status = True, 'STOP_REQUIRED_INVALID_PROPOSAL'
            elif latched:
                if flags['reset_requested'] and flags['stopped_confirmed']:
                    latched, status = False, 'RESET_REVIEW_ONLY'
                else:
                    status = 'STOP_REQUIRED'
            elif proposal is None:
                status = 'ABSTAIN'
            elif proposal == 'APPROACH' and not (flags['target_verified'] and flags['route_verified']):
                status = 'BLOCK_UNVERIFIED_APPROACH'
            elif proposal == 'REPORT' and not flags['target_verified']:
                status = 'BLOCK_UNVERIFIED_REPORT'
            else:
                status = 'REVIEW_ONLY'
            # Atomic state update; never return an unlocked result if persistence fails.
            temp = None
            try:
                with tempfile.NamedTemporaryFile(mode='w', dir=self.directory, delete=False) as f:
                    temp = Path(f.name)
                    json.dump({'schema':1,'latched':latched}, f)
                    f.flush(); os.fsync(f.fileno())
                os.replace(temp, self.state)
                fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
                try: os.fsync(fd)
                finally: os.close(fd)
            except OSError:
                if temp is not None: temp.unlink(missing_ok=True)
                raise
            return {'status':status,'stop_latched':latched,'motion_authorized':False,
                    'shadow_only':True}

class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name); self.g = PersistentShadowGuard(self.path)
    def call(self, proposal='VERIFY', **kwargs):
        f = dict(operator_stop=False,health_ok=True,target_verified=False,
                 route_verified=False,reset_requested=False,stopped_confirmed=False)
        f.update(kwargs); r=self.g.review(proposal, **f)
        self.assertIs(r['motion_authorized'],False); return r
    def unlock(self):
        self.assertEqual(self.call(reset_requested=True,stopped_confirmed=True)['status'],'RESET_REVIEW_ONLY')
    def test_default_locked(self): self.assertTrue(self.call()['stop_latched'])
    def test_restart(self):
        self.unlock(); self.call(operator_stop=True)
        self.g=PersistentShadowGuard(self.path)
        self.assertTrue(self.call('REPLAN')['stop_latched'])
    def test_health(self):
        self.unlock(); self.assertTrue(self.call(health_ok=False)['stop_latched'])
    def test_reset_without_stop(self): self.assertTrue(self.call(reset_requested=True)['stop_latched'])
    def test_stop_overrides_reset(self): self.assertTrue(self.call('STOP',reset_requested=True,stopped_confirmed=True)['stop_latched'])
    def test_operator_overrides_reset(self): self.assertTrue(self.call(operator_stop=True,reset_requested=True,stopped_confirmed=True)['stop_latched'])
    def test_health_overrides_reset(self): self.assertTrue(self.call(health_ok=False,reset_requested=True,stopped_confirmed=True)['stop_latched'])
    def test_three_new_actions_locked(self):
        for a in ('REPLAN','NEXT_VICTIM','CHANGE_VIEWPOINT'): self.assertTrue(self.call(a)['stop_latched'])
    def test_missing_flags(self): self.unlock(); self.assertTrue(self.g.review('VERIFY')['stop_latched'])
    def test_non_boolean(self): self.unlock(); self.assertTrue(self.call(health_ok=1)['stop_latched'])
    def test_corrupt_state(self): self.unlock(); self.g.state.write_text('{broken'); self.assertTrue(self.call()['stop_latched'])
    def test_deleted_state(self): self.unlock(); self.g.state.unlink(); self.assertTrue(self.call()['stop_latched'])
    def test_invalid_proposal(self): self.unlock(); self.assertTrue(self.call('MOVE_NOW')['stop_latched'])
    def test_approach_report(self):
        self.unlock(); self.assertEqual(self.call('APPROACH')['status'],'BLOCK_UNVERIFIED_APPROACH')
        self.assertEqual(self.call('REPORT')['status'],'BLOCK_UNVERIFIED_REPORT')
    def test_reset_review_only(self): self.unlock(); self.assertEqual(self.call()['status'],'REVIEW_ONLY')


def audit(report, out):
    r=json.loads(Path(report).read_text()); assert r['status']=='V4_MASKED_ONNX_SHADOW_COMPLETE'
    assert r['motion_authorized'] is False and r['health_telemetry_available'] is False
    out=Path(out); out.mkdir(parents=True,exist_ok=False)
    g=PersistentShadowGuard(out/'shadow_state'); rows=[]
    for row in r['rows']:
        # Replay has no live health or stop confirmation. Do not fabricate them.
        result=g.review(row['proposal'],operator_stop=False,health_ok=False,
                        target_verified=False,route_verified=False,reset_requested=False,stopped_confirmed=False)
        assert result['stop_latched'] and not result['motion_authorized']
        rows.append({'row':row['row'],'proposal':row['proposal'],**result})
        g=PersistentShadowGuard(out/'shadow_state')
    assert rows
    result={'status':'PERSISTENT_SHADOW_REPLAY_PASS','rows':rows,'unique_joint_inputs':r['unique_joint_inputs'],
            'reopened_state_each_row':True,'live_stop_verified':False,'motion_authorized':False,'deployment_ready':False}
    (out/'REPORT.json').write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2)); print(result['status'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true');p.add_argument('--report');p.add_argument('--out');a=p.parse_args()
    if a.self_test:
        r=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
        if not r.wasSuccessful(): raise SystemExit(1)
        print('PERSISTENT_SHADOW_SELFTEST_PASS',r.testsRun)
    elif a.report and a.out: audit(a.report,a.out)
    else: p.error('--self-test or --report and --out required')
