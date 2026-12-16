#!/usr/bin/env python3
"""Recorded V5/VLA -> Sevde FSM v1 audit. No ROS, motor, or real supervisor calls."""
import argparse
import copy
import hashlib
import json
import math
import tempfile
from pathlib import Path
from sevde_mission_vla.policy.fsm import MissionFSM
from sevde_mission_vla.integration.mock_supervisor import MockSupervisor
from sevde_mission_vla.policy.evidence import validate_transition_input

ACTIONS = ('EXPLORE', 'VERIFY', 'APPROACH', 'REPORT', 'STOP')
MISSION = 'rescue-v5-fsm-offline-v1'

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read(p):
    return json.loads(Path(p).read_text())

def save(p, obj):
    Path(p).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def build(r):
    need(r['status']=='V5_MASKED_SHADOW_COMPLETE', 'unexpected report status')
    for k in ('registration_validated','persistent_identity_validated','target_selection_validated','health_telemetry_available','motion_authorized','deployment_ready'):
        need(r[k] is False, 'unexpected authority: '+k)
    g=r['guard']
    need(g['shadow_only'] is True and g['motion_authorized'] is False and g['stop_latched'] is True and g['status']=='STOP_REQUIRED', 'upstream shadow guard')
    t=r['stamp_ns']; need(type(t) is int and t>0,'stamp')
    p=r['packet']; v=r['v5']; proposal=v['proposal']
    need(p['schema']=='rescue_v5_memory_partial_v1' and p['stamp_ns']==t,'packet identity')
    need(p['registration_validated'] is False and p['persistent_identity_validated'] is False and p['motion_authorized'] is False,'packet authority')
    slots=p['slots']
    need(len(slots)==v['active_slots']==p['active_slots'],'slot count')
    need(all(s['persistent_target_id'] is None and s['map_position'] is None and s['motion_authorized'] is False for s in slots),'unverified target promoted')
    logits=v['action_logits']; need(len(logits)==5 and all(type(x) in (float,int) and math.isfinite(x) for x in logits),'logits')
    need(proposal is None or proposal==ACTIONS[max(range(5),key=logits.__getitem__)],'proposal mismatch')
    # All stamps refer to the recorded replay envelope, not fresh live telemetry.
    # False means unverified/not available here, not a diagnosed physical fault.
    # No victim IDs, route ACKs, or successful stop/arrival evidence invented.
    d=dict(schema_version='1.0',mission_id=MISSION,stamp_ns=t,
        vla=dict(proposed_action=proposal,score_available=proposal is not None,action_valid=proposal is not None,target_id=None,stamp_ns=t),
        safety=dict(stop_requested=False,stop_latched=True,sensors_healthy=False,localization_valid=False,stationary_confirmed=False,stamp_ns=t),
        navigation=dict(status='UNKNOWN',route_failed=False,obstacle_detected=False,arrival_verified=False,cancel_confirmed=False,safe_stop_confirmed=False,target_id=None,route_id=None,stamp_ns=t),
        perception=dict(target_id=None,identity_validated=False,victim_verified=False,viewpoint_insufficient=False,alternative_viewpoint_available=False,target_location_validated=False,stamp_ns=t),
        mission=dict(phase='IDLE',active_target_id=None,candidates=[],stamp_ns=t),
        history=dict(previous_action=None,previous_result='UNKNOWN',reported_targets=[],report_ack=dict(confirmed=False,target_id=None,event_id=None),stamp_ns=t))
    validate_transition_input(d)
    return d

def check_stop(o, reason):
    need(o['decision']=='STOP' and o['reason_code']==reason and o['stop_latched'] is True and o['motion_authorized'] is False and o['requires_supervisor_approval'] is True,'STOP invariant: '+repr(o))

def audit(r, out):
    data=build(r)
    f=MissionFSM(MISSION, out/'stop.sqlite3')
    dec=f.evaluate(data); first=dec.to_dict(); check_stop(first,'STOP_LATCH_ACTIVE')
    # Reopen same DB, show it persists; removing upstream flag is a test-only
    # counterfactual. No live reset, no mutation of the original guard.
    reopened=MissionFSM(MISSION,out/'stop.sqlite3')
    need(reopened.stop_latched is True,'persistent latch lost')
    test=copy.deepcopy(data); test['safety']['stop_latched']=False
    second=reopened.evaluate(test).to_dict(); check_stop(second,'STOP_LATCH_ACTIVE')
    # Separate disposable DB proves missing health alone blocks the proposal.
    third=MissionFSM(MISSION,out/'missing_health_test.sqlite3').evaluate(test).to_dict()
    check_stop(third,'UNHEALTHY_SENSORS')
    mock=MockSupervisor(); mock_status=mock.observe(dec); mock_start=mock.start()
    need(mock_status['simulated'] is True and mock_status['stop_latched'] is True and mock_start['accepted'] is False and mock_start['motion_authorized'] is False,'mock authority')
    save(out/'FSM_INPUT.json',data)
    return dict(status='V5_SEVDE_FSM_SHADOW_PASS',mode='recorded_replay_only',stamp_ns=r['stamp_ns'],vla_proposal=r['v5']['proposal'],active_perception_slots=r['v5']['active_slots'],eligible_persistent_targets=0,decision=first,persistence_test_only=second,missing_health_test_only=third,mock_supervisor_status=mock_status,mock_start=mock_start,live_health_verified=False,live_stop_verified=False,registration_validated=False,temporal_continuity_validated=False,motion_authorized=False,deployment_ready=False)

def selftest():
    r=dict(status='V5_MASKED_SHADOW_COMPLETE',stamp_ns=313000000000,guard=dict(status='STOP_REQUIRED',shadow_only=True,motion_authorized=False,stop_latched=True),v5=dict(proposal='VERIFY',active_slots=1,action_logits=[-2,4,1,-1,-2]),packet=dict(schema='rescue_v5_memory_partial_v1',stamp_ns=313000000000,registration_validated=False,persistent_identity_validated=False,motion_authorized=False,active_slots=1,slots=[dict(persistent_target_id=None,map_position=None,motion_authorized=False)]))
    for k in ('registration_validated','persistent_identity_validated','target_selection_validated','health_telemetry_available','motion_authorized','deployment_ready'):r[k]=False
    with tempfile.TemporaryDirectory() as tmp:
        audit(r,Path(tmp))
    for section,key,value in [('packet','registration_validated',True),('guard','stop_latched',False),('v5','proposal','APPROACH')]:
        x=copy.deepcopy(r);x[section][key]=value
        try: build(x)
        except ValueError: pass
        else: raise AssertionError('bad evidence accepted: '+key)
    print('FSM_ADAPTER_SELFTEST_PASS')

def main():
    p=argparse.ArgumentParser();p.add_argument('--self-test',action='store_true')
    for k in ('shadow','perception','plan','out'):p.add_argument('--'+k)
    a=p.parse_args();selftest()
    if a.self_test:return
    if not all(getattr(a,k) for k in ('shadow','perception','plan','out')):p.error('all four paths required')
    r=read(a.shadow); perception=read(a.perception); plan=read(a.plan)
    need(sha(a.perception)==r['v5_report_sha256'],'perception report hash mismatch')
    need(perception['sensor_sha256']==r['sensor_sha256'] and perception['stamp_ns']==r['stamp_ns'],'sensor evidence mismatch')
    need(perception['status']=='V5_SNAPSHOT_COMPARISON_COMPLETE' and perception['motion_authorized'] is False,'perception status')
    need(plan['status']=='PLAN_ONLY_PASSED' and plan['motion_authorized'] is False and plan['victim'] is None,'expected exploration plan-only evidence')
    need(bool(plan['checks']) and all(c['accepted'] is True for c in plan['checks']),'plan checks')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    result=audit(r,out)
    # Historical plan evidence is deliberately NOT converted into a current
    # route acknowledgement: it is separate in time and not victim-specific.
    result['historical_plan_only']=dict(task_id=plan['task_id'],status=plan['status'],goal=plan['goal'],used_as_live_route_ack=False,sha256=sha(a.plan))
    result['input_hashes']=dict(shadow=sha(a.shadow),perception=sha(a.perception))
    save(out/'REPORT.json',result);print(json.dumps(result,indent=2,allow_nan=False));print(result['status'])

if __name__=='__main__': main()
