"""Only tighten the actual FollowPath goal checker in an isolated simulation."""
import copy, hashlib, json, math, re, subprocess
from pathlib import Path
import yaml

CHECKER='general_goal_checker'
PARAM=CHECKER+'.xy_goal_tolerance'
TARGET=.10

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def child(node,key):
    need(isinstance(node,yaml.MappingNode),'EXPECTED_YAML_MAPPING '+key)
    matches=[v for k,v in node.value if isinstance(k,yaml.ScalarNode) and k.value==key]
    need(len(matches)==1,'EXPECTED_SINGLE_YAML_KEY '+key)
    return matches[0]

def prepare(source,destination):
    raw=source.read_text(); doc=yaml.safe_load(raw)
    params=doc['controller_server']['ros__parameters']
    need(CHECKER in params.get('goal_checker_plugins',[]),'EXPECTED_FOLLOWPATH_CHECKER_NOT_LISTED')
    checker=params[CHECKER]
    need(checker.get('plugin') in ('nav2_controller::SimpleGoalChecker','nav2_controller::StoppedGoalChecker'),'UNEXPECTED_GOAL_CHECKER_PLUGIN')
    old=checker['xy_goal_tolerance']
    need(type(old) in (int,float) and math.isfinite(old) and old>TARGET,'OLD_XY_TOLERANCE_ALREADY_TIGHT_OR_INVALID '+repr(old))
    tree=yaml.compose(raw)
    scalar=tree
    for key in ('controller_server','ros__parameters',CHECKER,'xy_goal_tolerance'):
        scalar=child(scalar,key)
    need(isinstance(scalar,yaml.ScalarNode) and scalar.tag in ('tag:yaml.org,2002:float','tag:yaml.org,2002:int'),'EXPECTED_NUMERIC_SCALAR')
    modified=raw[:scalar.start_mark.index]+'0.10'+raw[scalar.end_mark.index:]
    expected=copy.deepcopy(doc);expected['controller_server']['ros__parameters'][CHECKER]['xy_goal_tolerance']=TARGET
    need(yaml.safe_load(modified)==expected,'UNEXPECTED_YAML_CHANGE')
    with destination.open('x') as f: f.write(modified)
    proof={'source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'copy_sha256':hashlib.sha256(destination.read_bytes()).hexdigest(),'parameter':PARAM,'old_xy_m':old,'new_xy_m':TARGET,'yaw_unchanged':checker.get('yaw_goal_tolerance'),'stateful_unchanged':checker.get('stateful'),'motion_authorized':False}
    (destination.parent/'ARRIVAL_CONFIG.json').write_text(json.dumps(proof,indent=2))
    print('ARRIVAL_CONFIG_PASS',json.dumps(proof),flush=True)
    return destination

def verify_live(out):
    p=subprocess.run(['ros2','param','get','/controller_server',PARAM],capture_output=True,text=True,timeout=15)
    m=re.fullmatch(r'\s*Double value is:\s*([0-9.eE+\-]+)\s*',p.stdout)
    need(p.returncode==0 and m and math.isclose(float(m.group(1)),TARGET,abs_tol=1e-8),'LIVE_XY_TOLERANCE_NOT_VERIFIED '+repr((p.returncode,p.stdout,p.stderr)))
    (out/'ARRIVAL_LIVE.json').write_text(json.dumps({'param':PARAM,'value_m':float(m.group(1)),'motion_authorized':False},indent=2))
    print('ARRIVAL_LIVE_PASS',PARAM,TARGET,flush=True)
