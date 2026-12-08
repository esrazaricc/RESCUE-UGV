"""Post-run evaluator only. Never imported by mission.py; no GT input to policy."""
import json,math,re,sys,xml.etree.ElementTree as ET
from pathlib import Path

def evaluate(report,pose_log,world):
    r=json.loads(Path(report).read_text());o={'evaluation_only':True,'task_success_verified':False,'reason':'No candidate report'}
    if not r.get('final_stationary'):return o
    text=Path(pose_log).read_text();m=re.search(r'Pose \[ XYZ \(m\) \] \[ RPY \(rad\) \]:\s*\[([^\]]+)\]\s*\[([^\]]+)\]',text)
    if not m:return dict(o,reason='Gazebo pose parse failed')
    p=list(map(float,m[1].split()));angles=list(map(float,m[2].split()));
    if r.get('initial_odom_pose') is not None and r.get('final_odom_pose') is not None:
        from recovery import motion_audit
        initial=list(map(float,ET.parse(world).find("world/model[@name='rescue_ugv']/pose").text.split()))
        o['motion_audit']=motion_audit([initial[0],initial[1],initial[5]],r['initial_odom_pose'],r['final_odom_pose'],[p[0],p[1],angles[2]])
    if not r.get('victim_candidate'):return o
    c=r['victim_candidate'];mx,my,myaw=c['robot_map_pose'];tx,ty=c['map_xy_estimate'];a=angles[2]-myaw;dx,dy=tx-mx,ty-my;est=[p[0]+math.cos(a)*dx-math.sin(a)*dy,p[1]+math.sin(a)*dx+math.cos(a)*dy]
    rows=[]
    for v in ET.parse(world).findall('world/model'):
        if not v.attrib['name'].startswith('victim_'):continue
        xy=list(map(float,v.findtext('pose').split()))[:2];rows.append({'name':v.attrib['name'],'model_origin_xy':xy,'estimate_error_to_model_origin_m':math.dist(est,xy),'robot_distance_to_model_origin_m':math.dist(p[:2],xy)})
    if not rows:return dict(o,reason='No static victim model origins')
    return dict(o,reason='Candidate compared to model origins after mission; not verified visibility, exact surface distance or collision-free success',estimated_world_xy=est,robot_final_world_xy=p[:2],nearest=min(rows,key=lambda x:x['estimate_error_to_model_origin_m']),all_victims=rows)
if __name__=='__main__':
    try:o=evaluate(*sys.argv[1:4])
    except Exception as e:o={'evaluation_only':True,'task_success_verified':False,'error':repr(e)}
    Path(sys.argv[4]).write_text(json.dumps(o,indent=2));print('POSTRUN_EVALUATION',json.dumps(o),flush=True)
