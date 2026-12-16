"""Single simulation waypoint, original world. No victim arrival claim."""
import json,math,re,sys,subprocess
from pathlib import Path
import numpy as np
from reach import idx,O,R,N,masks,area
from go import path_ok

def parse(text):
    for block in re.split(r'(?m)^\s*pose\s*\{',text):
        if not re.search(r'name:\s*"rescue_ugv"',block):continue
        position=re.search(r'position\s*\{([^}]*)\}',block)
        if position:
            vals=dict(re.findall(r'([xyz]):\s*([-+.0-9Ee]+)',position.group(1)))
            if 'x' in vals and 'y' in vals:
                return [float(vals['x']),float(vals['y'])]
    raise ValueError('No rescue_ugv model in Gazebo pose stream')

def truth(world):
    for topic in ('pose/info','dynamic_pose/info'):
        try:
            resp=subprocess.run(['gz','topic','-e','-t',f'/world/{world}/{topic}','-n','1'],timeout=6,text=True,capture_output=True,check=True)
            return parse(resp.stdout)
        except (ValueError,subprocess.SubprocessError):pass
    raise ValueError('GZ_POSE_UNAVAILABLE')

def select(d):
    raw=(d/'enkaz.pgm').read_bytes().split(b'\n',3)[3]
    grid=(np.frombuffer(raw,'u1').reshape(N,N)[::-1]==0).astype(np.int8)*100
    robot=list(map(float,(d/'origin.txt').read_text().split()))
    report=json.loads((d/'reach.json').read_text())['victim_02']
    target=report['target']
    point=(-10.025,-5.525)
    if math.dist(robot[:2],[-12.77,-1.19])>.03 or math.dist(target,[-11.78,-9.341])>.03:
        raise ValueError('SCENE_MISMATCH')
    reachable,stop=masks(grid,robot)
    g=[*point,math.atan2(target[1]-point[1],target[0]-point[0])]
    m=(grid,(O,O),R)
    ok=reachable[idx(*point)] and stop[idx(*point)] and area(*m,robot)=='FREE'
    if not ok or path_ok(m,[robot[:2],point],g)!='FREE': raise ValueError('STATIC_CORRIDOR_REJECTED')
    return robot,target,g

def main(d,world,mode):
    start,t,g=select(d)
    print('INTERMEDIATE_ONLY',g,'distance_to_victim',round(math.dist(t,g[:2]),3))
    data=dict(target=t,waypoint=g,arrival_verified=False)
    def save():
        (d/'result.json').write_text(json.dumps(data,indent=2))
    def probe(label,execute):
        p=truth(world)
        if math.dist(p,start[:2])>.1:raise ValueError('START_MISMATCH')
        folder=d/label
        cmd=[sys.executable,'-u','stage_go.py',*map(str,t),'--out',str(folder),'--waypoint',*map(str,g)]
        if execute:cmd.append('--execute-sim')
        subprocess.run(cmd,check=False)
        data[label]=json.loads((folder/'result.json').read_text());save()
        return data[label]['result']
    if probe('plan',False)!='PLAN_OK':return 1
    if mode=='plan':return 0
    if input('Ara nokta testi. Hareket icin GIT yaz > ').strip()!='GIT':return 0
    result=probe('motion',True)
    p=truth(world)
    data.update(gazebo_xy=p,remaining_world_m=round(math.dist(p,t),3),
                waypoint_error_m=round(math.dist(p,g[:2]),3))
    data['intermediate_xy_verified']=result=='WAYPOINT_ODOM_STOPPED' and data['waypoint_error_m']<=.2
    save()
    print('WORLD_CHECK',json.dumps({k:v for k,v in data.items() if k not in ('plan','motion')}))
    return 0 if data['intermediate_xy_verified'] else 1
if __name__=='__main__':sys.exit(main(Path(sys.argv[1]),sys.argv[2],sys.argv[3]))
