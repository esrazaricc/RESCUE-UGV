import json,math,re,sys,subprocess
from pathlib import Path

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

from datetime import datetime
from evidence import capture

def probe(folder,c,p,execute,initial,origin):
    cmd=[sys.executable,'-u','mission.py',*map(str,c['target']),'--out',str(folder),
         '--waypoint',*map(str,c['goal']),'--expected-start',*map(str,p)]
    if initial:cmd.append('--initial')
    if execute:cmd.append('--execute-sim')
    elif origin:cmd+=['--plan-from',*map(str,origin)]
    rc=subprocess.run(cmd).returncode
    result=json.loads((folder/'result.json').read_text())
    if rc and result['result'] in ('PLAN_OK','POSE_ODOM_STOPPED'):raise RuntimeError('LEG_PROCESS_FAILED')
    return result

def validate(cases):
    if [c['id'] for c in cases]!=['victim_01','victim_02','victim_03']:raise ValueError('IDENTITY')
    for i,c in enumerate(cases):
        t,g=c['target'],c['goal']
        if len(t)!=2 or len(g)!=3 or not all(map(math.isfinite,t+g)) or abs(math.dist(t,g[:2])-2)>.001:raise ValueError('GEOMETRY')
        if any(math.dist(t,b['target'])<1 for b in cases[:i]):raise ValueError('DUPLICATE')

def main(d,world,mode):
    scene=json.loads((d/'scene.json').read_text())
    cases=scene['targets']
    validate(cases)
    if world!=scene['world'] or mode not in ('plan','--execute-sim'):raise ValueError('SCENE')
    execute=mode=='--execute-sim'
    data=dict(source='SDF_FIXTURE',mode=mode,confirmed=0,visits=[],result='RUNNING')
    def save():
        tmp=d/'status.tmp'
        tmp.write_text(json.dumps(data,indent=2,allow_nan=False))
        tmp.replace(d/'result.json')
    def finish(reason,rc):
        data['result']=reason
        save()
        print('MULTI_SUMMARY',reason,data['confirmed'],'/ 3',flush=True)
        return rc
    with (d/'alerts.jsonl').open('x') as alerts:
        save()
        try:
            if math.dist(truth(world),scene['start'])>.1:raise ValueError('START_MISMATCH')
            origin=None
            approved=False
            for c in cases:
                name,t,g=c['id'],c['target'],c['goal']
                folder=d/name
                folder.mkdir()
                row=dict(**c,status='PLANNING')
                data['visits'].append(row)
                save()
                p=truth(world)
                if origin is None and math.dist(p,scene['start'])>.1:raise ValueError('START_CHANGED')
                print('HEDEF',name,'map',t,flush=True)
                def approve():
                    nonlocal approved
                    if not approved:
                        save()
                        approved=input('Üç kazazedeli deneyi başlatmak için GIT yaz > ').strip()=='GIT'
                    return approved
                def plan_view(start,prior,prefix):
                    for k,point in enumerate([c['goal']]+c.get('alternatives',[])):
                        candidate=dict(c,goal=point)
                        print('BAKIŞ ADAYI',k+1,point)
                        result=probe(folder/(prefix+str(k)),candidate,start,False,origin is None,prior)
                        row.setdefault('attempts',[]).append(dict(point=point,result=result))
                        if result['result']!='NO_VALID_GOAL' or result['sent']!=0:break
                    return candidate,result
                if c.get('via'):
                    if origin is None or data['visits'][-2]['status'] not in ('CONFIRMED','REVIEW','PLAN_OK'):
                        return finish('HALT SOUTH_START',1)
                    row['status']='BEND'
                    row['segments']=[]
                    prior=None if execute else origin
                    for j,b in enumerate(c['via'],1):
                        print('GÜNEY PLAN',j,'/',len(c['via']),b,flush=True)
                        br=probe(folder/f'via_{j}_plan',dict(c,goal=b),p,False,False,prior)
                        row['segments'].append(dict(goal=b,plan=br))
                        save()
                        if br['result']!='PLAN_OK':return finish('HALT VIA PLAN '+br['result'],1)
                        prior=b
                    candidate,plan=plan_view(p,prior,'preview')
                    if plan['result']=='PLAN_OK' and execute:
                        if not approve():return finish('CANCELLED',0)
                        for j,seg in enumerate(row['segments'],1):
                            b=seg['goal']
                            print('GÜNEY GEÇİŞİ',j,'/',len(row['segments']),b,flush=True)
                            p2=truth(world)
                            if math.dist(p,p2)>.03:raise ValueError('UNEXPECTED_MOVEMENT')
                            br=probe(folder/f'via_{j}_motion',dict(c,goal=b),p2,True,False,None)
                            seg['motion']=br
                            if br['result']!='POSE_ODOM_STOPPED' or br.get('sent')!=1:
                                return finish('HALT VIA '+br['result'],1)
                            p=truth(world)
                            seg.update(gazebo_xy=p,error_m=math.dist(p,b[:2]))
                            if br.get('pose'):
                                seg.update(odom_world_m=math.dist(p,br['pose'][:2]),odom_goal_m=math.dist(b[:2],br['pose'][:2]))
                                print('ARA DURUŞ',j,'Gazebo hata %.2f cm | odom-Gazebo %.2f cm | kalan %.3f m'%(100*seg['error_m'],100*seg['odom_world_m'],math.dist(p,t)),flush=True)
                            row['remaining_m']=round(math.dist(p,t),3)
                            save()
                            if seg['error_m']>.20 or math.dist(p,t)<=2.2:raise ValueError('VIA_WORLD_POSE')
                            origin=b
                        row['status']='PLANNING'
                        save()
                        candidate,plan=plan_view(p,None,'plan')
                elif 'bend' in c:
                    b=c['bend']
                    via=dict(c,goal=b)
                    print('GÜVENLİ ARA NOKTA',b,flush=True)
                    row['status']='BEND'
                    save()
                    br=probe(folder/'bend_plan',via,p,False,origin is None,None if execute else origin)
                    row['bend_plan']=br
                    if br['result']!='PLAN_OK':return finish('HALT BEND '+br['result'],1)
                    candidate,plan=plan_view(p,b,'preview')
                    if plan['result']=='PLAN_OK' and execute:
                        if not approve():return finish('CANCELLED',0)
                        p2=truth(world)
                        if math.dist(p,p2)>.03:raise ValueError('UNEXPECTED_MOVEMENT')
                        br=probe(folder/'bend_motion',via,p2,True,origin is None,None)
                        row['bend_motion']=br
                        if br['result']!='POSE_ODOM_STOPPED' or br['sent']!=1:return finish('HALT BEND '+br['result'],1)
                        p=truth(world)
                        if math.dist(p,b[:2])>.20 or math.dist(p,t)<=2.2:raise ValueError('BEND_POSE')
                        origin=b
                        row['status']='PLANNING'
                        save()
                        candidate,plan=plan_view(p,None,'plan')
                else:
                    candidate,plan=plan_view(p,None if execute else origin,'plan')
                c=candidate
                g=c['goal']
                row['goal']=g
                row['plan']=plan
                if plan['result']=='NO_VALID_GOAL' and plan['sent']==0:
                    row.update(status='NO_ROUTE',remaining_m=round(math.dist(p,t),3))
                    print('ROTA YOK',name,row['remaining_m'],'m')
                    save()
                    continue
                if plan['result']!='PLAN_OK':return finish('HALT '+plan['result'],1)
                if not execute:
                    row['status']='PLAN_OK'
                    origin=g
                    save()
                    continue
                if not approve():return finish('CANCELLED',0)
                p2=truth(world)
                if math.dist(p,p2)>.03:raise ValueError('UNEXPECTED_MOVEMENT')
                row['status']='NAVIGATING'
                save()
                r=probe(folder/'motion',c,p2,True,origin is None,None)
                row['motion']=r
                if r['result']=='NO_VALID_GOAL' and r['sent']==0:
                    row.update(status='NO_ROUTE',remaining_m=round(math.dist(p2,t),3))
                    save()
                    continue
                if r['result']!='POSE_ODOM_STOPPED' or r['sent']!=1:
                    row['status']='HALT'
                    return finish('HALT '+r['result'],1)
                p=truth(world)
                dist=math.dist(p,t)
                row.update(status='VERIFYING',gazebo_xy=p,remaining_m=round(dist,3),waypoint_error_m=round(math.dist(p,g[:2]),3))
                row["odom_goal_m"]=math.dist(r.get("pose",p)[:2],g[:2])
                row["world_odom_m"]=math.dist(p,r.get("pose",p)[:2])
                row["world_goal_m"]=math.dist(p,g[:2])
                print("DURUS",name,"Gazebo hedef hatası %.2f cm | odometri hedef hatası %.2f cm | konum farkı %.2f cm | kazazedeye %.3f m" % (100*row["world_goal_m"],100*row["odom_goal_m"],100*row["world_odom_m"],dist),flush=True)
                save()
                def at_goal(q):
                    return math.dist(q,g[:2])<=.20 and abs(math.dist(q,t)-2)<=.20
                if not at_goal(p):raise RuntimeError('WORLD_POSE')
                ev=capture(folder,dist-.36)
                row['evidence']=ev
                q=truth(world)
                if math.dist(p,q)>.03 or not at_goal(q):raise RuntimeError('WORLD_STOP')
                origin=g
                row['remaining_m']=round(math.dist(q,t),3)
                if ev['consistent']:
                    data['confirmed']+=1
                    row['status']='CONFIRMED'
                    alert=dict(event='SIM_VICTIM_CONFIRMED',time=datetime.now().astimezone().isoformat(),id=name,
                               number=data['confirmed'],target_map=t,remaining_m=row['remaining_m'],source=data['source'])
                    print(json.dumps(alert),file=alerts,flush=True)
                    print('\aKAZAZEDE DOĞRULANDI',data['confirmed'],'/ 3',name,row['remaining_m'],'m',flush=True)
                else:
                    row['status']='REVIEW'
                    print('SENSÖR DOĞRULAMASI EKSİK',name,row['remaining_m'],'m',flush=True)
                save()
            ok=data['confirmed']==3 if execute else all(v['status']=='PLAN_OK' for v in data['visits'])
            return finish(('COMPLETE' if execute else 'PLAN_OK') if ok else 'PARTIAL',0 if ok else 1)
        except (Exception,KeyboardInterrupt) as e:
            if data['visits']:data['visits'][-1]['status']='HALT'
            return finish('HALT '+repr(e),1)
if __name__=='__main__':sys.exit(main(Path(sys.argv[1]),sys.argv[2],sys.argv[3]))
