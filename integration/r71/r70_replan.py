"""R70.1 offline, no ROS. Recheck a completed R70 survey against local maps."""
import json,math,sys
from pathlib import Path
import numpy as np
from scipy.ndimage import distance_transform_edt
from PIL import Image,ImageDraw
from geometry import read,inspect_path
from registration import rotate

def assess(d,r,avoid):
    maps={f:read(f+'.pgm') for f in ('enkaz','reference','test')}
    original=r['plan']['points']
    start=r['seed_xy']
    target=next(c['map_xy'] for c in r['candidates'] if c['ids']==r['selected'] and c['status']=='PAIRED')
    if not r['fit']['preview_ok'] or r['status']!='PREVIEW_ONLY' or r['motion_authorized'] is not False:raise ValueError('Invalid preview')
    out=dict(status='HOLD',motion_authorized=False,selected=r['selected'],target=target,original={})
    for k,v in maps.items():
        chk=inspect_path(original,start,original[-1],v)
        out['original'][k]=dict(ok=chk['passed'],blocked=len(chk.get('excluded_cells_xy_m',[])))
    print('ORIGINAL',out['original'])
    blocked={k:np.frombuffer(v,np.uint8).reshape(640,640)[::-1]!=254 for k,v in maps.items()}
    layout=blocked['enkaz']
    extra=blocked['test']|blocked['reference']
    def save():
        (d/'replan.json').write_text(json.dumps(out,indent=2))
        print('RESULT',out['status'],d/'replan.json')
        return out
    plan,mask=search(layout,extra,start,target,avoid)
    if not plan:return save()
    points=plan['points']
    checks={k:inspect_path(points,start,points[-1],v)['passed'] for k,v in maps.items()}
    print('RECHECK',checks)
    out.update(plan=plan,checks=checks)
    if not all(checks.values()):return save()
    image=Image.new('RGB',(640,640),'#ecf1f3')
    for grid,color in [(extra,'#9baebc'),(layout,'#253946')]:
        image.paste(color,(0,0,640,640),Image.fromarray(grid[::-1].astype('uint8')*255))
    draw=ImageDraw.Draw(image)
    def pix(p):return int((p[0]+16)*20),639-int((p[1]+16)*20)
    for line,color in [(original,'#cc5363'),(points,'#0062cd')]:
        draw.line([pix(p) for p in line],fill=color,width=4)
    for pt,color in [(start,'#008764'),(points[-1],'#0062cd'),(target,'#ef9e11')]:
        x,y=pix(pt);draw.ellipse((x-6,y-6,x+6,y+6),fill=color,outline='white')
    image.save(d/'comparison.png')
    out['status']='OFFLINE_GRID_PASS'
    print('LENGTH_M',plan['length_m'],'END',points[-1],'STANDOFF_M',math.dist(points[-1],target))
    return save()

def search(occupied,extra,start,goal,avoid):
    import math
    from scipy.ndimage import distance_transform_edt
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from geometry import inspect_path
    free=~occupied.copy()
    free[[0,-1],:]=False;free[:,[0,-1]]=False
    free=distance_transform_edt(free)>.50/.05
    free &= distance_transform_edt(~extra)>.35/.05
    yy,xx=np.indices(free.shape)*.05-15.975
    for x,y in avoid:free&=(xx-x)**2+(yy-y)**2>1.30**2
    x,y=[math.floor((i+16)*20) for i in start]
    if not(0<=x<640 and 0<=y<640 and free[y,x]):return None,None
    root=y*640+x
    us=[];vs=[];ws=[]
    for dy,dx in [(1,0),(0,1),(1,1),(1,-1)]:
        m=free&np.roll(free,(-dy,-dx),(0,1))&np.roll(free,-dy,0)&np.roll(free,-dx,1)
        u=np.flatnonzero(m)
        us.append(u);vs.append(u+dy*640+dx);ws.append(np.full(u.size,math.hypot(dx,dy)))
    graph=coo_matrix((np.concatenate(ws),(np.concatenate(us),np.concatenate(vs))),shape=(free.size,)*2).tocsr()
    dist,prev=dijkstra(graph,directed=False,indices=root,return_predecessors=True)
    radius=np.hypot(xx-goal[0],yy-goal[1])
    ids=np.flatnonzero((radius>=1.6)&(radius<=2.3)&np.isfinite(dist.reshape(free.shape)))
    def pos(i):return [float(xx.flat[i]),float(yy.flat[i])]
    def mask(ok):return np.where(ok[::-1],254,0).astype('uint8').tobytes()
    raw=mask(~occupied)
    for i in ids[np.argsort(dist[ids])]:
        end=pos(i)
        near=[a+.8*(b-a) for a,b in zip(end,goal)]
        if inspect_path([end,near],end,near,raw)['passed']:break
    else:return None,None
    length=float(dist[i])*.05
    route=[end]
    while i!=root:
        i=prev[i]
        if i<0:return None,None
        route.append(pos(i))
    route=[start]+route[::-1]
    if not inspect_path(route,start,end,mask(free))['passed']:return None,None
    return dict(status='PREVIEW_ONLY',points=route,length_m=math.dist(start,pos(root))+length,
                yaw_rad=math.atan2(goal[1]-end[1],goal[0]-end[0])),mask(free)

def main(d):
    r=json.loads((d/'r70.json').read_text())
    events=[json.loads(l) for l in (d/'decisions.jsonl').read_text().splitlines()]
    if events[-1]['end_reason']!='SURVEY_END':raise ValueError('Incomplete')
    avoid=[c['map_xy'] for c in r['candidates'] if 'map_xy' in c]
    obs={}
    for evt in events:
        for t in evt['detections']:
            if t['view']=='ground':continue
            if t['track']=='?':raise ValueError('Ambiguous track')
            if 'surface' in t:obs.setdefault(t['track'],[]).append(t['surface'])
    for key in {key for c in r['candidates'] for key in c['ids']}:
        if len(obs.get(key,[]))<2:raise ValueError('Missing depth '+key)
    for pts in obs.values():
        xy=np.median(pts,axis=0)[:2]
        avoid.append((rotate(np.array([xy]),r['fit']['yaw'])[0]+r['fit']['offset']).tolist())
    assess(d,r,avoid)
if __name__=='__main__':main(Path(sys.argv[1]))
