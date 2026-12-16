import io,json,zipfile,math,sys,hashlib,copy
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import distance_transform_edt,label
def read(n):return json.loads(Path('data',n+'.json').read_text())
def design():
    with zipfile.ZipFile('data/stop.zip') as z:
        m=json.loads(z.read('MAP_REPORT.json'))
        a=dict(np.load(io.BytesIO(z.read('SLAM_MAP.npz'))))
    g=a['grid'];r=float(a['resolution']);org=a['origin_xyz'][:2]
    rot=Rotation.from_quat(a['origin_quaternion']).as_matrix()[:2,:2]
    base=np.array(m['map_chassis_xyz'][:2])
    psi=Rotation.from_quat(m['map_chassis_quat']).as_euler('xyz')[2]
    candidates=read('review')['candidates']
    q=np.array(next(t['map_hint'] for t in candidates if t['id']=='A003'))
    tf=read('registration')['world_from_map']
    theta=math.radians(tf['yaw_deg'])
    M=Rotation.from_euler('z',theta).as_matrix()[:2,:2]
    def cell(xy):return np.floor((xy-org)@rot/r).astype(int)
    def sight(p,goal):
        ray=np.linspace(p,goal,math.ceil(math.dist(p,goal)/(.25*r))+1)
        xx,yy=cell(ray).T
        ok=(xx>=0)&(xx<g.shape[1])&(yy>=0)&(yy<g.shape[0])
        v=np.full(len(ray),-1);v[ok]=g[yy[ok],xx[ok]]
        hit=np.flatnonzero(v>0)
        return dict(first_m=round(math.dist(p,ray[hit[0]]),3) if len(hit) else None,unknown=round(float((v<0).mean()),3))
    def bearing(p):return math.atan2(*(q-p)[::-1])
    def report(p):
        return dict(xy=p.tolist(),world_xy=(M@p+tf['xy_m']).tolist(),yaw_world=bearing(p)+theta,range_m=math.dist(q,p),**sight(p,q))
    Y,X=np.indices(g.shape)
    xy=(np.stack([X,Y],axis=-1)+.5)*r@rot.T+org
    clear=(distance_transform_edt(g==0)-math.sqrt(2))*r
    mask=(g==0)&(clear>=1.)
    for t in candidates:mask&=np.linalg.norm(xy-t['map_hint'],axis=2)>2.05+t['radius_m']+r
    groups,_=label(mask);x,y=cell(base);id0=groups[y,x]
    pool=xy[(groups==id0)&mask&(clear>=1.55)&(X%3==0)&(Y%3==0)]
    options=[]
    for p in pool:
        if math.dist(base,p)<.8 or math.dist(q,p)>8:continue
        u=q-p;side=np.array([-u[1],u[0]])/np.linalg.norm(u)
        rays=[sight(p,q+t*side) for t in [-.4,0,.4]]
        score=sum(4*(v['first_m'] is not None)+v['unknown'] for v in rays)+.35*math.dist(q,p)+.1*math.dist(p,base)
        options.append((score,p))
    if not options:raise RuntimeError('NO_SIDE_ORIGIN')
    anchor=min(options,key=lambda v:v[0])[1]
    angle=bearing(anchor)
    lateral=np.array([-math.sin(angle),math.cos(angle)])
    views={}
    for off in (.8,.6,.9):
        p=anchor+off*lateral
        x,y=cell(p)
        if not (0<=x<g.shape[1] and 0<=y<g.shape[0] and mask[y,x] and id0 and groups[y,x]==id0):continue
        for h in (.33,.60):
            name=f'l{round(off*100):03d}_h{round(h*100):03d}'
            views[name]=dict(report(p),optical_height_m=h,offset_m=off)
    if 'l080_h060' not in views:raise RuntimeError('NO_CONTROL')
    return dict(mode='R162_MAP_PREVIEW',motion_authorized=False,registration_validated=False,turn_deg=math.degrees(math.remainder(bearing(base)-psi,2*math.pi)),views=views)
def generate(path,d,plan):
    tree=ET.parse(path);w=tree.find('world')
    robot=w.find("model[@name='rescue_ugv']")
    sensors={s.get('type'):s for s in robot.findall("link[@name='chassis']/sensor")}
    models=['rescue_ugv','aerial_recon']
    for m in list(w.findall('model')):
        if m.get('name') in models:w.remove(m)
    for name,v in plan['views'].items():
        m=ET.SubElement(w,'model',name='look_'+name)
        ET.SubElement(m,'static').text='true'
        ET.SubElement(m,'pose').text=' '.join(map(str,[*v['world_xy'],v['optical_height_m']-.12,0,0,v['yaw_world']]))
        link=ET.SubElement(m,'link',name='head')
        for k,typ in [('rgb','camera'),('depth','depth_camera'),('thermal','thermal')]:
            s=copy.deepcopy(sensors[typ]);s.set('name',name+'_'+k)
            s.find('topic').text='/r17/'+name+'/'+k
            if name=='zoom':s.find('camera/horizontal_fov').text=str(math.radians(40))
            link.append(s)
    for u in w.iter('uri'):
        if u.text and '://' not in u.text:u.text=(path.parent/u.text).resolve().as_uri()
    w.set('name','r17_lab')
    tree.write(d/'lab.sdf',encoding='utf-8',xml_declaration=True)
if __name__=='__main__':
    d=Path(sys.argv[1]);a=design();print(json.dumps(a,indent=2))
    if len(sys.argv)>2:
        path=Path(sys.argv[2])
        sha=hashlib.sha256(path.read_bytes()).hexdigest()
        if sha!=Path('data/world.sha256').read_text().strip():raise ValueError('WORLD_CHANGED')
        generate(path,d,a)
    (d/'look.json').write_text(json.dumps(a,indent=2))
