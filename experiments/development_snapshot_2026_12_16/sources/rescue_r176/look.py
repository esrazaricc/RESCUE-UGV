import json,math,sys,hashlib,copy
from pathlib import Path
import xml.etree.ElementTree as ET

def design(target):
    x,y=target['world']
    angle=math.atan2(-y,-x)
    views={}
    for j,a in enumerate([angle,angle-math.pi/3,angle+math.pi/3]):
        p=[x+4.6*math.cos(a),y+4.6*math.sin(a)]
        if max(map(abs,p))>14.9:continue
        for h in (.33,.60):
            views[f'v{j}_h{round(h*100):03d}']=dict(world_xy=p,yaw_world=math.atan2(y-p[1],x-p[0]),optical_height_m=h,azimuth_id=j)
    return dict(target=target,views=views,mode='VIRTUAL_VIEW_TEST',motion_authorized=False,reachable_verified=False)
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
    d=Path(sys.argv[1])
    path=Path(sys.argv[2]) if len(sys.argv)>2 else None
    if path and hashlib.sha256(path.read_bytes()).hexdigest()!=Path('data/world.sha256').read_text().strip():raise ValueError('WORLD_CHANGED')
    for target in json.loads(Path('data/review.json').read_text())['candidates']:
        sub=d/target['id'];sub.mkdir()
        a=design(target)
        if len(a['views'])!=6:raise ValueError('OUTSIDE_SCENE')
        if path:generate(path,sub,a)
        (sub/'look.json').write_text(json.dumps(a,indent=2))
        print(target['id'],len(a['views']),'STATIC_VIEWS')
