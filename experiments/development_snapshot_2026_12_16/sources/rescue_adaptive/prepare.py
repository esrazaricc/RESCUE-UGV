from pathlib import Path
from build_map import ET,pose,center,build,geometry,transform,raster,N,R,O
from go import area,path_ok
import numpy as np
import math,sys,json,hashlib

def vec(a):
    return np.array([math.cos(math.radians(a)),math.sin(math.radians(a))])

def place(target,src,yaw,desired):
    values=pose(target)
    values[5]=yaw
    target.find('pose').text=' '.join(map(str,values))
    values[:2]=np.array(values[:2])+desired-np.array(center(target,src))
    target.find('pose').text=' '.join(map(str,values))
    link_body=target.find('link')
    surface=link_body.find('visual')
    points,indices=geometry(surface.find('geometry'),src)
    mtx=transform(target)@transform(link_body)@transform(surface)
    lowest=float((points@mtx[:3,:3].T+mtx[:3,3])[np.unique(indices),2].min())
    values[2]+=0.002-lowest
    target.find('pose').text=' '.join(map(str,values))

def prepare(src,d):
    src=src.resolve()
    d.mkdir(exist_ok=True,parents=True)
    digest=hashlib.sha256(src.read_bytes()).hexdigest()
    doc=ET.parse(src)
    w=doc.find('world')
    target=w.find("model[@name='victim_02']")
    robot=pose(w.find("model[@name='rescue_ugv']"))
    if math.dist(robot[:2],[-12.77,-1.19])>.03 or abs(robot[5])>.01:raise ValueError('START_CHANGED')
    old=center(target,src)
    # Place the body parallel to the actual concrete slab on the robot side.
    wall=w.find("model[@name='a1_extra_part_03_2']")
    if wall is None: raise ValueError('MISSING_WALL')
    link=wall.find('link')
    collision=link.find('collision')
    verts,faces=geometry(collision.find('geometry'),src)
    T=transform(wall)@transform(link)@transform(collision)
    wallmesh=(verts@T[:3,:3].T+T[:3,3])[faces]
    wallxy=wallmesh.reshape(-1,3)[:,:2]
    axis=vec(-25.236)
    normal=np.array([-axis[1],axis[0]])
    top=float((wallxy@normal).max())
    if abs(top+10.977)>.12:raise ValueError('WALL_CHANGED')
    desired=-7.50*axis+(top+.65)*normal
    goal=desired+2*normal
    yaw=math.atan2(-normal[1],-normal[0])
    shifts={'a1_extra_part_12':(9.,25.),'a1_main_part_05':(-4.,-2.),
            'a1_main_part_02':(-5.25,-1.5),'a2_rubble_20':(13.,-1.25),'a1_main_part_03':(8.5,-4.)}
    for name,(dx,dy) in shifts.items():
        model=w.find(f"model[@name='{name}']")
        v=pose(model)
        v[0]+=dx
        v[1]+=dy
        model.find('pose').text=' '.join(map(str,v))
    cases=[]
    for num,stop,angle in [(1,[-11.55,-3.74],-180),(2,goal.tolist(),math.degrees(yaw)),(3,[11.95,-6.65],-30)]:
        name=f'victim_{num:02d}'
        model=w.find(f"model[@name='{name}']")
        loc=stop+2*vec(angle)
        place(model,src,math.radians(angle),loc)
        cases.append(dict(id=name,target=loc.tolist(),goal=[*stop,math.radians(angle)]))
    # Keep relative model resources usable under the separate run folder.
    for u in w.iter('uri'):
        if u.text and '://' not in u.text:
            p=(src.parent/u.text.strip()).resolve()
            if not p.exists():raise FileNotFoundError(p)
            u.text=p.as_uri()
    out=d/'test.sdf'
    if out.resolve()==src:raise ValueError('SOURCE_CONFLICT')
    doc.write(out,encoding='utf-8',xml_declaration=True)
    t=center(target,out)
    if math.dist(t,desired)>1e-5:raise ValueError('TARGET_CHANGED')
    # Inspect the empty site, including the complete posed mesh silhouette.
    models=[w.find("model[@name='%s']"%c['id']) for c in cases]
    for model in models:w.remove(model)
    empty=d/'site.sdf';doc.write(empty,encoding='utf-8')
    grid=build(empty,d)
    site=grid.copy()
    bodies=[]
    for model,c in zip(models,cases):
        if math.dist(center(model,out),c['target'])>1e-5:raise ValueError('CENTER')
        v=model.find('link/visual')
        verts,faces=geometry(v.find('geometry'),out)
        T=transform(model)@transform(model.find('link'))@transform(v)
        occ=np.zeros((N,N),np.int8)
        body=(verts@T[:3,:3].T+T[:3,3])[faces]
        raster(occ,body)
        if not occ.any() or np.any((occ>0)&(grid>0)):raise ValueError('OVERLAP '+c['id'])
        for p in np.linspace(c['goal'][:2],c['target'],121):
            i,j=np.floor((p-O)/R).astype(int)
            if grid[j-2:j+3,i-2:i+3].any():raise ValueError('VIEW_BLOCKED '+c['id'])
        grid[occ>0]=100
        bodies.append(body)
        w.append(model)
    body=bodies[1]
    gap=float((body.reshape(-1,3)[:,:2]@normal).min()-top)
    if not .10<=gap<=.32: raise ValueError('WALL_GAP_'+str(gap))
    print('WALL_GAP_LOWER_M',round(gap,3))
    from cover import install
    for i in (0,2):
        c=cases[i]
        a=math.degrees(c['goal'][2])
        extra,loc=install(w,d,c['target'],vec(a+90),vec(a+180),bodies[i],i+1)
        coords=extra@np.array([ [*vec(a+90),0],[*vec(a+180),0],[0,0,1] ])+[*c['target'],0]
        occ=np.zeros_like(grid)
        raster(occ,coords)
        if np.any((occ>0)&(site>0)):raise ValueError("RUBBLE_OVERLAP")
        from visibility import check
        c["visibility"]=check(loc.reshape(-1,3,3),extra)
        from visibility import depth
        cam0=robot[:2] if i==0 else cases[1]["goal"][:2]
        delta=np.subtract(cam0,c["target"])
        cam=np.array([delta@vec(a+90),delta@vec(a+180),.36])
        args=(cam,np.array([0.,0.,.23]),360,(240,320))
        b=depth(loc.reshape(-1,3,3),*args);z=depth(extra,*args)
        c["visibility"]["prior"]=round(float((b>z).sum()/max(1,(b>0).sum())),3)
        if not (z[120,160]>b[120,160]>0 and c["visibility"]["high"]<.35 and c["visibility"]["front"]>.25):raise ValueError("SCREEN_CHECK")
    meshes,local=install(w,d,t,axis,normal,body)
    from visibility import check
    visibility=check(local.reshape(-1,3,3),meshes)
    print("VISIBLE_FRACTION",visibility)
    if visibility["high"]>.40 or visibility["front"]<.20:raise ValueError("VIEW_CHECK")
    doc.write(out,encoding='utf-8',xml_declaration=True)
    full=build(out,d)
    m=(full,(O,O),R)
    prev=robot[:2]
    for c in cases:
        from routes import select
        select(full,prev,c)
        if c.get("via"):
            from risk import screening
            risk=screening(full,prev,c)
            (d/"risk.json").write_text(json.dumps(risk,indent=2))
        g=c['goal']
        reason=path_ok(m,[prev,g[:2]],g)
        print(c['id'],c['target'],reason,area(*m,g),math.dist(prev,c['target']))
        if area(*m,prev)!='FREE' or area(*m,g)!='FREE' :raise ValueError('CORRIDOR '+reason)
        prev=g[:2]
    if hashlib.sha256(src.read_bytes()).hexdigest()!=digest:raise ValueError('SOURCE_CHANGED')
    report=dict(shifts=shifts,visible_02=visibility,gap_lower_m=gap,world=w.get('name'),source_sha256=digest,start=robot[:2],targets=cases,target_source='SDF_FIXTURE')
    (d/'scene.json').write_text(json.dumps(report,indent=2))
    print('FIXTURE_READY',json.dumps(report))
if __name__=='__main__':prepare(Path(sys.argv[1]),Path(sys.argv[2]))
