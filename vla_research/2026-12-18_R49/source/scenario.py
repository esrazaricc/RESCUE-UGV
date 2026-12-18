"""Simulation fixture generator ONLY. Never used by perception, VLA or task selection."""
import argparse,copy,hashlib,json,math,sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.ndimage import distance_transform_edt,label

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def generate(src,d,seed,count,helpers,base_hash=None):
    if base_hash and sha(src)!=base_hash:raise ValueError('BASE_WORLD_HASH')
    if not 1<=count<=8:raise ValueError('COUNT_RANGE_1_8')
    sys.path.insert(0,str(helpers));from build_map import build, R,O,geometry,transform,raster
    from enkaz import pose,center
    from go import area
    d.mkdir(parents=True,exist_ok=False)
    doc=ET.parse(src);w=doc.find('world'); templates=[]; removed=[]
    for m in list(w.findall('model')):
        n=m.get('name','')
        if n.startswith('victim_'):templates.append(copy.deepcopy(m));w.remove(m)
        elif n.startswith('collapsed_cover_') or (n.startswith(('a1_extra_part_','a2_rubble_','a2_center_large_')) and n not in {'a1_extra_part_01','a1_extra_part_05','a1_extra_part_10','a2_rubble_03','a2_rubble_08','a2_rubble_15','a2_center_large_04'}):removed.append(n);w.remove(m)
    if not templates or not removed:raise ValueError('FIXTURE_LAYOUT')
    # Preserve all remaining debris, robot, sensors and ground; resolve paths BEFORE copying world.
    for obj in [w,*templates]:
        for u in obj.iter('uri'):
            t=u.text.strip()
            if t.startswith('file://'):p=Path(t[7:])
            elif '://' not in t:p=src.parent/t
            else:raise ValueError('UNSUPPORTED_URI '+t)
            p=p.resolve(strict=True);u.text=p.as_uri()
    site=d/'site.sdf';doc.write(site,encoding='utf-8',xml_declaration=True)
    grid=build(site,d);robot=pose(w.find("model[@name='rescue_ugv']"));clear=distance_transform_edt(grid==0)*R
    # Conservative connected free region for robot and all planned observation positions.
    cc,_=label(clear>=1.10);ix,iy=(np.asarray(robot[:2])-O)/R;comp=cc[int(iy),int(ix)]
    if not comp:raise ValueError('START_COMPONENT')
    yy,xx=np.where((clear>=3.0)&(cc==comp));pts=np.column_stack((O+(xx+.5)*R,O+(yy+.5)*R));dist=np.linalg.norm(pts-robot[:2],axis=1)
    pts=pts[(dist>=3.5)&(dist<=19.)]
    # Require a broad set of observation angles before selecting the scene positions.
    good=np.zeros(len(pts),dtype=int)
    for a in np.linspace(0,2*math.pi,24,endpoint=False):
        q=pts+2.2*np.array([math.cos(a),math.sin(a)]);idx=((q-O)/R).astype(int);x,y=idx.T
        valid=(x>=0)&(y>=0)&(x<grid.shape[1])&(y<grid.shape[0]);ids=np.flatnonzero(valid);good[ids]+=((cc[y[ids],x[ids]]==comp)&(clear[y[ids],x[ids]]>=1.48))
    pts=pts[good>=7]
    rng=np.random.default_rng(seed); chosen=[]
    for p in pts[rng.permutation(len(pts))]:
        if all(np.linalg.norm(p-q)>=4.5 for q in chosen):chosen.append(p)
        if len(chosen)==count:break
    if len(chosen)!=count:raise ValueError('NOT_ENOUGH_OPEN_REACHABLE_LOCATIONS')
    bodies=[];truth=[];occ_grid=grid.copy()
    for i,p in enumerate(chosen):
        m=copy.deepcopy(templates[i%len(templates)]);m.set('name',f'victim_{i+1:02d}');v=pose(m);v[5]=float(rng.uniform(-math.pi,math.pi));m.find('pose').text=' '.join(map(str,v));v[:2]=(np.asarray(v[:2])+p-np.asarray(center(m,src))).tolist();m.find('pose').text=' '.join(map(str,v))
        link=m.find('link');vis=link.find('visual');verts,faces=geometry(vis.find('geometry'),src);T=transform(m)@transform(link)@transform(vis);v[2]+=.002-float((verts@T[:3,:3].T+T[:3,3])[np.unique(faces),2].min());m.find('pose').text=' '.join(map(str,v));T=transform(m)@transform(link)@transform(vis);occ=np.zeros_like(grid);raster(occ,(verts@T[:3,:3].T+T[:3,3])[faces]);
        if not occ.any() or np.any((occ>0)&(occ_grid>0)):raise ValueError('BODY_OVERLAP')
        occ_grid[occ>0]=100;w.append(m);truth.append({'name':m.get('name'),'xy':list(map(float,p))});bodies.append(m)
    world=d/'test.sdf';doc.write(world,encoding='utf-8',xml_declaration=True)
    final=build(world,d)
    if area(final,(O,O),R,robot)!='FREE':raise ValueError('START_NOT_FREE')
    # Recheck observation-ring accessibility against the final map, including bodies.
    cl=distance_transform_edt(final==0)*R;cc,_=label(cl>=1.10);comp=cc[int(iy),int(ix)]
    for p in chosen:
        valid=0
        for a in np.linspace(0,2*math.pi,24,endpoint=False):
            q=p+2.2*np.array([math.cos(a),math.sin(a)]);x,y=((q-O)/R).astype(int)
            if 0<=x<final.shape[1] and 0<=y<final.shape[0] and cc[y,x]==comp and area(final,(O,O),R,q)=='FREE':valid+=1
        if valid<3:raise ValueError('OBSERVATION_RING_NOT_REACHABLE')
    # Truth is kept separately, never consumed by mission code.
    (d/'EVALUATION_ONLY.json').write_text(json.dumps({'seed':seed,'victims':truth,'removed_models':removed},indent=2))
    (d/'fixture_manifest.json').write_text(json.dumps({'base_world_sha256':sha(src),'world_sha256':sha(world),'map_sha256':sha(d/'enkaz.pgm'),'yaml_sha256':sha(d/'enkaz.yaml'),'contract':'STATIC_MAP_BUILT_FROM_THIS_EXACT_SIMULATION_WORLD'},indent=2))
    print('R48_SCENARIO_READY',d,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--count',type=int,default=3);p.add_argument('--out',type=Path,required=True);a=p.parse_args();h=Path.home();generate(h/'R30_blt2p4ip/test.sdf',a.out,a.seed,a.count,h/'R27_VLA','c6321b9b54f718e420a5c9417140be104190117a9a32895cc665472578b08e6f')
