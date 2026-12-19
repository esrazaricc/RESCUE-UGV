"""R70.2. Non-driving thermal/depth replay and optional additional Gazebo views."""
import argparse, json, os, math, tempfile
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw

F=554.2562584
B=Path.cwd()
def detect(path,x0,y0):
    with np.load(path,allow_pickle=False) as d:
        z,t=d['depth'],d['thermal']
    if z.shape!=(640,640) or t.shape!=z.shape:raise ValueError('camera format')
    mask=(t>30000)&np.isfinite(z)&(z>=24)&(z<=30.5)
    y,x=np.where(mask);dep=z[y,x]
    pts=np.c_[x0+(319.5-y)*dep/F,y0+(319.5-x)*dep/F,30-dep]
    if not len(pts):return []
    if len(pts)>12000:raise ValueError('Thermal mask saturated')
    # Merge nearby fragments only inside one view. Keep small components for review.
    from scipy.sparse.csgraph import connected_components
    plane=cKDTree(np.c_[x,y])
    links=plane.sparse_distance_matrix(plane,3.0,output_type='coo_matrix')
    n,ids=connected_components(links,directed=False)
    result=[]
    for i in range(n):
        keep=ids==i
        if keep.sum()<3:continue
        u,v=x[keep],y[keep]
        result.append(dict(xyz=np.median(pts[keep],axis=0).tolist(),pixels=int(keep.sum()),
                           box=list(map(int,(u.min(),v.min(),u.max()+1,v.max()+1)))))
    return sorted(result,key=lambda p:-p['pixels'])

def fusion(views):
    groups=[];weak=[]
    for view,items in views.items():
        for item in items:
            hit=dict(item,view=view)
            if item['pixels']<8:
                weak.append(hit);continue
            eligible=[g for g in groups if all(view!=h['view'] and math.dist(h['xyz'],item['xyz'])<=.40 for h in g)]
            if len(eligible)==1:eligible[0].append(hit)
            elif len(eligible)>1:weak.append(hit)
            else:groups.append([hit])
    pairs=[]
    for group in groups:
        if len(group)<2:
            weak.extend(group);continue
        pairs.append(dict(status='PAIRED',ids=[h['view']+'_'+str(j) for j,h in enumerate(group)],
                          world_xyz=[h['xyz'] for h in group],hits=group))
    for j,row in enumerate(pairs):
        row['ids']=[h['view']+'-'+str(j+1) for h in row['hits']]
    return pairs,weak

def analyze(sources,dest):
    views={};images={}
    for folder,prefix,offset in sources:
        for i,view in enumerate(('aerial','r50b')):
            name=prefix+view
            views[name]=detect(folder/(view+'.npz'),offset+i*2,0)
            images[name]=folder/(view+'.jpg')
    pairs,weak=fusion(views)
    report=dict(scope='THERMAL_DEPTH_ONLY',motion_authorized=False,victim_confirmed=False,
                candidates=pairs,review=weak)
    (dest/'r70.json').write_text(json.dumps(report,indent=2))
    print('THERMAL_PAIRS',len(pairs),'REVIEW_FRAGMENTS',len(weak),flush=True)
    for i,row in enumerate(pairs,1):
        print(i,[h['pixels'] for h in row['hits']],np.mean(row['world_xyz'],axis=0).round(3))
    for name,p in images.items():
        if not p.is_file():continue
        im=Image.open(p).convert('RGB');dr=ImageDraw.Draw(im)
        for i,row in enumerate(pairs,1):
            for h in row['hits']:
                if h['view']==name:
                    box=h['box'];dr.rectangle(box,outline='#32ffbd',width=2)
                    dr.text((box[0],box[1]-13),str(i),fill='#32ffbd')
        for h in weak:
            if h['view']==name:dr.rectangle(h['box'],outline='#ffae00',width=1)
        im.save(dest/(name+'_review.png'))
    return report

def extra():
    import run,r70_live as live,xml.etree.ElementTree as ET
    from types import SimpleNamespace
    # Whole camera rig displaced by 6 m. No victim pose or score is used to position it.
    offset=6.0
    if (B/'R70_STOP').exists():raise SystemExit('R70_STOP present')
    original=run.prepare
    def prepare(src,d):
        file=original(src,d)
        tree=ET.parse(file)
        for name in ('aerial_recon','r50_b'):
            p=tree.find("world/model[@name='"+name+"']/pose")
            v=p.text.split();v[0]=str(float(v[0])+offset);p.text=' '.join(v)
        tree.write(file,encoding='utf-8',xml_declaration=True)
        return file
    run.prepare=prepare
    base=B/'r70_extra';base.mkdir(exist_ok=True)
    # Keep supplementary surveys separate from normal navigation sessions.
    work=Path(tempfile.mkdtemp(dir=base,prefix='view_'))
    for key in ('vla_runtime.py','arzu_v10','vla','arzu'):
        (work/key).symlink_to(B/key)
    (work/'R70_STOP').symlink_to(B/'R70_STOP')
    live.B=work
    original_project=live.project68
    def project(rows,raw,view):
        original_project(rows,raw,view)
        for row in rows:
            if row['view']==view:
                for k in ('surface','warm_xyz'):
                    if row.get(k) is not None:row[k][0]+=offset
    live.project68=project
    # Avoid overflowing the 16 slots on new viewpoints. This probe only
    # requests model evaluations on thermally supported image detections.
    original_pack=live.pack
    def pack(v,g,a,gn,an,cmd,rows):
        supported=[r for r in rows if 'warm_xyz' in r]
        if len(supported)>16:
            print('EXTRA_PROBE_LIMIT',len(supported),flush=True)
            supported=sorted(supported,key=lambda r:-r.get('warm_fraction',0))[:16]
        return original_pack(v,g,a,gn,an,cmd,supported)
    live.pack=pack
    def adjusted(src,d):
        return prepare(B/'v2.sdf',d)
    run.prepare=adjusted
    live.process68=lambda d:None
    try:
        live.main(SimpleNamespace(check=False,no_gui=False,command='Enkazı keşfet ve kazazede adaylarını incele.'))
    finally:
        os.chdir(B)
        run.prepare=original;live.project68=original_project;live.pack=original_pack
    folders=list((work/'r70_runs').glob('*/r50b.npz'))
    if len(folders)!=1:raise RuntimeError('INCOMPLETE_EXTRA')
    return folders[0].parent,'extra_',offset

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('run',type=Path)
    ap.add_argument('--extra',action='store_true')
    args=ap.parse_args()
    src=args.run.resolve()
    if not all((src/(v+'.npz')).is_file() for v in ('aerial','r50b')):raise SystemExit('Missing NPZ')
    sources=[(src,'',0)]
    if args.extra:sources.append(extra())
    dst=Path(tempfile.mkdtemp(dir=src,prefix='replay_'))
    analyze(sources,dst)
    print('REPLAY_OUTPUT',dst,flush=True)
    # Ground truth is read only after all output candidates have been frozen.
    from score70 import score
    score(dst)
if __name__=='__main__':main()
