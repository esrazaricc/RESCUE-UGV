"""Read-only geometry audit; no Gazebo, no motor commands, no training labels."""
import argparse, collections, copy, hashlib, io, json, math, pathlib, tempfile, zipfile
import xml.etree.ElementTree as ET
import numpy as np
from scipy.ndimage import label, distance_transform_edt
from PIL import Image, ImageDraw
import route_original as r
import route_clipped as rc

def connected(grid,start,threshold):
    x,y=r.ij(start)
    lab,n=label(grid>=threshold)
    ident=lab[y,x]
    return (lab==ident if ident else np.zeros(grid.shape,bool)),int(n)

def shortest_path(mask,start,goals):
    x,y=r.ij(start); root=(y,x)
    if not mask[root]:return []
    parent={root:None}; q=collections.deque([root]); end=None
    while q:
        y,x=q.popleft()
        if goals[y,x]:end=(y,x);break
        for dy,dx in ((0,1),(0,-1),(1,0),(-1,0)):
            v=(y+dy,x+dx)
            if 0<=v[0]<mask.shape[0] and 0<=v[1]<mask.shape[1] and mask[v] and v not in parent:
                parent[v]=(y,x);q.append(v)
    if end is None:return []
    path=[]
    while end is not None:path.append(end);end=parent[end]
    return path[::-1]

def describe(grid,meta):
    start=meta['start_world_pose']; reach,n=connected(grid,start,r.MARGIN)
    Y,X=np.indices(grid.shape); X=X*r.RES+r.X0;Y=Y*r.RES+r.Y0
    thresholds=np.unique(grid)
    result={'start_clearance_m':r.clear_at(grid,start),'safe_components':n,'safe_cells':int(np.sum(grid>=r.MARGIN)),'reachable_cells':int(reach.sum()),'victims':{}}
    paths={}
    for name,v in meta['victims'].items():
        d=np.hypot(X-v[0],Y-v[1]); ring=(d>=2.55)&(d<=2.95)
        goals=np.zeros(grid.shape,bool)
        for y,x in zip(*np.where((grid>=r.MARGIN)&ring)):
            q=np.asarray(r.xy((x,y))); dist=float(d[y,x]); end=np.asarray(v)+(q-v)/dist
            approach=np.asarray(v)+(q-v)/dist*2.15
            if r.line_clear(grid,q,end,.15) and r.line_clear(grid,q,approach):goals[y,x]=True
        lo,hi=0,len(thresholds)-1
        while lo<hi:
            mid=(lo+hi+1)//2
            if np.any(connected(grid,start,thresholds[mid])[0]&ring):lo=mid
            else:hi=mid-1
        upper=float(thresholds[lo]); mask,_=connected(grid,start,upper)
        path=shortest_path(mask,start,ring); paths[name]=path
        bottlenecks=[]
        if path:
            vals=np.array([grid[p] for p in path]); inds=np.flatnonzero(vals<=upper+1e-9)
            bottlenecks=[r.xy((path[i][1],path[i][0])) for i in inds[::max(1,int(math.ceil(len(inds)/20)))]]
        result['victims'][name]={'min_reachable_origin_distance_m':float(d[reach].min()) if reach.any() else None,'safe_ring_cells':int(((grid>=r.MARGIN)&ring).sum()),'reachable_ring_cells':int((reach&ring).sum()),'valid_observation_cells':int(goals.sum()),'reachable_observation_cells':int((goals&reach).sum()),'maximin_clearance_to_ring_m_diagnostic_only':upper,'bottleneck_sample_world_xy':bottlenecks}
    return result,reach,paths

def draw_map(grid,meta,reach,paths,dest):
    arr=np.full((*grid.shape,3),[225,225,225],np.uint8)
    arr[grid==0]=[35,35,35];arr[(grid>0)&(grid<r.MARGIN)]=[225,180,140];arr[grid>=r.MARGIN]=[135,177,220];arr[reach]=[68,155,100]
    im=Image.fromarray(arr).transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize((903,903),Image.Resampling.NEAREST)
    dr=ImageDraw.Draw(im)
    def px(c):x,y=c;return (x*3+1,(grid.shape[0]-1-y)*3+1)
    for name,path in paths.items():
        if path:dr.line([px((x,y)) for y,x in path],fill=(200,45,55),width=2)
    for name,v in [('START',meta['start_world_pose']),*meta['victims'].items()]:
        x,y=px(r.ij(v));dr.ellipse((x-5,y-5,x+5,y+5),fill='white',outline='black',width=2);dr.text((x+8,y-10),name,fill='black',stroke_width=2,stroke_fill='white')
    im.save(dest)

def attribution(source,meta,result):
    root=ET.parse(source).getroot(); w=root.find('world')
    for u in root.iter('uri'):
        if u.text and not u.text.startswith(('model://','file://','http://','https://')):u.text=str((source.parent/u.text).resolve())
    base_names={'rescue_ugv','ground',*meta['victims']}
    models=[m for m in w.findall('model') if m.get('name') not in base_names and m.findall('link/collision')]
    queries=[(name,pt) for name,v in result['victims'].items() for pt in v['bottleneck_sample_world_xy']]
    scores=[[] for _ in queries]
    with tempfile.TemporaryDirectory() as td:
        path=pathlib.Path(td)/'audit.sdf'
        def raster_subset(name=None):
            tree=copy.deepcopy(root); ww=tree.find('world')
            for m in list(ww.findall('model')):
                if m.get('name') not in base_names and m.get('name')!=name:ww.remove(m)
            ET.ElementTree(tree).write(path,encoding='utf-8')
            return r.raster(path)[0]==0
        base=raster_subset()
        for m in models:
            name=m.get('name'); mask=raster_subset(name)&~base
            if not mask.any():continue
            dist=distance_transform_edt(~mask)*r.RES
            for i,(_,pt) in enumerate(queries):
                scores[i].append((r.clear_at(dist,pt),name))
    return [{'victim':name,'world_xy':pt,'nearest_collision_models':[{'model':m,'distance_m':d} for d,m in sorted(vals)[:4]]} for (name,pt),vals in zip(queries,scores)]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);ap.add_argument('--evidence',type=pathlib.Path);a=ap.parse_args()
    a.source=a.source.resolve();a.out.mkdir(parents=True,exist_ok=True)
    grid,meta=r.raster(a.source); alt,meta2=rc.raster(a.source)
    old,reach,paths=describe(grid,meta); new,reach2,paths2=describe(alt,meta2)
    report={'mode':'diagnostic_only_no_motion','source_sha256':hashlib.sha256(a.source.read_bytes()).hexdigest(),'margin_m':r.MARGIN,'start_and_victims':meta,'original_projection':old,'height_clipped_projection_experimental':new,'occupied_cells_original':int((grid==0).sum()),'occupied_cells_clipped':int((alt==0).sum()),'limitations':['Clipped surface projection is experimental, not a validated collision model; does not authorize motion.','Maximin ring path ignores observation line and final approach and is diagnostic only; never use it to lower clearance.','Nearest models are attribution candidates, not proof of physical obstruction.','No sensor or physics test performed.']}
    if a.evidence:
        with zipfile.ZipFile(a.evidence) as z: ref=np.load(io.BytesIO(z.read('teacher_only_clearance.npy')),allow_pickle=False)
        report['previous_grid_exact_match']=bool(np.array_equal(ref,grid))
    for name,g,rr,pp in [('original',grid,reach,paths),('clipped_experimental',alt,reach2,paths2)]:
        np.save(a.out/(name+'.npy'),g,allow_pickle=False);draw_map(g,meta,rr,pp,a.out/(name+'.png'))
    # Save preliminary report even if attribution fails.
    def save(): (a.out/'GEOMETRY_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
    save()
    try:report['bottleneck_nearest_models']=attribution(a.source,meta,old)
    except Exception as ex:report['attribution_error']=repr(ex)
    save()
    print(json.dumps({k:report[k] for k in ('mode','margin_m','original_projection','height_clipped_projection_experimental','occupied_cells_original','occupied_cells_clipped')},indent=2))
if __name__=='__main__':main()
