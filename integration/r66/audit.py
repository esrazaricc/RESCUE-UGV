"""Read Gazebo text only after the driving processes have exited."""
import math,re,json,bisect
def parse(f):
    stamp=None
    key=None
    for line in f:
        if line.startswith(('header {','pose {')):
            key=line.split()[0]
            block=[]
        elif key and line.startswith('}'):
            s=''.join(block)
            def value(name,default=0.):
                m=re.search(r'\b'+name+r':\s*([-+0-9.eE]+)',s)
                return float(m[1]) if m else default
            if key=='header':
                stamp=int(value('sec'))*10**9+int(value('nsec')) if 'stamp {' in s else None
            elif stamp and re.search(r'\bname:\s*"rescue_ugv"',s):
                if 'position {' in s and 'orientation {' in s:
                    pos,s=s.split('orientation {',1)
                    x,y,z,w=[value(i) for i in 'xyzw']
                    if abs(x*x+y*y+z*z+w*w-1)<.001:
                        s=pos
                        yield stamp,[value('x'),value('y'),math.atan2(2*(w*z+x*y),1-2*(y*y+z*z))]
            key=None
        elif key: block.append(line)
def compare(samples,frames):
    times=sorted(samples);out=[]
    for r in frames:
        t=r['stamp_ns'];i=bisect.bisect_left(times,t)
        if not times:break
        j=min(times[max(i-1,0):i+1],key=lambda x:abs(x-t))
        if abs(j-t)>50000000:continue
        a,b=samples[j],r['map_pose']
        out.append(dict(t=t,offset_ns=j-t,xy_m=math.dist(a[:2],b[:2]),yaw_deg=abs(math.degrees(math.remainder(a[2]-b[2],math.tau)))))
    return out
def finish(d):
    raw=d/'reference.txt'
    if not raw.exists():return
    with raw.open(errors='replace') as f:samples=dict(parse(f))
    loc=json.loads((d/'localization.json').read_text()) if (d/'localization.json').exists() else {}
    frames=[]
    for k in ('V001','V003','V004','V002'):
        log=d/k/'localization.json'
        if log.exists():frames.extend(json.loads(log.read_text()).get('frames',[]))
    rows=compare(samples,frames)
    report=dict(evaluation_only=True,registration_validated=False,used_for_control=False,reference_count=len(samples),frames=len(frames),matched=len(rows),errors=rows,poses=samples)
    if rows:
        for key in ('xy_m','yaw_deg'):
            v=sorted(r[key] for r in rows)
            report[key]=dict(median=v[len(v)//2],p90=v[math.ceil(len(v)*.9)-1],maximum=max(v))
    else:
        with raw.open(errors='replace') as f:report['diagnostic']=f.read(1500)
    (d/'audit.json').write_text(json.dumps(report))
    print('REFERENCE_MATCHES',len(rows),'/',len(frames),report.get('xy_m','NO_DATA'))
def test():
    import io
    msg='header {\n  stamp {\n    sec: 3\n    nsec: 12\n  }\n}\npose {\n  name: "rescue_ugv"\n  position {\n    x: -7\n    y: 1\n  }\n  orientation {\n    w: 1\n  }\n}\n'
    samples=dict(parse(io.StringIO(msg+msg.replace('rescue_ugv','other'))))
    assert samples=={3000000012:[-7,1,0]}
    frames=[dict(stamp_ns=t,map_pose=[-7,2,math.tau]) for t in (3000000000,3200000000)]
    e=compare(samples,frames)
    assert len(e)==1 and e[0]['xy_m']==1 and e[0]['yaw_deg']==0
if __name__=='__main__':test()
