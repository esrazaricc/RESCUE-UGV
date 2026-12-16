from search63 import *
def replay(d):
    od=json.loads((d/'v6_odom.json').read_text())
    tr=TrackedGroundRuntime(ROOT/'tracking_config.json')
    i=0
    seen=0
    files=sorted(d.glob('v6_*.npz'))
    for p in files:
        with np.load(p) as z:a=dict(z)
        t=int(a.pop('stamp_ns'))
        while i<len(od) and od[i][0]<=t+50000000:
            tr.add_odometry(*od[i])
            i+=1
        out=tr.step(t,**a,sensor_stamps_ns=dict.fromkeys(a,t))
        json.dumps(out['targets'])
        seen+=bool(observations(out))
    return len(files),seen
def read(path):
    with zipfile.ZipFile(path) as z:
        return dict(np.load(io.BytesIO(z.read('SLAM_MAP.npz')))),json.loads(z.read('MAP_REPORT.json'))
if __name__=='__main__':
    for p in sys.argv[1:]:
        if Path(p).is_dir():print(p,replay(Path(p)),flush=True)
        else:print(p,options(*read(p),[]),flush=True)
