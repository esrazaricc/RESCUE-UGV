from check import *
def analyze(path,old):
    a,m=read(path)
    with np.load(old) as z:cm=Cost(z['grid'],float(z['resolution']),z['origin'])
    records=[json.loads(l) for l in (path.parent/'events.jsonl').read_text().splitlines()]
    visited=[]
    for e in records:
        if e['status']=='STAGE_RESULT' and e['status_nav']=='REACHED_AND_STOPPED':
            r=json.loads((path.parent/(e['task']+'.out')).read_text().strip().splitlines()[-1])
            visited.append(r['final_pose'][:2])
    stats={}
    _,direct=proposals(a,m,visited,cm,stats)
    goals=transit(a,m,visited,[],cm,stats)
    print(json.dumps(dict(offline=True,stats=stats,direct=direct,transit=goals)))
if __name__=='__main__':analyze(Path(sys.argv[1]),Path(sys.argv[2]))
