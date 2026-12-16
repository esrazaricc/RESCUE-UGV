import contextlib,os,random
from trial import run,evaluate
from worlds import generate
from sensor import scene
from pathlib import Path
import json
def bench():
    stats=[]
    for seed in range(100,110):
        rng=random.Random(1600+seed)
        blocks=scene(Path('worlds/C.sdf'))[0]
        # Randomized debris geometry, with no more than one source per block.
        boxes=[(x+rng.uniform(-.3,.3),y+rng.uniform(-.3,.3),w,h) for x,y,w,h in blocks]
        coords=[(x+rng.uniform(-.5,.5),y+rng.uniform(-.5,.5)) for x,y,w,h in rng.sample(boxes,7)]
        for name,mode in [('A','regular'),('B','regular'),('C','regular'),('empty','regular'),('C','opaque'),('random','regular'),('variable','regular')]:
            out=Path('bench')/f'{name}_{mode}_{seed}'
            out.mkdir(exist_ok=True,parents=True)
            path=Path('worlds')/(name+'.sdf')
            if name=='variable':
                path=out/'variable.sdf'
                generate(path,boxes,coords[:(seed%7)+1])
            if name=='random':
                path=out/'random.sdf'
                generate(path,boxes,coords)
            with open(os.devnull,'w') as f,contextlib.redirect_stdout(f):
                run(path,seed,mode,out,lambda x:x)
                ev=evaluate(path,out)
            stats.append(dict(name=name,mode=mode,seed=seed,**ev))
    for n in sorted(set(x['name']+'_'+x['mode'] for x in stats)):
        a=[x for x in stats if x['name']+'_'+x['mode']==n]
        print(n,*(sum(r[k] for r in a) for k in ['matched','expected','extra']),sum(r['extra']==r['missed']==0 for r in a))
    Path('benchmark_results.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':bench()
