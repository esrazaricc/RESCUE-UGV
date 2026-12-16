import argparse,json,sys,shutil,webbrowser,os,time,tempfile,zipfile
from pathlib import Path
from trial import run,evaluate
parser=argparse.ArgumentParser()
parser.add_argument('--world',type=Path)
parser.add_argument('--rescue',nargs='?',const=Path.home()/'rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf',type=Path)
parser.add_argument('--gazebo',action='store_true')
parser.add_argument('--seed',type=int,default=42)
parser.add_argument('--no-open',action='store_true')
args=parser.parse_args()
dest=Path('/mnt/c/Users/Esra/Downloads')
if not dest.is_dir():dest=Path.cwd()
out=Path(tempfile.mkdtemp(prefix="R141_",dir=dest))
def diagnostic(t,e,tb):
    import traceback
    (out/"error.txt").write_text("".join(traceback.format_exception(t,e,tb)))
    print("HOLD",e,"\nKANIT",shutil.make_archive(str(out),"zip",out),flush=True)
    sys.__excepthook__(t,e,tb)
sys.excepthook=diagnostic
results=[]
cases=[(args.world,'regular')] if args.world else [(Path('worlds')/(s+'.sdf'),'regular') for s in ('A','B','C','empty')]+[(Path('worlds/C.sdf'),'opaque')]
if args.rescue:cases=[(args.rescue,'regular')]
elif args.gazebo and not args.world:cases=[(Path('worlds/C.sdf'),'regular')]
for i,(path,mode) in enumerate(cases):
    d=out/('run'+str(i+1))
    d.mkdir()
    scene=d/'input.sdf'
    offset=[0,0]
    if args.rescue:
        from convert import convert
        offset=convert(path,scene)
    else:shutil.copyfile(path,scene)
    driver=None
    try:
        if args.gazebo:
            from gazebo import Lab
            # Construct a whitelisted world; never execute arbitrary input plugins.
            from worlds import generate
            from sensor import scene as load_scene
            if args.rescue:shutil.copyfile(scene,d/'lab.sdf')
            else:generate(d/'lab.sdf',*load_scene(scene))
            driver=Lab(d/'lab.sdf',d)
            driver.ready()
        report=run(scene,args.seed,mode,d,driver.drive if driver else lambda p:p)
    finally:
        if driver:driver.close()
    ev=evaluate(scene,d)
    coords=[[round(a+b,3) for a,b in zip(t['xy'],offset)] for t in report['tracks']]
    (d/'world_xy.json').write_text(json.dumps(dict(origin_world=offset,estimated_world_xy=coords)))
    print('WORLD XY',coords)
    from search import combine
    for n,scan in enumerate(report['scans']):scan['tracks']=combine(report['scans'][:n+1])
    label=path.stem if mode=='regular' else 'C · Sinyal geçmiyor'
    results.append(dict(label=label,mode=mode,seed=args.seed,engine='Gazebo' if args.gazebo else 'Python',report=report,ev=ev))
html=Path('view.html').read_text().replace('/*DATA*/',json.dumps(results).replace('<','\\u003c'))
file=out/'R14.html'
file.write_text(html)
(out/'summary.json').write_text(json.dumps([{k:v for k,v in item.items() if k!='report'} for item in results],indent=2))
archive=shutil.make_archive(str(out),'zip',out)
print('RAPOR',file,'\nKANIT',archive)
if not args.no_open and dest.is_absolute() and str(file).startswith('/mnt/c/') and shutil.which('explorer.exe'):
    import subprocess
    subprocess.run(['explorer.exe',subprocess.check_output(['wslpath','-w',str(file)],text=True).strip()],check=False)
