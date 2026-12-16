import argparse,json,sys,shutil,tempfile,subprocess,traceback
from pathlib import Path
from trial import run,evaluate
from search import combine
parser=argparse.ArgumentParser()
parser.add_argument('--rescue',nargs='?',const=Path.home()/'rescue_ugv/sevde_delivery/worlds/rescue_thermal_world_optimized_v1.sdf',type=Path)
parser.add_argument('--seed',type=int,default=42)
parser.add_argument('--no-open',action='store_true')
parser.add_argument('--test',action='store_true')
args=parser.parse_args()
dest=Path('/mnt/c/Users/Esra/Downloads')
if not dest.is_dir():dest=Path.cwd()
out=Path(tempfile.mkdtemp(prefix='R15_',dir=dest))
def diagnostic(t,e,tb):
    (out/'error.txt').write_text(''.join(traceback.format_exception(t,e,tb)))
    print('HOLD',e,'KANIT',shutil.make_archive(str(out),'zip',out))
    sys.__excepthook__(t,e,tb)
sys.excepthook=diagnostic
results=[]
cases=[('Enkaz','saha.sdf','regular')]
if args.test:cases.extend([('Taşınmış','moved.sdf','regular'),('Yedi','yedi.sdf','regular'),('Boş','empty.sdf','regular'),('Sinyal yok','saha.sdf','silent')])
for i,(label,name,mode) in enumerate(cases):
    d=out/('run'+str(i+1)); d.mkdir()
    scene=d/'input.sdf'
    offset=[0,0]
    if i==0 and args.rescue:
        from convert import convert
        offset=convert(args.rescue,scene)
    else:
        shutil.copyfile(name,scene)
        if name!='yedi.sdf':offset=json.loads(Path('origin.json').read_text())['origin_world']
    report=run(scene,args.seed,mode,d,lambda p:p)
    ev=evaluate(scene,d)
    coords=[[round(a+b,3) for a,b in zip(t['xy'],offset)] for t in report['tracks']]
    (d/'world_xy.json').write_text(json.dumps(dict(origin_world=offset,estimated_world_xy=coords,motion_authorized=False)))
    print('KARA',len(report['ground_tracks']),'BIRLESIK',len(coords),'WORLD XY',coords)
    for n,scan in enumerate(report['scans']):scan['tracks']=combine(report['scans'][:n+1])
    results.append(dict(label=label,mode=mode,seed=args.seed,engine='Python',offset=offset,report=report,ev=ev))
html=Path('view.html').read_text().replace('/*DATA*/',json.dumps(results).replace('<','\\u003c'))
file=out/'R15.html'
file.write_text(html)
(out/'summary.json').write_text(json.dumps([{k:v for k,v in item.items() if k!='report'} for item in results],indent=2))
archive=shutil.make_archive(str(out),'zip',out)
print('RAPOR',file,'\nKANIT',archive)
if not args.no_open and dest.is_absolute() and str(file).startswith('/mnt/c/') and shutil.which('explorer.exe'):
    import subprocess
    subprocess.run(['explorer.exe',subprocess.check_output(['wslpath','-w',str(file)],text=True).strip()],check=False)
