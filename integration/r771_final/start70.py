from pathlib import Path
import subprocess,sys,json,os
B=Path(__file__).resolve().parent
os.chdir(B)
def execute(*args):
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)
def main():
    if (B/'R70_STOP').exists():raise SystemExit('R70_STOP present')
    execute('r70_live.py','--check')
    if '--check' in sys.argv:return
    base=B/'r70_runs'
    old=set(base.iterdir())
    print('SURVEY PANEL http://127.0.0.1:8767/',flush=True)
    execute('r70_live.py')
    fresh=list(set(base.iterdir())-old)
    if len(fresh)!=1:raise SystemExit('SURVEY_FOLDER_ERROR')
    d=fresh[0]
    print('SURVEY_OUTPUT',d,flush=True)
    if not (d/'r70.json').exists():raise SystemExit('NO_SURVEY_RESULT')
    report=json.loads((d/'r70.json').read_text())
    try:
        if report['status']!='PREVIEW_ONLY':
            print('HOLD',report['status']);return
        execute('r70_replan.py',d)
        if json.loads((d/'replan.json').read_text())['status']!='OFFLINE_GRID_PASS':
            print('HOLD MAP');return
        if '--survey' not in sys.argv:
            print('DRIVE PANEL http://127.0.0.1:8769/',flush=True)
            execute('drive70.py',d,'--gazebo')
    finally:
        if 'fit' in report:execute('score70.py',d)
if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:sys.exit(130)
    except subprocess.CalledProcessError as e:sys.exit(e.returncode)
