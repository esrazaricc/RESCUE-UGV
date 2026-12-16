#!/usr/bin/env python3
"""Install only against the exact archived originals; back up before replacing."""
import argparse
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime

BASE=Path(__file__).resolve().parent
MGR=Path('rescue_v4_live/Sevde_Simulasyon_Yonetimi_v4')
LAUNCH=Path('rescue_ugv/rescue_nav2_jazzy_integration/launch')
FILES=[(LAUNCH/'rescue_nav2_low_lidar_rpp.launch.py','c9df2fdcc62a0b3887d2988ccef3f46dae6c851957656e24084f5cb3e9167072'),
       (MGR/'rescue_baslat.sh','af11592000649a311ad02df1c3c0e546ee04b4af0772983216157af961b7b172'),
       (LAUNCH/'rescue_slam_startup_gate.py',None)]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def replace(src,dst,mode):
    fd,name=tempfile.mkstemp(prefix='.'+dst.name+'.',dir=dst.parent)
    os.close(fd)
    try:
        shutil.copyfile(src,name); os.chmod(name,mode); os.replace(name,dst)
    finally:
        if os.path.exists(name): os.unlink(name)

def install(home):
    run=home/MGR/'.run'; run.mkdir(exist_ok=True)
    with (run/'lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for p in run.glob('*.pid'):
            fields=p.read_text().split()
            if fields and fields[0].isdigit() and Path('/proc',fields[0]).exists():
                raise RuntimeError(f'Active or stale PID needs inspection: {p}; stop session first')
        plan=[]
        for rel,old in FILES:
            dst=home/rel; src=BASE/rel.name
            if dst.is_file() and sha(dst)==sha(src): continue
            if old is None:
                if dst.exists(): raise RuntimeError(f'Unexpected existing file: {dst}')
            elif not dst.is_file() or sha(dst)!=old:
                raise RuntimeError(f'Original differs from diagnostic archive: {dst}')
            plan.append((src,dst,rel))
        if not plan: print('STARTUP_V1_ALREADY_INSTALLED');return
        # Precheck all source files before writing.
        for src,_,_ in plan:
            if src.suffix=='.py': compile(src.read_text(),str(src),'exec')
            else: subprocess.run(['bash','-n',str(src)],check=True)
        backup=home/'rescue_debug'/('startup_staged_v1_backup_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
        backup.mkdir(parents=True)
        for _,dst,rel in plan:
            if dst.exists():
                b=backup/rel; b.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(dst,b)
        changed=[]
        try:
            for src,dst,rel in plan:
                mode=(dst.stat().st_mode & 0o777) if dst.exists() else 0o644
                replace(src,dst,mode); changed.append((dst,rel))
                if sha(dst)!=sha(src): raise RuntimeError(f'Hash verification failed: {dst}')
        except Exception:
            for dst,rel in reversed(changed):
                b=backup/rel
                if b.exists(): replace(b,dst,b.stat().st_mode & 0o777)
                else: dst.unlink(missing_ok=True)
            raise
        print('BACKUP_DIR',backup)
        for _,dst,_ in plan: print('INSTALLED',dst,sha(dst))
        print('STARTUP_V1_INSTALLED')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--home',type=Path,default=Path.home()); args=p.parse_args()
    try: install(args.home.resolve())
    except Exception as e: print('INSTALL_FAILED',str(e),file=sys.stderr);raise SystemExit(1)
