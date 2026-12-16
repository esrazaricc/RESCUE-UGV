#!/usr/bin/env python3
"""Apply only Sevde's verified SLAM change and create new wheel-calibrated worlds; no ROS commands."""
import argparse, hashlib, json, os, shutil, tempfile, xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path

def sha(b): return hashlib.sha256(b).hexdigest()
def require(ok,msg):
    if not ok: raise SystemExit('BLOCKED: '+msg)
def replace_once(b,old,new):
    require(b.count(old)==1, 'expected exactly one parameter occurrence')
    return b.replace(old,new,1)
def atomic(p,b):
    fd,tmp=tempfile.mkstemp(prefix='.'+p.name+'.',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f: f.write(b)
        os.chmod(tmp,p.stat().st_mode & 0o777 if p.exists() else 0o644)
        os.replace(tmp,p)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)
def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=Path.home()/'rescue_ugv');a.add_argument('--experiment',type=Path,default=Path.home()/'rescue_ugv_deney_odomv2');a.add_argument('--apply',action='store_true');a=a.parse_args()
    rel=Path('rescue_nav2_jazzy_integration/config/rescue_slam_params.yaml'); p=a.root/rel
    old=p.read_bytes(); exp=(a.experiment/rel).read_bytes()
    oldhash='b391bd6e20f582db009325e97f10aa247996be002e56566a3ffb7d0bbb17b90b'; newhash='ae0e70b3021569cc658ab88dbb848f32d365ac12e0f1959553cde49209318162'
    require(sha(exp)==newhash,'experiment SLAM hash differs')
    require(sha(old) in (oldhash,newhash),'main SLAM hash differs')
    if sha(old)==oldhash: require(replace_once(old,b'check_min_dist_and_heading_precisely: false',b'check_min_dist_and_heading_precisely: true')==exp,'SLAM changes exceed verified parameter')
    worlds=a.root/'sevde_delivery/worlds'; changes=[]
    for src,dst,digest in [('rescue_thermal_world_aerial_odom_calib_v1.sdf','rescue_thermal_world_aerial_odom_calib_v2.sdf','4aa15db957b482e6616ad3fb68c7d298c46557dc01a0ca48fcd8c1dceb613d84'),('rescue_thermal_world_w2_pose_capture_v1.sdf','rescue_thermal_world_w2_pose_capture_odomv2.sdf','749f724cd2c5bf488a1d05d5ec8b66c6236d90393f3ef1312119b720954125f3')]:
        s=worlds/src;d=worlds/dst;b=s.read_bytes();require(sha(b)==digest,f'{src} hash differs');n=replace_once(b,b'<wheel_separation>0.725</wheel_separation>',b'<wheel_separation>0.7600</wheel_separation>');ET.fromstring(n);require(not d.exists() or d.read_bytes()==n,f'{dst} already exists with different content');changes.append((s,d,n))
    print('ODOMV2_PREFLIGHT_OK',flush=True)
    if not a.apply:return
    backup=a.root/'recovery_backups'/('odomv2_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));backup.mkdir(parents=True)
    shutil.copy2(p,backup/p.name)
    for s,d,n in changes:
        if not d.exists():atomic(d,n)
    if old!=exp:atomic(p,exp)
    report={'slam_sha256':sha(p.read_bytes()),'backup':str(backup/p.name),'worlds':[{'file':str(d),'sha256':sha(d.read_bytes()),'source_sha256':sha(s.read_bytes())} for s,d,n in changes], 'motion_authorized':False,'live_validation_of_new_main_worlds':False}
    (backup/'integration_manifest.json').write_text(json.dumps(report,indent=2))
    print('ODOMV2_INTEGRATION_OK',json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
