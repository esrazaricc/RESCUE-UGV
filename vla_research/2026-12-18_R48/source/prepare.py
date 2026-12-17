"""Prepare a fresh, isolated V10 copy, never edit reference V10 or R41."""
import argparse,hashlib,json,shutil,sys,zipfile,os
from pathlib import Path
from arrival_config import prepare
from patch47 import patch_manager,patch_explorer
HERE=Path(__file__).resolve().parent
WORLD='c6321b9b54f718e420a5c9417140be104190117a9a32895cc665472578b08e6f'
MAP='71e31711be78c72644392e9dd942798c2ecc98f08fa5bc1c8ae8a53d41bbffb2'
GATE='517a1cbe24c86600a19b6bb267858ea052c14943e50cba9ae002cd56cc959066'
WATCHDOG='d399dc53f9d29c0882aefac8cac3b0b59d89910875d969db5bf58e6916ffdf18'
MODELS={'v4_kara_320.onnx':'97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','hava_320.onnx':'6a53d8f2493ef89778b9167338286f93d7c77b81fafb989e5fdd46cc1e4dc47c','hava_yolo11n_640.onnx':'2a875a1c974ae4d6dc6957dd691b30e109dff98615c738a665a7266b954ece70'}
def require(x,m):
    if not x:raise RuntimeError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sub(s,a,b):
    require(s.count(a)==1,'EXPECTED_SOURCE_FRAGMENT '+a);return s.replace(a,b)
def patch(r):
    p=r/'rescue_vla_baslat.sh';s=p.read_text()
    s=sub(s,'python3 "$R/sim_test/tools/sdf_local.py" "$WORLD" "$LOG/world_local.sdf" "$ROOT" > "$LOG/sdf_local.log" 2>&1 || { cat "$LOG/sdf_local.log"; exit 1; }','cp -- "$WORLD" "$LOG/world_local.sdf"')
    s=sub(s,'--sim "$LOG/world_local.sdf" --reg "$REG"','--sim "$LOG/world_local.sdf" --map "$R48_FIXTURE/enkaz.yaml" --amcl "$HOME/R27_VLA/amcl.yaml" --nav2 "$R/r46_nav.yaml" --reg "$REG"')
    # Force use of explicit fixture contract, never create fabricated registration score.
    s=sub(s,'if [[ -z $REG ]]; then','if [[ -z $REG ]]; then echo "R46_REQUIRES_EXPLICIT_FIXTURE_REG"; exit 2; fi\nif false; then')
    p.write_text(s)
    p=r/'nav2_amcl_baslat.sh';s=p.read_text()
    s=sub(s," '/aerial/rgb@sensor_msgs/msg/Image[gz.msgs.Image' \\\n    '/aerial/thermal@sensor_msgs/msg/Image[gz.msgs.Image' '/aerial/depth@sensor_msgs/msg/Image[gz.msgs.Image'",'')
    # The previous line now still has a shell continuation to --ros-args.
    s=sub(s,'start gate python3 -u "$NAVDIR/scripts/rescue_nav2_watchdog_bridge.py" --mode bridge --execute-sim','start gate python3 -u "$R/r46_lease_gate.py"')
    s=sub(s,'start perception "$PY" -u "$R/live_node.py"','start perception "$PY" -u "$R/r46_perception.py"')
    p.write_text(s)
    p=r/'vla_bridge/vla_mission_manager.py';s=p.read_text()
    anchor='if v.get("map_xy") is None:\n                    return "TARGET_HAS_NO_MAP_POSITION"'
    s=sub(s,anchor,anchor+'\n                base = self.cand_tasks.get(tid)\n                sig = (base or {}).get("target_uncertainty") if base else v.get("sigma_h_m")\n                if not isinstance(sig,(float,int)) or not math.isfinite(sig) or not 0 < sig <= 1.0:\n                    return "UNCERTAINTY_OUT_OF_CONTRACT"')
    s=sub(s,'v.get("sigma_h_m") or 0.5','v.get("sigma_h_m")')
    s=sub(s,'round(min(max(sig, 1e-3), 1.0), 3)','round(sig, 6)')
    p.write_text(patch_manager(s))
    # Store the TF2 result evaluated at the requested sensor time, not synthetic +/-1 ms samples.
    p=r/'live_node.py';s=p.read_text()
    old='''                for dt in (-10**6, 10**6):
                    self.lp.add_aerial_transform(stamps["rgb"] + dt, "map", "aerial_recon/sensor_link/aerial_rgb_optical",
                                                 (tr.x, tr.y, tr.z), (r.x, r.y, r.z, r.w))'''
    new='''                if self._ns(t.header.stamp) != stamps["rgb"]:
                    self.stats_v91["aerial_tf_missing"] += 1
                    self.get_logger().warn("R47_TF_STAMP_MISMATCH")
                    return
                ok, why = self.lp.add_aerial_transform(stamps["rgb"], "map", "aerial_recon/sensor_link/aerial_rgb_optical",
                                                       (tr.x, tr.y, tr.z), (r.x, r.y, r.z, r.w))
                if not ok:
                    self.stats_v91["aerial_tf_missing"] += 1
                    self.get_logger().warn("R47_TF_BUFFER_REJECT " + str(why))
                    return'''
    p.write_text(sub(s,old,new))
    p=r/"vla_bridge/aerial_explorer.py";p.write_text(patch_explorer(p.read_text()))
    shutil.copy2(HERE/"patch47.py",r/"vla_bridge/patch47.py")
    # Cancel race: if a cancel arrived before the goal handle, cancel once accepted.
    p=r/'vla_bridge/r18_nav2_adapter.py';s=p.read_text()
    s=sub(s,'self.goal_handle = f.result()\n        self.status(task, "NAVIGATING", nav=nav)','self.goal_handle = f.result()\n            if tid in self.cancel_req:\n                self.goal_handle.cancel_goal_async()\n        self.status(task, "NAVIGATING", nav=nav)')
    p.write_text(s)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('v10_zip',type=Path);ap.add_argument('dest',type=Path);a=ap.parse_args();h=Path.home();root=h/'rescue_ugv';fix=Path(os.environ['R48_FIXTURE']).resolve();nav=root/'rescue_nav2_jazzy_integration'
    manifest=json.loads((fix/'fixture_manifest.json').read_text());require(manifest['base_world_sha256']==WORLD and manifest['contract']=='STATIC_MAP_BUILT_FROM_THIS_EXACT_SIMULATION_WORLD','FIXTURE_MANIFEST');require(sha(fix/'enkaz.yaml')==manifest['yaml_sha256'],'MAP_YAML_HASH')
    for p,d in [(fix/'test.sdf',manifest['world_sha256']),(fix/'enkaz.pgm',manifest['map_sha256']),(nav/'scripts/rescue_nav2_watchdog_bridge.py',GATE),(root/'scripts/safety_watchdog_v2.py',WATCHDOG)]:require(p.is_file() and sha(p)==d,'FIXTURE_OR_SAFETY_HASH '+str(p))
    for p in (fix/'enkaz.yaml',h/'R27_VLA/amcl.yaml',nav/'config/rescue_nav2_params_rpp.yaml'):require(p.is_file(),'MISSING '+str(p))
    with zipfile.ZipFile(a.v10_zip) as z:
        require(all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in z.namelist()),'BAD_ZIP_PATH');z.extractall(a.dest)
    r=a.dest/'ARZU_V10_20261217/rescue_vla_v10';require(r.is_dir(),'V10_LAYOUT')
    patch(r)
    for name in ('native_air39.py','direct640.py','policy.py','r46_perception.py','r46_controller.py','r46_lease_gate.py','patch47.py'):shutil.copy2(HERE/name,r/name)
    (r/'models').mkdir(exist_ok=True)
    for name,d in MODELS.items():
        p=h/'R27_VLA/arzu/models'/name;require(p.is_file() and sha(p)==d,'MODEL_HASH '+name);shutil.copy2(p,r/'models'/name)
    prepare(nav/'config/rescue_nav2_params_rpp.yaml',r/'r46_nav.yaml')
    (r/'r46_fixture_registration.json').write_text(json.dumps({'world_from_map':{'xy_m':[0.,0.],'yaw_deg':0.},'registration_validated':True,'source':'FIXTURE_ONLY_SDF_STATIC_MAP_CONSTRUCTION_SAME_AXES','independent_registration_validated':False,'world_sha256':manifest['world_sha256'],'map_sha256':manifest['map_sha256']},indent=2))
    print('R46_PREPARED',r,flush=True)
if __name__=='__main__':main()
