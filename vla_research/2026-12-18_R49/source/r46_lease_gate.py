"""Extra mission lease on top of unchanged original velocity safety gate."""
import os,time,json,sys
from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
p=Path.home()/'rescue_ugv/rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py'
s=spec_from_file_location('original_gate',p);g=module_from_spec(s);s.loader.exec_module(g)
orig=g.SafetyBridge.command_safe;lease=Path(os.environ['R46_LEASE'])
def checked(self):
    output,reason=orig(self)
    try:
        v=json.loads(lease.read_text());os.kill(v['pid'],0)
        if not 0<=time.monotonic()-v['monotonic']<=.8 or v['session']!=os.environ['R46_SESSION']:raise ValueError('stale')
    except Exception:return None,'R46_MISSION_LEASE_HOLD'
    return output,reason
g.SafetyBridge.command_safe=checked
if __name__=='__main__':sys.argv=[sys.argv[0],'--mode','bridge','--execute-sim'];g.main()
