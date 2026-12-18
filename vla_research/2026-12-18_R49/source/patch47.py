from pathlib import Path
import math

def replace(s,a,b):
    if s.count(a)!=1: raise ValueError('expected single anchor '+repr(a))
    return s.replace(a,b)

def patch_manager(s):
    s=replace(s,'from rclpy.node import Node','from rclpy.node import Node\nfrom rclpy.clock import Clock, ClockType')
    s=replace(s,'self.create_timer(1.0, self._tick)','self.explore_after_sweep = 0\n        self.create_timer(1.0, self._tick)\n        self.heartbeat_clock = Clock(clock_type=ClockType.STEADY_TIME)\n        self.create_timer(0.5, self._status, clock=self.heartbeat_clock)')
    s=replace(s,'for k in ("lanes", "alt", "speed"):', 'self.explore_after_sweep = int((self.aerial or {}).get("sweep_id") or 0)\n        for k in ("lanes", "alt", "speed", "views"):')
    s=replace(s,'if self.state == "EXPLORING" and (self.aerial or {}).get("state") == "HOLDING":','if (self.state == "EXPLORING" and (self.aerial or {}).get("state") == "HOLDING"\n                and int((self.aerial or {}).get("sweep_id") or 0) > self.explore_after_sweep):')
    return s

def scan_views(pass_index):
    # General fixture area only. Full view then overlapping 18m views; second pass offset.
    q=7.2 if pass_index%2==0 else 8.7
    return [[0.,0.,30.],[-q,-q,18.],[q,-q,18.],[q,q,18.],[-q,q,18.],[0.,0.,30.]]

def checked_views(v):
    if not isinstance(v,list) or not 1<=len(v)<=24: raise ValueError('VIEW_LIST')
    out=[]
    for p in v:
        if not isinstance(p,list) or len(p)!=3 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in p): raise ValueError('VIEW_COORD')
        x,y,z=map(float,p)
        if abs(x)>15 or abs(y)>15 or not 12<=z<=30: raise ValueError('VIEW_BOUNDS')
        out.append((x,y,z))
    return out

def patch_explorer(s):
    s=replace(s,'import rclpy\n','import rclpy\nfrom patch47 import checked_views\n')
    s=replace(s,'"speed": float(d.get("speed") or a.speed)}','"speed": float(d.get("speed") or a.speed), "views": d.get("views")}')
    s=replace(s,'subprocess.run(["gz", "service", "-s", f"/world/{a.world}/{srv}", "--reqtype", reqtype,\n                        "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", req],\n                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=8)','result = subprocess.run(["gz", "service", "-s", f"/world/{a.world}/{srv}", "--reqtype", reqtype,\n                        "--reptype", "gz.msgs.Boolean", "--timeout", "3000", "--req", req],\n                        capture_output=True, text=True, timeout=8, check=True)\n        if "data: true" not in result.stdout: raise RuntimeError("GZ_SERVICE_REJECTED "+srv+" "+result.stdout[-300:])')
    # keep original place/TF; new fixed-view state machine with dwell and explicit failure.
    start='    sweep, t0, last, last_st = None, 0.0, -1e9, 0.0'
    end='    n.destroy_node()'
    i=s.index(start);j=s.index(end,i)
    s=s[:i]+'''    views, idx, dwell_sim, dwell_wall, last_st = None, 0, 0., 0., 0.
    try:
        while rclpy.ok():
            rclpy.spin_once(n, timeout_sec=0.02)
            with lock:
                cmd, st["cmd"] = st["cmd"], None
            if cmd == "HOLD":
                views = None
                # Remain at the last actual viewpoint (no extra camera jump while UGV drives).
                st.update(state="HOLDING", progress=None)
                status()
            elif isinstance(cmd, dict):
                views = checked_views(cmd.get("views"))
                idx = 0
                st["sweep_id"] += 1
                st.update(state="EXPLORING",progress=0.)
                status()
                place(*views[0]); dwell_sim, dwell_wall = now_s(), time.monotonic()
                print("R47_VIEW",st["sweep_id"],1,len(views),views[0],flush=True)
            if prev:
                tf(*prev["xyz"], n.get_clock().now().to_msg())
            if views is not None:
                wall_elapsed=time.monotonic()-dwell_wall
                sim_elapsed=now_s()-dwell_sim
                if sim_elapsed<0 or wall_elapsed>45:
                    raise RuntimeError("VIEW_CLOCK_TIMEOUT")
                if sim_elapsed>=4.0 and wall_elapsed>=4.0:
                    idx+=1;st["progress"]=round(idx/len(views),3)
                    if idx>=len(views):
                        views=None;st.update(state="HOLDING",progress=1.)
                        print("R47_SWEEP_DONE",st["sweep_id"],flush=True);status()
                    else:
                        place(*views[idx]);dwell_sim,dwell_wall=now_s(),time.monotonic()
                        print("R47_VIEW",st["sweep_id"],idx+1,len(views),views[idx],flush=True)
            if time.monotonic()-last_st>0.5:
                status();last_st=time.monotonic()
    except Exception as e:
        st.update(state="FAILED", progress=None);status()
        print("R47_AERIAL_FAILED",repr(e),flush=True)
        raise
'''+s[j:]
    return s

def patch_driver(s):
    s=replace(s,'from policy import select,next_visit','from policy import select,next_visit\nfrom patch47 import scan_views')
    s=replace(s,'self.log=open(a.log,','self.clock_ns=0;self.clock_progress=time.monotonic()\n        self.log=open(a.log,')
    a=s.index('        # Full area lanes;');b=s.index('    def rows(self)',a)
    s=s[:a]+'''        views=scan_views(self.sweeps)
        self.last_sweep=int((self.msg.get('aerial') or {}).get('sweep_id') or 0)
        self.sweeps+=1;self.send('EXPLORE',params=dict(views=views));self.phase='SCAN'
'''+s[b:]
    s=replace(s,"if now>self.end:return self.stop('MISSION_TIME_LIMIT')", "clock=self.get_clock().now().nanoseconds\n        if clock<self.clock_ns:return self.stop('CLOCK_REVERSED')\n        if clock>self.clock_ns:self.clock_ns=clock;self.clock_progress=now\n        if now>self.end:return self.stop('MISSION_TIME_LIMIT')\n        if ar.get('state')=='FAILED':return self.stop('AERIAL_FAILED')")
    s=replace(s,"if now-self.receipt.get('status',0)>5:return self.stop('MISSION_STATUS_STALE')", "if now-self.receipt.get('status',0)>5:return self.stop('MISSION_STATUS_STALE')\n        if st.get('session_id')!=self.a.session:return self.stop('MISSION_SESSION_MISMATCH')\n        if self.phase in ('NAV','VERIFY','HOLD_AIR') and now-self.clock_progress>5:return self.stop('SIM_CLOCK_STALLED')")
    s=replace(s,"if chosen and int(ar.get('sweep_id') or 0)>self.last_sweep and now-self.receipt.get('targets',0)<5:","if chosen and int(ar.get('sweep_id') or 0)>self.last_sweep and now-self.receipt.get('targets',0)<5 and now-self.receipt.get('model',0)<8:")
    s=replace(s,"if ar.get('state')=='HOLDING' and state=='IDLE':\n                if select(self.chosen", "if ar.get('state')=='HOLDING' and state=='IDLE':\n                if now-self.receipt.get('aerial',0)>3 or now-self.receipt.get('targets',0)>5:return self.stop('HOLD_OR_TARGET_STALE')\n                if select(self.chosen")
    return s
