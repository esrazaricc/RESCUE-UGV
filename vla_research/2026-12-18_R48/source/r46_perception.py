"""V10's actual perception node + R41 native air + original ONNX. No movement here."""
import collections, hashlib, json, sys
from pathlib import Path
import numpy as np
import rclpy
from std_msgs.msg import String
from live_node import V9Node,img_array
from vla_interface import to_json
from native_air39 import NativeAir
from direct640 import install
sys.path.insert(0,str(Path.home()/'R27_VLA'))
from vla_runtime import Runtime,packet,decision

def ns(m):return int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
class Live(V9Node):
    def __init__(self):
        super().__init__();self.native=NativeAir();self.rt=Runtime();self.gs=collections.deque(maxlen=16)
        self.model_pub=self.create_publisher(String,'/rescue/r46/model',10)
        install(self);self.create_timer(.03,self.pump);self.last_model=0
        print('R46_NATIVE_VLA_READY',flush=True)
    def pump(self):
        items=[];self.native.pump(lambda s,k,m:items.append((s,k,m)))
        for s,k,m in sorted(items,key=lambda v:(ns(v[2]),v[1]=='rgb')):self._img(s,k,m)
    def _process(self,src,m,part):
        super()._process(src,m,part)
        if not hasattr(self,'rt') or not self.last_env:return
        t=ns(m);env=self.last_env
        if env.get('source')!=src or env.get('stamp_ns')!=t:return
        if not env.get('frame_check',{}).get('process'):return
        if any(w.startswith(('AERIAL_STEP_ERROR','GROUND_STEP_ERROR','WORLD_MAP_TRANSFORM_UNAVAILABLE')) for w in env.get('warnings',[])):return
        if any(f in ('STALE','DESYNC') or f.startswith(('MISSING:','SENSOR_STALLED:')) for f in env.get('frame_check',{}).get('flags',[])):return
        env=json.loads(to_json(env))
        if any(part.get(k) is None or abs(ns(part[k])-t)>50_000_000 for k in ('thermal','depth')):return
        rgb=img_array(m,'rgb');thermal=img_array(part['thermal'],'thermal');depth=img_array(part['depth'],'depth')
        raw=dict(rgb=rgb,thermal=thermal,depth=depth)
        if src=='ground':self.gs.append((t,raw));return
        cas=getattr(self,'cascade',{}) or {};cs=cas.get('candidates',[])
        print('R47_AIR_FRAME',t,'RAW',len(cs),'STRICT',sum(bool(c.get('cascade',{}).get('consumable')) for c in cs),'TF_MISSING',self.stats_v91.get('aerial_tf_missing'),flush=True)
        if cs:
            print('R47_CANDIDATE_AUDIT',json.dumps([dict(priority=c.get('priority'),rgb=c.get('rgb_support'),thermal=c.get('thermal_support'),depth=c.get('depth_valid'),tf=(c.get('position_map_m') or {}).get('tf_lookup'),map_status=c.get('map_status'),accepted=bool(c.get('cascade',{}).get('consumable'))) for c in cs]),flush=True)
        g=next(((gt,v) for gt,v in reversed(self.gs) if 0<=t-gt<=500_000_000),None)
        if g is None or t<=self.last_model:return
        try:
            txt='Kazazede adayini dogrula.'
            inp,slots=packet(g[1],raw,env,g[0],t,txt);y,ms=self.rt.infer(inp)
            d=decision(y,slots,txt,'LIVE_WSL_R46',ms)
            d.update(aerial_ns=t,ground_ns=g[0],content_sha256=hashlib.sha256(b''.join(v[k].tobytes() for v in (g[1],raw) for k in ('rgb','thermal','depth'))).hexdigest())
            self.model_pub.publish(String(data=json.dumps(d,allow_nan=False)));self.last_model=t
            print('R46_VLA',d['raw_action'],(d['selected_target'] or {}).get('target_id'),'MS',round(ms,2),flush=True)
        except Exception as e:self.get_logger().error('R46_INFERENCE_REJECT '+repr(e))

def main():
    rclpy.init();n=Live()
    try:rclpy.spin(n)
    except KeyboardInterrupt:pass
    finally:n.native.close();n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
