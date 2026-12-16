import json,time,sys
from pathlib import Path
import rclpy
from rosgraph_msgs.msg import Clock
from rclpy.qos import qos_profile_sensor_data

def main(d):
    rclpy.init()
    n=rclpy.create_node('r19_preflight')
    try:
        times=[]
        def tick(m):times.append(m.clock.sec*10**9+m.clock.nanosec)
        sub=n.create_subscription(Clock,'/clock',tick,qos_profile_sensor_data)
        required=['/clock','/map','/tf','/rescue_ugv/scan','/model/rescue_ugv/odometry']+['/aerial/'+k+s for k in ('rgb','depth','thermal') for s in ('','/camera_info')]
        end=time.monotonic()+10
        while time.monotonic()<end:
            rclpy.spin_once(n,timeout_sec=.1)
            if len(times)>2 and times[-1]-times[0]>200000000 and all(n.count_publishers(t) for t in required):break
        counts={t:n.count_publishers(t) for t in required}
        missing=[k for k,v in counts.items() if not v]
        ok=bool(len(times)>2 and times[-1]>times[0] and all(a<=b for a,b in zip(times,times[1:])) and counts['/clock']==1)
        report=dict(publishers=counts,clock_ok=ok,missing=missing,clock_messages=len(times),motion_authorized=False)
        (d/'preflight.json').write_text(json.dumps(report,indent=2))
        print('CLOCK_OK',ok,'MISSING',missing)
        if not ok or missing:raise SystemExit('HOLD ROS_INPUTS')
    finally:
        n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main(Path(sys.argv[1]))
