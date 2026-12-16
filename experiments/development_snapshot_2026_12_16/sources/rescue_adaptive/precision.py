"""Adjust only the active simulation controller's arrival radius."""
import json,math,sys,time
from pathlib import Path
KEY='general_goal_checker.xy_goal_tolerance'
LIMIT=.08

def configure(read,write):
    def checked():
        value=read()
        if type(value) is not float or not math.isfinite(value) or value<=0:
            raise ValueError('Geçersiz XY toleransı '+repr(value))
        return value
    old=checked()
    expected=min(old,LIMIT)
    if old>expected:write(expected)
    new=checked()
    if abs(new-expected)>1e-8:raise RuntimeError('XY toleransı doğrulanamadı')
    return dict(parameter=KEY,before_m=old,after_m=new,world_limit_m=.20)

def main(folder):
    import rclpy
    from rcl_interfaces.srv import GetParameters,SetParameters
    from rclpy.parameter import Parameter
    rclpy.init(args=[])
    n=rclpy.create_node('maze_precision_check')
    try:
        def call(kind,name,**kwargs):
            client=n.create_client(kind,'/controller_server/'+name)
            if not client.wait_for_service(timeout_sec=12):raise RuntimeError(name+' servisi bulunamadı')
            f=client.call_async(kind.Request(**kwargs))
            rclpy.spin_until_future_complete(n,f,timeout_sec=8)
            if not f.done():raise TimeoutError(name)
            return f.result()
        def read():
            return call(GetParameters,'get_parameters',names=[KEY]).values[0].double_value
        def write(x):
            p=Parameter(KEY,value=x).to_parameter_msg()
            res=call(SetParameters,'set_parameters',parameters=[p]).results[0]
            if not res.successful:raise RuntimeError(res.reason)
        result=configure(read,write)
        print('XY_CHECK',json.dumps(result),flush=True)
        (folder/'precision.json').write_text(json.dumps(result,indent=2))
    finally:
        n.destroy_node()
        rclpy.shutdown()
if __name__=='__main__':main(Path(sys.argv[1]))
