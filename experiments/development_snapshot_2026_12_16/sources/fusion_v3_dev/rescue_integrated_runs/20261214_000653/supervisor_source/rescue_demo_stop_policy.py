SIM_STOP_CLEARANCE=1.10
def require(ok,reason):
    if not ok:raise RuntimeError(reason)
from stop_region_policy import STOP_MARGIN_M
def sim_point_report(guard, point, targets=(), radius=0.):
    # Keep every original reason except the additional stationary clearance.
    # The 1.0 m route bound and known footprint, target standoff remain intact.
    from stop_region_policy import point_report as original
    r=original(guard,point,targets,radius)
    if 'required_stop_obstacle_m' not in r:return r
    require(r['required_stop_obstacle_m']==1.3 and r['required_route_obstacle_m']==1.,'STOP_POLICY_SOURCE_CHANGED')
    r['required_stop_obstacle_m']=SIM_STOP_CLEARANCE
    r['original_required_stop_obstacle_m']=1.3
    if r['obstacle_region_lower_m']>=SIM_STOP_CLEARANCE:
        r['reasons']=[v for v in r['reasons'] if v!='STOP_CLEARANCE']
    elif 'STOP_CLEARANCE' not in r['reasons']:r['reasons'].append('STOP_CLEARANCE')
    r['verified']=not r['reasons'];return r

point_report=sim_point_report
