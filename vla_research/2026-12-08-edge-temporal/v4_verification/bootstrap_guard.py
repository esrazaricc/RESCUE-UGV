"""Simulation-only alternative spin evidence. Does not change any map or path gate."""
import math
import numpy as np
from spin_policy import map_gate,scan_gate

def sparse_unknown_spin(grids, p, op, ranges, rmin, rmax, increment, geometry_ok, age_sim, age_wall):
    g,s,l=grids
    raw={name:map_gate(m.a,m.res,m.origin,xy,m.slam)
         for name,m,xy in [('global',g,p[:2]),('slam',s,p[:2]),('local',l,op[:2])]}
    def deny(reason,**extra):return dict(ok=False,reason=reason,**extra)
    if not raw['global']['ok'] or not raw['local']['ok']:
        return deny('COSTMAP_GATE')
    if raw['slam']['ok']:
        return dict(ok=True,reason='STRICT_THREE_MAPS')
    # Only sparse holes in an otherwise free SLAM disk, never a wall, map edge or uncertain occupied cell.
    sm=raw['slam']
    if sm['outside_cells'] or sm['lethal_cells'] or sm['center_cost']!=0 or sm['clearance_m'] is None or sm['clearance_m']<1.15:
        return deny('SLAM_OBSTACLE_OR_EDGE')
    if raw['global']['inflated_253_cells'] or raw['local']['inflated_253_cells']:
        return deny('INFLATED_COST_IN_SWEEP')
    if not geometry_ok:return deny('LIDAR_GEOMETRY_UNVERIFIED')
    if not (math.isfinite(age_sim) and math.isfinite(age_wall) and 0<=age_sim<=.3 and 0<=age_wall<=2.5):
        return deny('LIDAR_STALE')
    r=np.asarray(ranges,float)
    scan=scan_gate(r,rmin,rmax,increment)
    if not scan['ok'] or not (0<rmin<=.25 and rmax>=2 and 0<abs(increment)<=math.radians(1.1) and abs(abs(increment)*(len(r)-1)-2*math.pi)<=.05):
        return deny('LIDAR_COVERAGE_OR_CLEARANCE',scan=scan)
    # The Gazebo planar range scanner represents no returns by +inf.
    # No-return rays are not a physical-world safety certificate.
    gx,gy=(np.asarray(p[:2])-s.origin)/s.res
    radius=sm['radius_m'];n=math.ceil(radius/s.res)+2
    rr,cc=np.mgrid[math.floor(gy)-n:math.floor(gy)+n+1,math.floor(gx)-n:math.floor(gx)+n+1]
    mask=np.hypot(np.maximum(np.abs(cc+.5-gx)-.5,0),np.maximum(np.abs(rr+.5-gy)-.5,0))*s.res<=radius
    rr,cc=rr[mask],cc[mask]
    if (rr<0).any() or (cc<0).any() or (rr>=s.a.shape[0]).any() or (cc>=s.a.shape[1]).any():
        return deny('SLAM_OUTSIDE')
    v=s.a[rr,cc];u=v==-1
    if np.any((v!=0)&~u):return deny('SLAM_NONFREE')
    frac=float(u.mean())
    if not 0<frac<=.05:return deny('UNKNOWN_NOT_SPARSE',unknown_fraction=frac)
    # The unknown cells must lie outside the near-sensor blind zone, including cell corners.
    nearest=float(np.min(np.hypot(np.maximum(np.abs(cc[u]+.5-gx)-.5,0),np.maximum(np.abs(rr[u]+.5-gy)-.5,0))*s.res))
    if nearest<=max(.4,rmin+.05):return deny('UNKNOWN_NEAR_SENSOR',nearest_unknown_m=nearest)
    return dict(ok=True,reason='SIM_SPIN_SENSOR_CORROBORATION',unknown_fraction=frac,
                unknown_cells=int(u.sum()),nearest_unknown_m=nearest,scan=scan,
                age_sim_s=age_sim,age_wall_s=age_wall,no_map_edit=True,path_permission=False)

def spin_allowed(gates):
    return bool(gates['global']['ok'] and gates['local']['ok'] and
                (gates['slam']['ok'] or gates.get('sensor_support',{}).get('ok',False)))
