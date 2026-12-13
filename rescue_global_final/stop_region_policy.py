"""Read-only conservative clearance bounds for staging terminal regions."""
import math
import numpy as np

STOP_MARGIN_M = .25  # Development envelope: goal tolerance .15 + .10 residual budget.

def point_report(guard, point, targets=(), radius=0.):
    p=np.asarray(point,dtype=float)[:2]
    if p.shape != (2,) or not np.isfinite(p).all() or not math.isfinite(radius) or radius<0:
        raise ValueError('INVALID_STOP_REGION')
    f=(p-guard.origin)@guard.rot/guard.res
    ix,iy=np.floor(f).astype(int)
    report={'point_xy':p.tolist(),'radius_m':radius,'cell_xy':[int(ix),int(iy)],'reasons':[]}
    if not(0<=ix<guard.g.shape[1] and 0<=iy<guard.g.shape[0]):
        report['reasons']=['OUTSIDE_MAP'];report['verified']=False;return report
    # Identical point bound to MapGuard. Distance to a fixed closed obstacle set
    # is 1-Lipschitz, so subtracting radius covers all positions in the disk.
    margin=(np.linalg.norm(f-[ix,iy]-.5)+math.sqrt(.5))*guard.res
    known=float(guard.known[iy,ix]-margin);obs=float(guard.obs[iy,ix]-margin)
    req_known=float(math.hypot(.58,.57)+guard.res/4)
    distances=[math.dist(p,np.asarray(t,dtype=float)[:2]) for t in targets]
    target=min(distances) if distances else None
    report.update(cell_value=int(guard.g[iy,ix]),known_clearance_lower_m=known,obstacle_clearance_lower_m=obs,known_region_lower_m=known-radius,obstacle_region_lower_m=obs-radius,required_known_m=req_known,required_route_obstacle_m=1.,required_stop_obstacle_m=1.3,nearest_target_m=target,required_target_m=1.8)
    if guard.g[iy,ix]!=0:report['reasons'].append('CELL_NOT_FREE')
    if known-radius<req_known:report['reasons'].append('KNOWN_FOOTPRINT')
    if obs-radius<1.:report['reasons'].append('ROUTE_CLEARANCE')
    if obs-radius<1.3:report['reasons'].append('STOP_CLEARANCE')
    if target is not None and target-radius<1.8:report['reasons'].append('TARGET_STANDOFF')
    report['verified']=not report['reasons'];return report
