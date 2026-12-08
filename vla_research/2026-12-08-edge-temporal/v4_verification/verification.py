"""Conservative identity corroboration. Not a calibrated 3-D localization certificate."""
import math
from mission_core import Track, iou


def thermal_support(obs, evidence, stamps):
    if obs is None or not isinstance(evidence,dict): return False
    if evidence.get('status') != 'RGB_THERMAL_DEPTH_CANDIDATE': return False
    try:
        t=int(evidence['thermal_stamp_ns'])
        if t<=0 or any(abs(t-int(stamps[k]))>20_000_000 for k in ('rgb','depth')): return False
        for loc in evidence.get('locations',[]):
            if loc.get('status')!='RGB_SUPPORTED_SURFACE_CANDIDATE': continue
            if iou(obs['box'],loc['bbox'])<.30: continue
            d=float(loc['depth_median_m']); s=float(loc['depth_spread_m']); f=float(loc['valid_fraction'])
            if all(math.isfinite(v) for v in (d,s,f)) and .1<d<30 and 0<=s<=.5 and .5<=f<=1: return True
    except (KeyError,ValueError,TypeError,OverflowError): return False
    return False


class Corroboration:
    def __init__(self): self.track=Track()
    def update(self,obs,evidence,stamps):
        supported=thermal_support(obs,evidence,stamps)
        n=self.track.update(obs if supported else None,int(stamps['rgb']))
        return supported,n,self.track.confirmed()
    def clear(self): self.track.clear()
