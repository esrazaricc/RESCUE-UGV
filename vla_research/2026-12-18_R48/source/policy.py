"""Pure mission policy; model's raw label never rewritten as a model prediction."""
import math

def select(model, rows, now, reported=()):
    if not model or model.get('raw_action')!='VERIFY': return None
    t=model.get('selected_target') or {}; tid=t.get('target_id')
    if not tid or tid in reported or not (0<=now-model.get('aerial_ns',-10**20)<=30_000_000_000):return None
    v=next((v for v in rows if v.get('target_id')==tid),None)
    if not v or not v.get('eligible_for_visit') or v.get('reported'):return None
    a=v.get('r18_task') or {}; sig=a.get('target_uncertainty',v.get('position_sigma_m'))
    xy=a.get('target_xy_map',v.get('map_xy')); pred=t.get('map_xy_provisional')
    if not isinstance(sig,(int,float)) or not math.isfinite(sig) or not 0<sig<=1:return None
    if not (isinstance(xy,list) and isinstance(pred,list) and len(xy)==len(pred)==2 and all(isinstance(x,(int,float)) and math.isfinite(x) for x in xy+pred)):return None
    if math.dist(xy,pred)>.30:return None
    if t.get('association') in ('AMBIGUOUS','IDENTITY_CONFLICT'):return None
    return tid

def next_visit(tid, record, attempts):
    if record.get('visit_verified') is True and not record.get('visit_contradicted_by'):return 'REPORT'
    if record.get('visit_contradicted_by') in ('AMBIGUOUS','POSITION_INCONSISTENT','UNKNOWN_TARGET','NO_TARGET_POSITION'):return 'HOLD'
    if attempts>=3:return 'HOLD'
    return 'APPROACH'
