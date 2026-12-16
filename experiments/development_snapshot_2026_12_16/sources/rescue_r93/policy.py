"""Offline evidence routing only. No command publishers or motion interfaces."""
import re
def normalize(text):
    return ' '.join(re.findall('[a-zçğıöşü]+',text.replace('İ','i').replace('I','ı').lower()))
conditional={normalize(t) for t in (
 'Hareket ederken önüne engel çıkarsa dur.',
 'Önünde engel varsa dur.',
 'Önüne engel çıkarsa dur.',
 'Engel görürsen dur.')}
def evaluate(text,proposal,sensor,*,locked=False,lidar_missing=False):
    cmd=normalize(text)
    if locked:return 'STOP','INTERLOCK'
    if lidar_missing:return 'STOP','LIDAR_MISSING'
    if cmd in conditional:
        if sensor=='CHANGE':return 'STOP','OBSTACLE_CHANGE'
        if sensor=='NO_CHANGE':return 'MONITOR_ONLY','CONDITION_NOT_OBSERVED'
        return 'HOLD','INSUFFICIENT_SENSOR_EVIDENCE'
    if re.search(r'\b(durma|durdurma|bekleme)\b',cmd):return 'HOLD','AMBIGUOUS'
    if re.search(r'\b(iptal|durdur|durmanı|sonlandır|bırak|kes|bekle|ilerleme|dur|kal)\b|geri çekiyorum',cmd):
        if re.search(r'\b(yaklaş|ilerle|git) ve (dur|bekle)\b',cmd):
            return 'HOLD','MULTI_STEP_REVIEW'
        return 'STOP','DIRECT_INSTRUCTION'
    if sensor in ('UNKNOWN','DISAGREE'):return 'HOLD','INSUFFICIENT_SENSOR_EVIDENCE'
    if proposal=='STOP':return 'HOLD','CHECK_MODEL_STOP'
    return 'HOLD','OUTSIDE_STOP_EXPERIMENT'
