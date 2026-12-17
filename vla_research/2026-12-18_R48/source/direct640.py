"""Full-resolution independent inference. Depth context may be experimental; RGB/thermal gates retained."""
import math,time
import numpy as np

def install(p, plain=lambda x:x):
    a=p.lp.aerial
    def step(stamp_ns,rgb=None,thermal=None,depth=None,sensor_stamps_ns=None):
        t=time.perf_counter()
        out=a.verify.infer('aerial',stamp_ns,rgb=rgb,thermal=thermal,depth=depth,sensor_stamps_ns=sensor_stamps_ns)
        a.stats['frames']+=1;a.stats['verify_runs']+=1
        D=None
        if depth is not None and out['sensor_status']['depth']=='ok':
            D=depth.astype(np.float32,copy=True);D[~np.isfinite(D)|(D<=0)]=np.nan
        T=thermal if out['sensor_status'].get('thermal')=='ok' else None
        used=set();cands=[]
        for c0 in out['candidates']:
            c=dict(c0);pos,why=a._locate(c,stamp_ns,D,T)
            xy=pos['xyz_m'][:2] if pos else None
            act=bool(c['priority']==1 and c['rgb_support'] and c['thermal_support'] and c['depth_valid'] is True and pos and pos['range_source']=='depth' and pos['tf_lookup']=='exact' and xy and all(math.isfinite(v) for v in xy))
            entry=None
            if act:
                options=[e for e in a.cache if e['id'] not in used and math.dist(xy,e['xy'])<=a.v6['verify_gate_m']]
                entry=min(options,key=lambda e:math.dist(xy,e['xy']),default=None)
                if entry is None:
                    entry={'id':a.next_id};a.next_id+=1;a.cache.append(entry)
                entry.update(xy=xy,ns=stamp_ns,decision='VERIFIED',conf320=0.,area=0.);used.add(entry['id'])
            c['cascade']={'stage':'VERIFIED_640' if act else 'WEAKENED_640','scan_320_confidence':None,'verify_640_confidence':c['confidence'],'trigger_reasons':['direct_full_resolution_review'],'verification_age_s':0.,'cache_id':entry['id'] if entry else None,'active_verified':act,'consumable':act}
            c['position_map_m']=pos;c['map_status']='ok' if pos else why;cands.append(c)
        cands.sort(key=lambda c:(not c['cascade']['consumable'],c['priority'],-(c['confidence'] or 0.)))
        for k,c in enumerate(cands):c['candidate_id']=f'aerial_{stamp_ns}_{k:02d}'
        a.cache=[e for e in a.cache if stamp_ns-e['ns']<=int(a.v6['cache_forget_s']*1e9)]
        out.update(candidates=cands,candidate_count=len(cands),cascade={'version':'R46_STRICT_FULL640','verify_ran':True,'latency_ms':{'total':round((time.perf_counter()-t)*1000,3)},'consumable_rule':'RGB thermal and original depth; actual 640 inference and exact TF required'})
        p.cascade=plain(out)
        return out
    a.step=step
