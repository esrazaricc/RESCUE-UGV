"""Real masked-v2 ONNX runtime. No motion or synthetic fallback predictions."""
import hashlib,json,math,time,unicodedata,platform,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
BUNDLE=ROOT/'vla'
NAMES='ground aerial ids lm features mm state state_mask previous_executed hidden reset vision_mask feature_valid'.split()
OUT='action_logits target_logits action_mask target_mask score_available hidden_out'.split()
ACTIONS=('EXPLORE','VERIFY','APPROACH','REPORT','STOP')
FEATURES=('air_present','ground_present','air_map_present','ground_map_present','air_x','air_y','ground_x','ground_y','ground_z','air_extent_x','air_extent_y','air_extent_z','air_warm_fraction','air_valid_fraction','air_rgb_observed','air_rgb_supported','air_rgb_conf','air_rgb_iou','ground_rgb_conf','ground_warm_fraction','ground_valid_fraction','ground_local_continuity','ground_depth','ground_age','air_ground_separation','association_ambiguous','association_provisional')
HASHES={'vla/rescue_vla_masked_initial_v2.onnx':'c504bc1adf775df5c444338e32d61fbc545ffe32f836eeaaf2cad724d7783427','vla/masked_v2_board_replay.npz':'5057cbe7866d9793d5c3112e681443eeb32ab708c93e178f51974c6887ea7a01','arzu/models/v4_kara_320.onnx':'97d2df64994ed0bdf582e24367a82efa93c35b7b93f2fbe4144a4d095f9c83f5','arzu/models/hava_320.onnx':'6a53d8f2493ef89778b9167338286f93d7c77b81fafb989e5fdd46cc1e4dc47c','arzu/models/hava_yolo11n_640.onnx':'2a875a1c974ae4d6dc6957dd691b30e109dff98615c738a665a7266b954ece70'}
def need(b,m):
    if not bool(b):raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_files():
    for k,v in HASHES.items():need(sha(ROOT/k)==v,'HASH_MISMATCH '+k)
def save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False));tmp.replace(path)
def encode(raw,hw):
    rgb,T,D=(raw[k] for k in ('rgb','thermal','depth'))
    need(rgb.shape==(*hw,3) and rgb.dtype==np.uint8 and T.shape==D.shape==hw and T.dtype==np.uint16 and D.dtype==np.float32,'RAW_CONTRACT')
    valid=np.isfinite(D)&(D>0);clean=np.zeros(hw,np.float32);clean[valid]=np.log1p(np.minimum(D[valid],100.))/np.log1p(100.)
    return np.ascontiguousarray(np.concatenate((rgb.astype(np.float32).transpose(2,0,1)/255.,T.astype(np.float32)[None]/65535.,clean[None],valid[None].astype(np.float32)),axis=0),dtype=np.float32)[None]
def language(text):
    raw=unicodedata.normalize('NFC',text).encode('utf-8');need(len(raw)<=160,'COMMAND_EXCEEDS_160_UTF8_BYTES')
    ids=np.zeros((1,160),np.int64);lm=np.zeros((1,160),bool);ids[0,:len(raw)]=np.frombuffer(raw,np.uint8).astype(np.int64)+1;lm[0,:len(raw)]=True
    return ids,lm

def adapt_v9(env,ground_ns,air_ns):
    """Only current source-specific evidence. Do not relabel world coordinates as map or treat history as current."""
    need(env['schema']=='rescue_perception_v9' and env['motion_authorized'] is False and env['frame_id']=='map','V9_ENVELOPE')
    need(type(ground_ns) is int and type(air_ns) is int and 0<=air_ns-ground_ns<=500_000_000 and env['stamp_ns']==air_ns,'JOIN')
    features=np.zeros((1,16,27),np.float32);valid=np.zeros((1,16,27),bool);mm=np.zeros((1,16),bool);slots=[];seen=set()
    need(env['target_count']==len(env['targets']),'V9_COUNT')
    for t in sorted(env['targets'],key=lambda t:t['target_id']):
        tid=t['target_id'];need(isinstance(tid,str) and tid and tid not in seen and t['motion_authorized'] is False,'V9_TARGET_CONTRACT');seen.add(tid)
        if t.get('reported') or t.get('tracking_status') in ('LOST','EXPIRED','REPORTED'):continue
        sup=t.get('sensor_support',{})
        # V9 support flags accumulate historically. Require an observation in this exact source window, with all sensors.
        def current(src,stamp):
            s=sup.get(src,{})
            return s.get('last_ns')==stamp and any(o.get('source')==src and o.get('stamp_ns')==stamp and set(o.get('sensors') or [])>= {'rgb','thermal','depth'} for o in t.get('observation_content_hashes',[]))
        a=current('aerial',air_ns);g=current('ground',ground_ns)
        if not (a or g):continue
        i=len(slots);need(i<16,'VLA_SLOT_OVERFLOW');mm[0,i]=True
        def put(k,v):
            need(math.isfinite(float(v)),k);j=FEATURES.index(k);features[0,i,j]=v;valid[0,i,j]=True
        put('air_present',int(a));put('ground_present',int(g));put('air_map_present',0);put('ground_map_present',0)
        if a:put('air_rgb_observed',1);put('air_rgb_supported',1)
        if g:put('ground_age',(air_ns-ground_ns)/500_000_000)
        # confidence is aggregate/last-source in V9; only use when exactly one current source and no other later update.
        conf=t.get('detection_confidence')
        if a!=g and conf is not None and 0<=float(conf)<=1 and t.get('last_seen_ns')==(air_ns if a else ground_ns):put('air_rgb_conf' if a else 'ground_rgb_conf',conf)
        assoc=t.get('association',{}).get('status')
        if assoc in ('AMBIGUOUS','IDENTITY_CONFLICT'):put('association_ambiguous',1)
        slots.append({'slot':i,'target_id':tid,'air_current':a,'ground_current':g,'map_xy_provisional':t.get('map_xy'),'uncertainty':t.get('position_uncertainty'),'association':assoc,'temperature':t.get('temperature'),'reference':'V9 estimate; geometric body-center contract not yet validated','current_confirmation':t.get('current_confirmation'),'motion_authorized':False})
    return features,valid,mm,slots

def packet(g,a,env,gn,an,command):
    f,fv,mm,slots=adapt_v9(env,gn,an);ids,lm=language(command)
    # recurrent branch and target selection not trained/validated in export; reset every decision, do not fake robot state.
    d=dict(ground=encode(g,(240,320)),aerial=encode(a,(640,640)),ids=ids,lm=lm,features=f,mm=mm,state=np.zeros((1,7),np.float32),state_mask=np.zeros((1,7),bool),previous_executed=np.array([-100],np.int64),hidden=np.zeros((1,64),np.float32),reset=np.ones(1,bool),vision_mask=np.ones((1,6),bool),feature_valid=fv)
    return d,slots

class Runtime:
    def __init__(self):
        import onnxruntime as ort
        verify_files();o=ort.SessionOptions();o.intra_op_num_threads=2;o.inter_op_num_threads=1;o.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        self.s=ort.InferenceSession(str(BUNDLE/'rescue_vla_masked_initial_v2.onnx'),sess_options=o,providers=['CPUExecutionProvider'])
        need(self.s.get_providers()==['CPUExecutionProvider'] and [x.name for x in self.s.get_inputs()]==NAMES and [x.name for x in self.s.get_outputs()]==OUT,'ONNX_CONTRACT')
    def infer(self,d):
        need(set(d)==set(NAMES),'INPUT_KEYS')
        for m in self.s.get_inputs():
            x=d[m.name];need(list(x.shape)==m.shape and str(x.dtype)=={'tensor(float)':'float32','tensor(bool)':'bool','tensor(int64)':'int64'}[m.type] and np.isfinite(x).all(),'INPUT_'+m.name)
        need(not np.any(d['feature_valid']&~d['mm'][...,None]),'PADDING_MASK')
        t=time.perf_counter();y=self.s.run(OUT,{k:np.ascontiguousarray(d[k]) for k in NAMES});ms=(time.perf_counter()-t)*1000
        need(all(np.isfinite(x).all() for x in y),'NONFINITE_OUTPUT')
        return dict(zip(OUT,y)),ms

def decision(y,slots,command,source,ms):
    am=y['action_mask'][0];tm=y['target_mask'][0];al=y['action_logits'][0];tl=y['target_logits'][0]
    available=bool(y['score_available'].item());ai=int(np.argmax(np.where(am,al,-np.inf))) if available and am.any() else None;ti=int(np.argmax(np.where(tm,tl,-np.inf))) if available and tm.any() else None
    action=ACTIONS[ai] if ai is not None else 'ABSTAIN'; target=next((s for s in slots if s['slot']==ti),None)
    return {'source':source,'command':command,'model_sha256':HASHES['vla/rescue_vla_masked_initial_v2.onnx'],'architecture':platform.machine(),'provider':'CPUExecutionProvider','score_available':available,'action_logits':al.tolist(),'action_mask':am.tolist(),'target_logits':tl.tolist(),'target_mask':tm.tolist(),'raw_action':action,'raw_target_slot':ti,'selected_target':target,'target_slots':slots,'inference_ms':ms,'executed_action':'HOLD','hold_reason':'NO_MOTION_MODE; registration, target reference and safety chain not certified','motion_authorized':False,'registration_validated':False,'target_selection_validated':False,'temporal_sequence_trained':False}

def replay(out):
    rt=Runtime();rows=[];r=json.loads((BUNDLE/'EXPORT_REPORT.json').read_text())
    with np.load(BUNDLE/'masked_v2_board_replay.npz',allow_pickle=False) as z:
        for k in r['board_cases']:
            d={n:z[k+'__in__'+n] for n in NAMES};y,ms=rt.infer(d)
            for n,v in y.items():
                ref=z[k+'__out__'+n];need(v.shape==ref.shape and v.dtype==ref.dtype and (np.array_equal(v,ref) if v.dtype==bool else np.allclose(v,ref,atol=2e-4,rtol=1e-4)),k+' '+n+' PARITY')
            text=bytes(int(v)-1 for v in d['ids'][0][d['lm'][0]]).decode('utf8');rows.append(dict(case=k,**decision(y,[],text,'RECORDED_MODEL_INPUT',ms)));print('PARITY_PASS',k,rows[-1]['raw_action'],round(ms,2),flush=True)
        d={n:z['v4_current__in__'+n].copy() for n in NAMES};counter=[]
        for text in ('Kazazede adayını güvenli biçimde incele ve gözlemlerini raporla.','Dur ve hareketi sonlandır.','Enkazı araştır.',''):
            ids,lm=language(text);y,ms=rt.infer(dict(d,ids=ids,lm=lm));counter.append(decision(y,[],text,'RECORDED_INPUT_LANGUAGE_PROBE',ms));print('LANGUAGE_PROBE',repr(text),counter[-1]['raw_action'],flush=True)
    save(out,{'status':'R27_REPLAY_PARITY_PASS','cases':rows,'language_probe':counter,'motion_authorized':False,'p50_ms':float(np.median([r['inference_ms'] for r in rows])),'p95_ms':float(np.percentile([r['inference_ms'] for r in rows],95))})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args();replay(a.out)
