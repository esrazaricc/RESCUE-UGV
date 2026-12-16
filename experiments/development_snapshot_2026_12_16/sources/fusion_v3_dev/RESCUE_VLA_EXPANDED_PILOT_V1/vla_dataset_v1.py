#!/usr/bin/env python3
"""Read-only RESCUE VLA capture V1 loader. No ROS or motor commands.
Pilot format: RGB (3), raw thermal (1), log depth (1), valid mask (1).
Training is disabled unless explicit language and expert action labels exist.
"""
import argparse, hashlib, json, io, zipfile
from pathlib import Path
import numpy as np

ACTIONS = ('EXPLORE','VERIFY','APPROACH','REPORT','STOP')
SOURCES = {'ground':'ground/LIVE_MULTIMODAL_V2.json','aerial':'aerial/AERIAL_CANDIDATES_V1.json','safety':'safety.json'}
SHAPES = {'ground':(240,320),'aerial':(640,640)}
DTYPES = {'rgb':np.dtype('uint8'),'thermal':np.dtype('uint16'),'depth':np.dtype('float32')}

def require(ok, msg):
    if not ok: raise ValueError(msg)

class Capture:
    def __init__(self, path):
        self.path = Path(path)
        if self.path.is_dir():
            self.root = self.path
            self.base = ''
        else:
            with zipfile.ZipFile(self.path) as z:
                names = [n for n in z.namelist() if n.endswith('/VLA_CAPTURE_V1.json') or n == 'VLA_CAPTURE_V1.json']
                require(len(names)==1, 'Expected exactly one capture manifest in ZIP')
                require(len(set(z.namelist()))==len(z.namelist()), 'Duplicate ZIP member names')
                self.base = names[0].removesuffix('VLA_CAPTURE_V1.json')
        self.report = json.loads(self.read('VLA_CAPTURE_V1.json'))
        require(self.report['status']=='VLA_CAPTURE_JOIN_COMPLETE','Incomplete capture')
        self.rows = self.report['samples']
        require(len(self.rows)==self.report['matched_rows'],'Row count mismatch')
        self.reports = {}
        for source, rel in SOURCES.items():
            b = self.read(rel)
            require(hashlib.sha256(b).hexdigest()==self.report['source_sha256'][source], 'Report digest mismatch: '+source)
            self.reports[source] = json.loads(b)
            require(len(self.reports[source]['samples'])==self.report['source_counts'][source], 'Source count mismatch: '+source)
        self.indices = {s:{r['file']:r for r in self.reports[s]['samples']} for s in ('ground','aerial')}
        self.safety_index = {(r['stamp_ns'],r['scan_stamp_ns']):r for r in self.reports['safety']['samples']}
        for row in self.rows:
            a,g,d,l = (row[k] for k in ('aerial_stamp_ns','ground_stamp_ns','safety_depth_stamp_ns','safety_scan_stamp_ns'))
            require(0 <= a-g <= 500_000_000 and 0 <= a-d <= 500_000_000, 'Noncausal or stale association')
            require((d,l) in self.safety_index,'Unknown safety sample')
            for source, stamp in [('ground',g),('aerial',a)]:
                f=row[source+'_file']; require(f in self.indices[source], 'Unknown frame '+f)
                require(self.indices[source][f]['stamps_ns']['rgb']==stamp,'Frame timestamp mismatch')
    def read(self, rel):
        p=Path(rel)
        require(not p.is_absolute() and '..' not in p.parts,'Unsafe member path')
        if self.path.is_dir(): return (self.root/p).read_bytes()
        with zipfile.ZipFile(self.path) as z: return z.read(self.base+rel)
    def raw(self, source, filename):
        require(Path(filename).name==filename and filename.endswith('.npz'),'Invalid frame filename')
        with np.load(io.BytesIO(self.read(source+'/'+filename)),allow_pickle=False) as a:
            out={k:a[k] for k in DTYPES}
        for k,v in out.items():
            shape=SHAPES[source]+((3,) if k=='rgb' else ())
            require(v.shape==shape and v.dtype==DTYPES[k],f'{source}/{filename}/{k}: unexpected format')
        return out
    def audit(self):
        hashes={}; invalid={}
        for source in ('ground','aerial'):
            unique={k:set() for k in DTYPES}; counts=[]
            for f in self.indices[source]:
                raw=self.raw(source,f)
                for k,v in raw.items(): unique[k].add(hashlib.sha256(v.tobytes()).hexdigest())
                d=raw['depth']; counts.append(int((~(np.isfinite(d)&(d>0))).sum()))
            hashes[source]={k:len(v) for k,v in unique.items()}
            invalid[source]={'min':min(counts),'max':max(counts)}
        groups=set()
        for row in self.rows:
            h=hashlib.sha256()
            for s in ('ground','aerial'):
                for v in self.raw(s,row[s+'_file']).values(): h.update(v.tobytes())
            groups.add(h.hexdigest())
        return {'source_report_hashes_verified':True,'source_counts':self.report['source_counts'],'matched_rows':len(self.rows),'unique_per_sensor':hashes,'unique_joint_visual_inputs':len(groups),'invalid_depth_pixels_per_frame':invalid,'expert_labeled_rows':sum(valid_label(r) for r in self.rows),'motion_authorized':False}

def valid_label(row):
    text=row.get('language_instruction')
    return isinstance(text,str) and bool(text.strip()) and row.get('expert_action_label') in ACTIONS

def encode(raw):
    """Provisional normalization. Thermal stays raw-scale (not Celsius).
    Depth valid range for this pilot is >0 finite; clip at 100m for features.
    No per-frame min-max, no alignment claims, no ground-truth coordinates.
    """
    rgb=raw['rgb'].astype(np.float32).transpose(2,0,1)/255.0
    thermal=raw['thermal'].astype(np.float32)/65535.0
    depth=raw['depth']; valid=np.isfinite(depth)&(depth>0)
    clean=np.zeros(depth.shape,np.float32)
    clean[valid]=np.log1p(np.minimum(depth[valid],100.0))/np.log1p(100.0)
    out=np.ascontiguousarray(np.concatenate((rgb,thermal[None],clean[None],valid[None].astype(np.float32)),axis=0),dtype=np.float32)
    require(np.isfinite(out).all(),'Nonfinite feature')
    return out

class VLADataset:
    """Map-style dataset compatible with torch DataLoader. Lazy NPZ reads.
    Inference/smoke samples carry -100 as an ignore index, never a STOP label.
    Language is raw text. Safety remains separate from learned visual inputs.
    No target head supervision in capture V1.
    """
    def __init__(self,path,training=False):
        self.capture=Capture(path)
        self.rows=self.capture.rows
        if training:
            require(bool(self.rows) and all(valid_label(r) for r in self.rows),'TRAINING_BLOCKED: missing explicit expert action or instruction')
    def __len__(self): return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i]
        return {'ground':encode(self.capture.raw('ground',r['ground_file'])), 'aerial':encode(self.capture.raw('aerial',r['aerial_file'])), 'instruction':r.get('language_instruction') or '', 'action_label':ACTIONS.index(r['expert_action_label']) if valid_label(r) else -100, 'label_valid':valid_label(r), 'stamp_ns':r['aerial_stamp_ns'], 'shadow_action':r['safety_proposed_action'], 'shadow_status':r['safety_status'], 'motion_authorized':False}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--capture',required=True); p.add_argument('--audit',action='store_true'); p.add_argument('--smoke-test',action='store_true'); p.add_argument('--training-check',action='store_true'); a=p.parse_args()
    ds=VLADataset(a.capture)
    if a.audit: print('VLA_DATASET_AUDIT',json.dumps(ds.capture.audit(),ensure_ascii=False))
    if a.smoke_test:
        import torch
        from torch.utils.data import DataLoader
        require(len(ds)>0,'Empty capture')
        batch=next(iter(DataLoader(ds,batch_size=2,shuffle=False,num_workers=0)))
        for k,s in SHAPES.items():
            require(tuple(batch[k].shape)==(min(2,len(ds)),6,*s),f'Wrong batch shape {k}')
            require(bool(torch.isfinite(batch[k]).all()),'Nonfinite batch')
        require(not bool(batch['motion_authorized'].any()),'Unexpected motion authorization')
        print('VLA_DATALOADER_PASS',json.dumps({'ground':list(batch['ground'].shape),'aerial':list(batch['aerial'].shape),'action_labels':batch['action_label'].tolist(),'finite':True,'motion_authorized':False}))
    if a.training_check:
        try: VLADataset(a.capture,training=True)
        except ValueError as e: print(str(e)); return 2
        print('LABEL_PRESENCE_CHECK_PASS (not a dataset quality or training authorization check)')
    return 0
if __name__=='__main__': raise SystemExit(main())
