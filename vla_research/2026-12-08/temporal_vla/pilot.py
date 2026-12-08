"""Actual RGB-D integration smoke test on existing static observations, NOT trajectories."""
import argparse,io,json,zipfile,hashlib
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from temporal import TemporalVLA,text_tokens,INSTRUCTION,START
from features import Encoder,encode,ROOT,file_sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--comparison',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--recorded-boxes',action='store_true',help='Offline audit only; not fresh YOLO inference');a=p.parse_args();torch.set_num_threads(4)
    with zipfile.ZipFile(a.comparison) as z:r=json.loads(z.read('PERCEPTION_RAPOR.json'))
    if r['weights_sha256']!=file_sha(ROOT/'arzu_best.pt') or r['dataset_sha256']!=file_sha(a.data):raise ValueError('source mismatch')
    enc=Encoder(a.device,not a.recorded_boxes);model=TemporalVLA().to(a.device).eval();out=[]
    with zipfile.ZipFile(a.data) as z:
        manifest={x['id']:x for x in json.loads(z.read('manifest.json'))}
        for rec in [x for x in r['predictions'] if x['split']=='val'][:4]:
            row=manifest[rec['id']];rgb=np.array(Image.open(io.BytesIO(z.read(row['rgb']))).convert('RGB'));depth=np.load(io.BytesIO(z.read(row['depth'])),allow_pickle=False)
            boxes=rec['boxes'] if a.recorded_boxes else enc.boxes(rgb);x=encode(enc,rgb,depth,boxes=boxes)
            # Reset hidden between independent images; never treat static views as a trajectory.
            with torch.inference_mode():logits,h=model(torch.tensor(x,device=a.device)[None,None],text_tokens(INSTRUCTION)[None].to(a.device),torch.tensor([[START]],device=a.device))
            assert torch.isfinite(logits).all() and torch.isfinite(h).all()
            out.append({'id':rec['id'],'shape':list(x.shape),'finite':bool(np.isfinite(x).all()),'accepted_boxes':sum(b['conf']>=.65 for b in boxes),'availability':x[-5:].tolist(),'hidden_shape':list(h.shape)})
    a.out.mkdir(parents=True,exist_ok=False);report={'samples':out,'detector_source':'recorded comparison' if a.recorded_boxes else 'fresh YOLO inference','policy_parameter_count':sum(p.numel() for p in model.parameters()),'policy_trained':False,'expert_labels':0,'trajectory_count':0,'policy_outputs_published':False,'movement_command_sent':False,'not_for_navigation':True};(a.out/'PILOT_RAPOR.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));print('TEMPORAL_INPUT_PILOT_PASS NO_TRAINING NO_MOTION')
if __name__=='__main__':main()
