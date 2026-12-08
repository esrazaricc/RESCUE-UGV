#!/usr/bin/env python3
"""Inference-only mission proposal, never sends an action or motor command."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import train
import vision

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,default=Path(__file__).parent/'mission_proposal.pt');g=p.add_mutually_exclusive_group(required=True);g.add_argument('--image',type=Path);g.add_argument('--live',action='store_true');p.add_argument('--out',type=Path,required=True);p.add_argument('--instruction',default=train.SEARCH);a=p.parse_args()
    torch.set_num_threads(4);dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if ck['schema']!='RESCUE_MISSION_PROPOSAL_V1' or tuple(ck['actions'])!=train.ACTIONS or not ck['not_for_navigation']:raise ValueError('CHECKPOINT_SCHEMA')
    m=vision.VictimVision().to(dev);m.load_state_dict(ck['vision']['model']);m.eval();q=train.Policy().to(dev);q.load_state_dict(ck['policy']);q.eval()
    print('MODEL_LOADED',dev,flush=True);skew=None
    if a.live:
        sys.path.insert(0,str(Path.home()/'rescue_ugv'));sys.path.insert(0,str(Path.home()/'rescue_ugv'/'scripts'))
        import rescue_vla_v4_veri_kaydet as cap
        import cv2
        old=cap.Snapshot.fresh
        def fresh(self):
            if not old(self):return False
            v=[self.seen_at.get(k) for k in ('camera','scan','odom')]
            return None not in v and (max(v)-min(v))*1000<=79.9
        cap.Snapshot.fresh=fresh
        try:s=cap.get_snapshot(60)
        finally:cap.Snapshot.fresh=old
        skew=float(s['receive_skew_ms'])
        if not 0<=skew<=80:raise ValueError('SENSOR_RECEIVE_SKEW')
        rgb=cv2.cvtColor(s['frame'],cv2.COLOR_BGR2RGB)
    else:rgb=np.array(Image.open(a.image).convert('RGB'))
    if rgb.shape!=(240,320,3):raise ValueError('EXPECTED_RGB_320x240')
    a.out.mkdir(parents=True,exist_ok=False);Image.fromarray(rgb).save(a.out/'rgb.png')
    with torch.inference_mode():
        f=train.features(m,[rgb],dev).to(dev);t=train.text_batch([a.instruction],dev);scores=q(f,t).softmax(-1)[0].cpu().tolist();without=q(torch.zeros_like(f),t).softmax(-1)[0].cpu().tolist()
        x=torch.from_numpy(rgb.copy()).permute(2,0,1).float().unsqueeze(0).to(dev)/127.5-1;mask,regions=m(x);mask=mask.sigmoid()[0,0].cpu().numpy();regions=regions.softmax(-1)[0].cpu().tolist()
    Image.fromarray((mask*255).astype(np.uint8)).save(a.out/'predicted_mask_probability.png');overlay=rgb.copy();sel=mask>=.5;overlay[sel]=(.5*overlay[sel]+.5*np.array([0,255,0])).astype(np.uint8);Image.fromarray(overlay).save(a.out/'overlay.png')
    r=dict(source='live_snapshot' if a.live else 'offline_image',device=str(dev),receive_skew_ms=skew,instruction=a.instruction,proposal=train.ACTIONS[int(np.argmax(scores))],scores=dict(zip(train.ACTIONS,scores)),no_vision_scores=dict(zip(train.ACTIONS,without)),region_scores=dict(zip(vision.CLASSES,regions)),predicted_mask_pixels=int(sel.sum()),checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),not_for_navigation=True,movement_command_sent=False,teacher_input_at_inference=False)
    (a.out/'SHADOW_RAPOR.json').write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(r,ensure_ascii=False,indent=2));print('SHADOW_COMPLETE NO_MOTION')
if __name__=='__main__':main()
