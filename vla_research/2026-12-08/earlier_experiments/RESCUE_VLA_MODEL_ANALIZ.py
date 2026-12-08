"""Read-only model analysis. Run from ~/rescue_ugv with ROS and venv active."""
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights
import rescue_vla_v5_gorev_kosullu as v5
import rescue_vla_v4_tek_politika as v4
import rescue_vla_v4_egitim as base
import rescue_vla_v4_veri_kaydet as capture
from vla_pilot_v1 import encode_text

out = Path('/mnt/c/Users/Esra/Downloads')
command = 'Enkaz alanını güvenli keşfet.'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
ckpt = torch.load(v5.MODEL_PATH, map_location='cpu', weights_only=True)
if ckpt.get('not_for_navigation') is not True or ckpt.get('no_ros_motion_publisher') is not True:
    raise RuntimeError('Beklenmeyen V5 checkpoint metadatasi')
if ckpt.get('v4_model_sha256') != v5.sha256(v4.MODEL_PATH):
    raise RuntimeError('V4 checkpoint uyumsuz')
parent = base.make_model().to(device).eval()
expert = v5.load_v4_expert(device)
lang = v5.TaskLanguageBranch().to(device).eval()
lang.load_state_dict(ckpt['language_state_dict'], strict=True)
print('MODEL_LOADED', device, flush=True)
original = capture.Snapshot.fresh

def strict_fresh(self):
    if not original(self):
        return False
    keys = ('camera', 'scan', 'odom')
    if not all(k in self.seen_at for k in keys):
        return False
    stamps = [self.seen_at[k] for k in keys]
    return (max(stamps) - min(stamps))*1000 <= 79.9

capture.Snapshot.fresh = strict_fresh
try:
    snap = capture.get_snapshot(60)
finally:
    capture.Snapshot.fresh = original
if not 0 <= snap['receive_skew_ms'] <= 80:
    raise RuntimeError('Sensor zaman farki')
frame = snap['frame'].copy()
state = v4.build_live_state(snap).unsqueeze(0).to(device)
tokens, length = encode_text(v4.INSTRUCTION)
tokens = tokens.unsqueeze(0).to(device)
length = torch.tensor([length], dtype=torch.long)
prep = MobileNet_V3_Small_Weights.IMAGENET1K_V1.transforms()
actions = list(v5.ACTIONS)

def image_tensor(img):
    return prep(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)

def probs(logits):
    return torch.softmax(logits, dim=-1)[0].cpu().tolist()

def eval_features(features, state_tensor, lang_logits):
    prior = parent.forward_features(features, tokens, length, state_tensor)['action_logits']
    explored = expert(state_tensor, prior)
    mixed = v5.fuse(explored, lang_logits)[0].cpu().tolist()
    return {'v3_prior':dict(zip(actions, probs(prior))), 'v4_explore':dict(zip(actions, probs(explored))), 'v5_action':dict(zip(actions,mixed)), 'action':actions[int(np.argmax(mixed))]}

def sync():
    if device.type == 'cuda': torch.cuda.synchronize()

report = {'device': str(device), 'receive_skew_ms': float(snap['receive_skew_ms']), 'state_features':state[0].cpu().tolist(), 'actions':actions, 'checkpoint_sizes_bytes': {str(p.name): p.stat().st_size for p in (v5.MODEL_PATH,v4.MODEL_PATH,base.INIT)}, 'training_metadata':{k:ckpt.get(k) for k in ('architecture','trained_instruction_count','heldout_instruction_count','not_for_navigation','training_label_type')}, 'ablation':{}, 'language':[], 'movement_command_sent':False}
v4ckpt = torch.load(v4.MODEL_PATH, map_location='cpu', weights_only=True)
report['v4_metadata'] = {k:v4ckpt.get(k) for k in ('prior_weight','training_sample_count','training_family_count','training_accuracy','candidate_labels_only','not_for_navigation')}
if not cv2.imwrite(str(out/'VLA_ANALIZ_RGB.png'),frame): raise RuntimeError('Goruntu kaydedilemedi')
with torch.inference_mode():
    x = image_tensor(frame)
    text = v5.text_vector(command).unsqueeze(0).to(device)
    feat = parent.policy.vision(x)
    lg = lang(text)
    variants = {'original':(feat,state), 'black_image':(parent.policy.vision(image_tensor(np.zeros_like(frame))),state), 'mirrored_image':(parent.policy.vision(image_tensor(cv2.flip(frame,1))),state), 'zero_visual_features':(torch.zeros_like(feat),state), 'zero_state_features':(feat,torch.zeros_like(state))}
    for name,(f,s) in variants.items():
        report['ablation'][name]=eval_features(f,s,lg)
        print('ABLATION',name,json.dumps(report['ablation'][name]),flush=True)
    baseline=report['ablation']['original']['v5_action']
    for name,row in report['ablation'].items():
        row['total_variation_from_original']=0.5*sum(abs(row['v5_action'][a]-baseline[a]) for a in actions)
    for cmd in (command,'Şimdi hareket etme ve bekle.','Sadece sola dön.','Sadece sağa dön.','Kazazedeyi ara.','Kazazedeye güvenli yaklaş.'):
        intent=lang(v5.text_vector(cmd).unsqueeze(0).to(device))
        row={'instruction':cmd,'intent':probs(intent),**eval_features(feat,state,intent)}
        report['language'].append(row)
        print('LANGUAGE',json.dumps(row,ensure_ascii=False),flush=True)
    def forward():
        features=parent.policy.vision(x)
        prior=parent.forward_features(features,tokens,length,state)['action_logits']
        return v5.fuse(expert(state,prior),lang(text))
    for _ in range(5): forward()
    sync()
    samples=[]
    for _ in range(20):
        sync(); t=time.perf_counter(); forward(); sync()
        samples.append((time.perf_counter()-t)*1000)
    report['forward_ms']={'median':float(np.median(samples)),'p95':float(np.percentile(samples,95)), 'n':len(samples),'excludes':'capture, model loading, image preprocessing and text encoding'}
    print('FORWARD_MS',report['forward_ms'],flush=True)
path=out/'VLA_MODEL_ANALIZ.json'
path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print('VLA_MODEL_ANALIZ_COMPLETE',path,'HAREKET_YOK',flush=True)
