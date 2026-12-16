#!/usr/bin/env python3
"""RESCUE-VLA: untrained, read-only visual encoder prototype.
Requires vla_dataset_v1.py alongside this file. No ROS or motor interface.
Separate RGB, thermal and depth/mask branches preserve modality identity.
"""
import argparse
import json
import time
import statistics
import torch
from torch import nn
from torch.utils.data import DataLoader
from vla_dataset_v1 import VLADataset

MODALITIES = ('rgb', 'thermal', 'depth_mask')
SLICES = (slice(0, 3), slice(3, 4), slice(4, 6))

class Separable(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cin, 3, stride=2, padding=1, groups=cin, bias=False),
            nn.Conv2d(cin, cout, 1, bias=False),
            nn.GroupNorm(4, cout), nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class SensorEncoder(nn.Module):
    def __init__(self, cin, grid, dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, 16, 5, stride=4, padding=2, bias=False),
            nn.GroupNorm(4, 16), nn.ReLU(),
            Separable(16, 24), Separable(24, 32),
        )
        self.avg = nn.AdaptiveAvgPool2d(grid)
        self.peak = nn.AdaptiveMaxPool2d(grid)
        self.project = nn.Sequential(nn.Linear(64, dim), nn.LayerNorm(dim))
    def forward(self, x):
        x = self.net(x)
        # Keep both context and local peak responses, without claiming small-object recall.
        x = torch.cat((self.avg(x), self.peak(x)), dim=1)
        return self.project(x.flatten(2).transpose(1, 2))

class ViewEncoder(nn.Module):
    def __init__(self, grid, dim=64):
        super().__init__()
        self.branches = nn.ModuleList(SensorEncoder(c, grid, dim) for c in (3, 1, 2))
    def forward(self, x):
        # B x modality x spatial token x embedding.
        return torch.stack([m(x[:, s]) for m, s in zip(self.branches, SLICES)], dim=1)

class RescueVisionV1(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.ground = ViewEncoder((4, 5), dim)
        self.aerial = ViewEncoder((8, 8), dim)
    def forward(self, ground, aerial):
        return self.ground(ground), self.aerial(aerial)

def check(condition, message):
    if not condition:
        raise RuntimeError(message)

def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)

def smoke(capture, device, batch_size, repeats):
    torch.manual_seed(42)
    ds = VLADataset(capture)
    check(len(ds) > 0, 'Empty capture')
    batch = next(iter(DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)))
    g, a = (batch[k].to(device) for k in ('ground', 'aerial'))
    check(not bool(batch['motion_authorized'].any()), 'Unexpected motion flag')
    model = RescueVisionV1().to(device).eval()
    with torch.inference_mode():
        out = model(g, a)
        expected = [(len(g), 3, 20, 64), (len(a), 3, 64, 64)]
        check([tuple(t.shape) for t in out] == expected, 'Unexpected token shape')
        check(all(bool(torch.isfinite(t).all()) for t in out), 'Nonfinite output')
        repeated = model(g, a)
        check(all(torch.allclose(x, y, atol=1e-6, rtol=1e-5) for x, y in zip(out, repeated)), 'Nonrepeatable eval')
        # Perturb one actual input branch at a time; this is a wiring test, not an accuracy ablation.
        sensitivity = {}
        for view, x, original, enc in [('ground', g, out[0], model.ground), ('aerial', a, out[1], model.aerial)]:
            for i, (name, s) in enumerate(zip(MODALITIES, SLICES)):
                changed = x.clone()
                changed[:, s] = 0
                alt = enc(changed)
                delta = float((original[:, i] - alt[:, i]).abs().mean())
                check(delta > 1e-7, f'No response: {view}/{name}')
                for j in range(3):
                    if i != j:
                        check(torch.allclose(original[:, j], alt[:, j], atol=1e-6, rtol=1e-5), 'Modality isolation failed')
                sensitivity[f'{view}_{name}'] = delta
        # Timing excludes archive decoding and device transfers. Batch latency, not FPS.
        for _ in range(2): model(g, a)
        sync(device)
        times = []
        for _ in range(repeats):
            sync(device); start = time.perf_counter()
            model(g, a); sync(device)
            times.append((time.perf_counter() - start) * 1000)
    # Autograd wiring check, no optimizer, no action supervision, no weight update.
    model.train()
    model.zero_grad(set_to_none=True)
    tokens = model(g, a)
    probe = sum(t[..., 0].square().mean() for t in tokens)
    probe.backward()
    grads = {}
    for view, enc in [('ground', model.ground), ('aerial', model.aerial)]:
        for name, branch in zip(MODALITIES, enc.branches):
            ps = list(branch.parameters())
            check(all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in ps), 'Missing/nonfinite gradient')
            norm = sum(float(p.grad.abs().sum()) for p in ps)
            check(norm > 0, 'Zero branch gradient')
            grads[f'{view}_{name}'] = norm
    params = sum(p.numel() for p in model.parameters())
    result = {'status':'VLA_VISION_SMOKE_PASS', 'device':str(device), 'batch_size':len(g),
              'ground_tokens':list(out[0].shape), 'aerial_tokens':list(out[1].shape),
              'parameters':params, 'fp32_parameter_bytes':params*4,
              'median_forward_batch_ms':statistics.median(times), 'timing_repeats':repeats,
              'modality_response_mean_abs_delta':sensitivity, 'gradient_branches_pass':len(grads),
              'expert_labels':batch['action_label'].tolist(), 'finite':True,
              'trained':False, 'weights_updated':False, 'motion_authorized':False,
              'limitations':['random initialization; wiring only, not learned features or detection accuracy',
                             'no language, target memory, action head or safety integration yet',
                             'no registration proof; no Gemstone benchmark']}
    print('VLA_VISION_SMOKE_PASS', json.dumps(result, ensure_ascii=False))

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture', required=True)
    p.add_argument('--device', choices=['cpu','cuda'], default='cpu')
    p.add_argument('--batch-size', type=int, default=1, choices=[1,2])
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--repeats', type=int, default=5)
    args = p.parse_args()
    check(args.threads > 0 and args.repeats > 0, 'Invalid thread/repeat count')
    torch.set_num_threads(args.threads)
    if args.device == 'cuda': check(torch.cuda.is_available(), 'CUDA unavailable')
    smoke(args.capture, torch.device(args.device), args.batch_size, args.repeats)

if __name__ == '__main__':
    main()
