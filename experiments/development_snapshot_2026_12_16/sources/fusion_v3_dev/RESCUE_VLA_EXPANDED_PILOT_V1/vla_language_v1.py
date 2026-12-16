#!/usr/bin/env python3
"""Untrained Turkish-capable UTF-8 command encoder. No ROS, no actuation.
Commands are byte-tokenized after NFC normalization; no action keyword rules.
Empty dataset instructions stay missing. Test phrases are not expert labels.
"""
import argparse
import json
import statistics
import time
import unicodedata
import torch
from torch import nn

PAD = 0
MAX_BYTES = 160
DIM = 64


def tokenize(texts, max_bytes=MAX_BYTES):
    if isinstance(texts, str):
        raise TypeError('Expected a sequence of strings, not one string')
    texts = list(texts)
    if not texts or max_bytes < 1:
        raise ValueError('Nonempty batch and positive byte limit required')
    ids = torch.zeros((len(texts), max_bytes), dtype=torch.long)
    for i, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError('Instruction must be a string')
        raw = unicodedata.normalize('NFC', text).strip().encode('utf-8')
        if len(raw) > max_bytes:
            raise ValueError(f'Instruction {i}: {len(raw)} UTF-8 bytes exceeds {max_bytes}; no truncation')
        if raw:
            ids[i, :len(raw)] = torch.tensor([b + 1 for b in raw], dtype=torch.long)
    return ids, ids.ne(PAD)


class RescueLanguageV1(nn.Module):
    def __init__(self, dim=DIM, max_bytes=MAX_BYTES):
        super().__init__()
        self.max_bytes = max_bytes
        self.embedding = nn.Embedding(257, dim, padding_idx=PAD)
        self.position = nn.Embedding(max_bytes, dim)
        self.blocks = nn.ModuleList(nn.Conv1d(dim, dim, 3, padding=1) for _ in range(2))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(2))
        self.activation = nn.GELU()

    def forward(self, ids, mask):
        # True = valid byte. No padding information reaches the output.
        keep = mask.unsqueeze(-1)
        pos = torch.arange(ids.shape[1], device=ids.device)
        x = (self.embedding(ids) + self.position(pos)) * keep
        for conv, norm in zip(self.blocks, self.norms):
            y = conv(x.transpose(1, 2)).transpose(1, 2)
            x = norm(x + self.activation(y)) * keep
        pooled = x.sum(dim=1) / keep.sum(dim=1).clamp_min(1)
        return x, pooled, mask.any(dim=1)


def require(ok, message):
    if not bool(ok):
        raise RuntimeError(message)


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def smoke(device, repeats, capture=None):
    torch.manual_seed(42)
    model = RescueLanguageV1().to(device).eval()
    commands = ['Enkaz alanını güvenli keşfet.', 'Kazazedeye yaklaş.',
                'Kazazedeye yaklaşma.', 'İkinci adayı doğrula.',
                'Dur ve konumu raporla.', '']
    ids, mask = tokenize(commands)
    for i, cmd in enumerate(commands):
        decoded = bytes((ids[i, mask[i]] - 1).tolist()).decode('utf-8')
        require(decoded == unicodedata.normalize('NFC', cmd).strip(), 'UTF-8 roundtrip')
    require(torch.equal(tokenize(['ş'])[0], tokenize(['s\u0327'])[0]), 'NFC equivalence')
    try:
        tokenize(['ş' * 81])
    except ValueError:
        pass
    else:
        raise RuntimeError('Overlong command not rejected')
    ids, mask = ids.to(device), mask.to(device)
    with torch.inference_mode():
        tokens, pooled, present = model(ids, mask)
        require(tokens.shape == (6, MAX_BYTES, DIM) and pooled.shape == (6, DIM), 'Shape')
        require(torch.isfinite(tokens).all() and torch.isfinite(pooled).all(), 'Finite')
        require(present.tolist() == [True] * 5 + [False], 'Missing instruction mask')
        require(tokens[~mask].count_nonzero() == 0 and pooled[-1].count_nonzero() == 0, 'Padding leak')
        delta = float((pooled[1] - pooled[2]).abs().mean())
        require(delta > 1e-7, 'Different command wiring')
        a, b, _ = model(ids[:1], mask[:1])
        require(torch.allclose(a, tokens[:1], atol=2e-5, rtol=1e-4) and torch.allclose(b, pooled[:1], atol=2e-5, rtol=1e-4), 'Batch consistency')
        timings = []
        for _ in range(3): model(ids[:1], mask[:1])
        for _ in range(repeats):
            sync(device); start = time.perf_counter(); model(ids[:1], mask[:1]); sync(device)
            timings.append((time.perf_counter() - start) * 1000)
        capture_result = None
        if capture:
            from vla_dataset_v1 import VLADataset
            ds = VLADataset(capture)
            texts = [r.get('language_instruction') or '' for r in ds.rows]
            cids, cmask = tokenize(texts)
            ct, cp, cv = model(cids.to(device), cmask.to(device))
            require(cv.tolist() == [bool(t.strip()) for t in texts], 'Capture instruction validity')
            require(torch.isfinite(ct).all() and torch.isfinite(cp).all(), 'Capture finite')
            capture_result = {'rows':len(texts), 'present_instructions':int(cv.sum()), 'missing_instructions':len(texts)-int(cv.sum()), 'expert_labeled_rows':ds.capture.audit()['expert_labeled_rows']}
    model.train()
    model.zero_grad(set_to_none=True)
    t, p, _ = model(ids, mask)
    # Wiring probe only: no labels, optimizer, or weight update.
    (t[..., 0].square().mean() + p[..., 1].square().mean()).backward()
    groups = {}
    for name, module in [('embedding',model.embedding), ('position',model.position), ('conv1',model.blocks[0]), ('norm1',model.norms[0]), ('conv2',model.blocks[1]), ('norm2',model.norms[1])]:
        ps = list(module.parameters())
        require(all(x.grad is not None and torch.isfinite(x.grad).all() for x in ps), 'Gradient: '+name)
        require(sum(float(x.grad.abs().sum()) for x in ps) > 0, 'Zero gradient: '+name)
        groups[name] = True
    n = sum(p.numel() for p in model.parameters())
    return {'status':'VLA_LANGUAGE_SMOKE_PASS','device':str(device),'token_shape':list(tokens.shape),'pooled_shape':list(pooled.shape),'max_utf8_bytes':MAX_BYTES,'parameters':n,'fp32_parameter_bytes':4*n,'median_forward_batch1_ms':statistics.median(timings),'timing_repeats':repeats,'utf8_roundtrip':True,'nfc_equivalence':True,'overlong_rejected':True,'padding_zero':True,'present_mask':present.tolist(),'different_command_mean_abs_delta':delta,'gradient_groups_pass':len(groups),'capture':capture_result,'finite':True,'trained':False,'weights_updated':False,'motion_authorized':False,'limitations':['random weights; byte sensitivity is not Turkish comprehension or negation understanding','synthetic test phrases are not expert actions or training records','missing instructions remain missing; no control interface','no cross-attention or Gemstone benchmark']}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--capture')
    p.add_argument('--device', choices=['cpu','cuda'],default='cpu')
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--repeats',type=int,default=10)
    a = p.parse_args()
    if a.threads < 1 or a.repeats < 1: p.error('Positive threads and repeats required')
    if a.device == 'cuda' and not torch.cuda.is_available(): p.error('CUDA unavailable')
    torch.set_num_threads(a.threads)
    result = smoke(torch.device(a.device),a.repeats,a.capture)
    print(result['status'],json.dumps(result,ensure_ascii=False))

if __name__ == '__main__': main()
