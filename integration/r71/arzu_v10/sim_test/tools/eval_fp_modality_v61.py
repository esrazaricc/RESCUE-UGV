#!/usr/bin/env python3
"""V6.1: yanlis alarmlar nesne turune gore + yalniz RGB / RGB+Termal / RGB+Termal+Derinlik, AYNI adaylar uzerinde.

Aday = V6 kara calisma zamaninin her RGB tespiti (v4_kara_320, conf 0.50 / NMS config). Uc kip ayni adaylari suzer:
  RGB      : tum RGB adaylari
  RGB+T    : aday termal insan bandi destegine sahip (thermal_support veya termal hipotezi kutuya bagli)
  RGB+T+D  : ek olarak gecerli derinlik, V6 metrik geometri ve tam gorunumde insan durus modeli uyumu (size_check)
Dogru/yanlis: GT kazazede gorunurlugu ile kutu eslesmesi (evaluate.box_match). Yanlis adaylar kutu merkezi +
medyan derinlikle dunyaya tasinip en yakin GT nesnesine atanir (evaluate.nearest_object); kazazedesiz
(novictim) kayitlarda nesneye atanamayanlar 'bos_enkaz' sayilir. Gercek poz/nesne konumu YALNIZCA etiketleme icindir.

  python eval_fp_modality_v61.py --runs <kayitlar> --out ../../reports/V61_FP_MODALITY.json
"""
import argparse, json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import RT_DIR, box_match, gt_visibility, nearest_object  # noqa: E402
import geom3  # noqa: E402
from perception_runtime import PerceptionRuntime, load_npz_triplet  # noqa: E402
from victim_tracker import load_tracking_config, GroundTargetTracker  # noqa: E402

CAT = {"hayvan_kopek": "kopek", "su_kabi_sicak": "sicak_su_kabi", "radyator_sicak": "radyator",
       "kukla_ten_308": "manken", "boru_sicak": "diger_sicak_boru", "motor_sicak": "diger_sicak_motor",
       "beton_gunes": "diger_gunes_isinmis_beton", "tas_gunes": "diger_gunes_isinmis_tas"}
MODES = ("RGB", "RGB+T", "RGB+T+D")


def category(label, novictim):
    if label.startswith("like:"):
        return CAT.get(label[5:], "diger_" + label[5:])
    if label.startswith("occluder_") or label == "background" or label.startswith("decoy_"):
        return "bos_enkaz" if novictim else "enkaz_arka_plan"
    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    p, cfg = load_tracking_config(RT_DIR / "tracking_config.json")
    rt = PerceptionRuntime(p.parent / cfg["runtime_config"], sources=("ground",))
    ver = GroundTargetTracker(cfg).ver
    fp = {m: Counter() for m in MODES}               # kategori -> yanlis aday sayisi
    fp_frames = {m: defaultdict(set) for m in MODES}  # kategori -> yanlis aday iceren kareler
    tp = Counter()
    vis_total = 0
    victim_frames_hit = {m: 0 for m in MODES}
    per_run = {}
    frames_total = 0
    geom_keys = None
    for run in map(Path, a.runs):
        novictim = "novictim" in run.name
        frames = [json.loads(l) for l in open(run / "frames.jsonl")][::a.stride]
        gt = json.load(open(run / "ground_truth.json"))
        gtf = {f["stamp_ns"]: f for f in gt["frames"]}
        rc = {m: Counter() for m in MODES}
        for m_ in frames:
            frames_total += 1
            rgb, th, d = load_npz_triplet(run / m_["file"])
            out = rt.infer("ground", m_["stamp_ns"], rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m_["sensor_stamps_ns"])
            D = d.astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
            fr = gtf[m_["stamp_ns"]]
            vis = gt_visibility(th, D.astype(np.float64), fr, gt["victims"])
            nvis = sum(1 for r in vis.values() if r["visible"])
            vis_total += nvis
            obs = ver.observations(out, th, D)
            by_cand = {}
            for ob in obs:
                for cid in (ob.cand_ids or []):
                    by_cand[cid] = ob
            hit = {m: set() for m in MODES}
            for c in out["candidates"]:
                ob = by_cand.get(c["candidate_id"])
                thermal = bool(c.get("thermal_support")) or bool(ob is not None and ob.thermal)
                # V6: gecerli derinlik + metrik geometri + tam gorunumde insan durus modeli uyumu (size_check False degil)
                geom_ok = bool(ob is not None and ob.depth_ok and not (ob.geom is not None and not ob.geom.get("plausible", True))
                               and ob.size_check is not False)
                if ob is not None and ob.geom is not None and geom_keys is None:
                    geom_keys = sorted(ob.geom)
                keep = {"RGB": True, "RGB+T": thermal, "RGB+T+D": thermal and geom_ok}
                b = c["bbox_xyxy"]
                bb = (int(b[0]), int(b[1]), int(math.ceil(b[2])) - 1, int(math.ceil(b[3])) - 1)
                vm = box_match(bb, vis)
                if vm is None:
                    dm = (c.get("evidence") or {}).get("depth_median_m")
                    if ob is not None and ob.surface_c is not None:
                        pw = geom3.cam_to_world(np.asarray(ob.surface_c)[None], fr["camera_xyz"], fr["camera_rpy"])[0]
                        cat = category(nearest_object(pw, gt), novictim)
                    elif dm and np.isfinite(dm):
                        pc = geom3.backproject((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, dm)
                        pw = geom3.cam_to_world(np.asarray(pc)[None], fr["camera_xyz"], fr["camera_rpy"])[0]
                        cat = category(nearest_object(pw, gt), novictim)
                    else:
                        cat = "derinliksiz_atanamadi"
                for m in MODES:
                    if not keep[m]:
                        continue
                    if vm is None:
                        fp[m][cat] += 1
                        fp_frames[m][cat].add((run.name, m_["stamp_ns"]))
                        rc[m]["fp"] += 1
                    else:
                        hit[m].add(vm)
            for m in MODES:
                victim_frames_hit[m] += len(hit[m] & {k for k, r in vis.items() if r["visible"]})
                rc[m]["tp_victim_frames"] += len(hit[m])
        per_run[run.name] = {m: dict(rc[m]) for m in MODES}
        print(run.name, {m: dict(rc[m]) for m in MODES}, flush=True)
    cats = sorted(set().union(*[set(fp[m]) for m in MODES]))
    res = {"runs": [Path(r).name for r in a.runs], "frames": frames_total, "stride": a.stride,
           "candidate_definition": "V6 kara RGB adaylari (v4_kara_320, config.json esikleri); uc kip ayni adaylar",
           "geom_keys_seen": geom_keys,
           "visible_victim_frames": vis_total,
           "modes": {m: {"false_alarm_candidates_total": int(sum(fp[m].values())),
                         "false_alarm_by_object": {k: int(fp[m][k]) for k in cats},
                         "frames_with_false_alarm_by_object": {k: len(fp_frames[m][k]) for k in cats},
                         "victim_frames_detected": int(victim_frames_hit[m]),
                         "victim_frame_recall": round(victim_frames_hit[m] / vis_total, 4) if vis_total else None}
                     for m in MODES},
           "per_run": per_run}
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "per_run"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
