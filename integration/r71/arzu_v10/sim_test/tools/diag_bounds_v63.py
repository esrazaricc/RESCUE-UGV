#!/usr/bin/env python3
"""V6.3 teshis: tek/cok bakisli eksen cozumlerinin gercek govde uclarina gore dogrulugu (S71/W1 GT'li kayitlar).
Her _multi_view cagrisinda: kullanilan kip, cozum merkezi ve sigma (dunya), gercek merkezin eksen uzerindeki yeri,
bos alan sinirlarinin gercek uclari 'kesip kesmedigi'. Kullanim: python diag_bounds.py <kod> <cikti.json> <kayit>..."""
import json, math, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

code, outp = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(code))
from perception_runtime import load_npz_triplet
import victim_tracker as VT
from victim_tracker import TrackedGroundRuntime

LOG = []
_orig = VT.GroundTargetTracker._multi_view


def _wrap(self, tr, ob, T_odom_base, cam_pos):
    cm0 = getattr(ob, "center_model", None)
    Rbc, tbc = self.T_base_cam[:3, :3], self.T_base_cam[:3, 3]
    before = None if cm0 is None or T_odom_base is None else (T_odom_base[:3, :3] @ (Rbc @ ob.center_c + tbc) + T_odom_base[:3, 3])[:2]
    r = _orig(self, tr, ob, T_odom_base, cam_pos)
    if r:
        cm = ob.center_model
        after = (T_odom_base[:3, :3] @ (Rbc @ ob.center_c + tbc) + T_odom_base[:3, 3])[:2]
        ext = cm.get("extent") or {}
        LOG.append({"tid": tr["id"], "kind": cm["axial_constraint"], "views": cm["multi_view"]["views"],
                    "before_o": before.tolist(), "after_o": after.tolist(), "sig_ax": cm["multi_view"]["sigma_axial_m"],
                    "lo_reason": ext.get("lo_reason"), "hi_reason": ext.get("hi_reason"),
                    "range": float(math.hypot(*ext["c0"])) if ext.get("c0") else None,
                    "vis": (ext["a1"] - ext["a0"]) if ext else None, "mode": cm.get("mode"), "posture": cm.get("posture"),
                    "kind_ob": ob.kind, "split": ob.split_from is not None, "co_obs": sorted(tr["co_obs"]), "ambig": tr["ambig_events"],
                    "w_vis": cm.get("visible_width_m"), "occl": bool(ob.occl), "edge": bool(ob.edge), "nviews": len(tr.get("views", []))})
    return r


VT.GroundTargetTracker._multi_view = _wrap
res = {}
for run in map(Path, sys.argv[3:]):
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    gt = json.load(open(run / "ground_truth.json"))
    ox, oy, oyaw = gt["odom_origin_world_xy_yaw"]
    R = np.array([[math.cos(oyaw), -math.sin(oyaw)], [math.sin(oyaw), math.cos(oyaw)]])
    vic = gt["victims"]
    trt = TrackedGroundRuntime(code / "tracking_config.json")
    oi = 0
    LOG.clear()
    for m in frames:
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]; trt.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"]); oi += 1
        rgb, th, d = load_npz_triplet(run / m["file"])
        n0 = len(LOG)
        trt.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
        for e in LOG[n0:]:
            e["t"] = s
    rows = []
    for e in LOG:
        bw = R @ np.array(e["before_o"]) + [ox, oy]
        aw = R @ np.array(e["after_o"]) + [ox, oy]
        v = min(vic, key=lambda v: math.hypot(aw[0] - v["center"][0], aw[1] - v["center"][1]))
        c = np.array(v["center"][:2])
        if math.hypot(*(aw - c)) > 1.5:
            continue
        ax = np.array(v.get("axis") or (np.array(v["head"]) - np.array(v["foot"])) / max(np.linalg.norm(np.array(v["head"]) - np.array(v["foot"])), 1e-9))
        sh = aw - bw
        shn = float(np.linalg.norm(sh))
        rows.append(dict(e, victim=v["id"], pose=v.get("pose"), err_before=round(float(np.linalg.norm(bw - c)), 3),
                         err_after=round(float(np.linalg.norm(aw - c)), 3),
                         z_after=round(float(np.linalg.norm(aw - c)) / max(e["sig_ax"], 1e-6), 2),
                         shift=round(shn, 3), shift_axis_cos=round(abs(float(sh @ ax)) / shn, 2) if shn > 1e-6 else None))
    by = defaultdict(list)
    for r in rows:
        by[(r["victim"], r["kind"])].append(r)
    summ = {}
    for (vid, kind), rs in by.items():
        eb = np.array([r["err_before"] for r in rs]); ea = np.array([r["err_after"] for r in rs])
        za = np.array([r["z_after"] for r in rs])
        summ[f"{vid}|{kind}"] = {"n": len(rs), "err_before_med": round(float(np.median(eb)), 3), "err_after_med": round(float(np.median(ea)), 3),
                                 "worse_frac": round(float(np.mean(ea > eb + 0.02)), 2), "err_after_p90": round(float(np.percentile(ea, 90)), 3),
                                 "frac_err_gt_2sig": round(float(np.mean(za > 2.0)), 2),
                                 "reasons": dict(Counter(f'{r["lo_reason"]}/{r["hi_reason"]}' for r in rs).most_common(4)),
                                 "postures": dict(Counter(r["posture"] for r in rs)), "pose": rs[0]["pose"]}
    res[run.name] = {"summary": summ, "worst": sorted(rows, key=lambda r: r["err_after"] - r["err_before"])[-8:]}
    print("==", run.name)
    for r in res[run.name]["worst"][-6:]:
        print("   W", {k: r[k] for k in ("victim","kind","views","nviews","err_before","err_after","sig_ax","vis","w_vis","kind_ob","split","co_obs","ambig","occl","edge","lo_reason","hi_reason","range")})
    for k, s_ in sorted(summ.items()):
        print("  ", k, s_)
outp.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
