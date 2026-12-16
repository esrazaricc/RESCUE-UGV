"""V5 IHA (hava) algilama: 320 hizli tarama + gerektiginde 640 ikinci dogrulama, map koordinati ve belirsizlik.

Akis (her kare):
  1. 320 model (models/hava_320.onnx; 640 modelinin ayni agirliklari, 320 giris) tum karede calisir.
     V2 hava fuzyonu aynen kullanilir (termal aday + RGB eslesmesi + derinlik denetimi; perception_runtime._aerial).
  2. 640 dogrulamasi gerekir mi? Taramada en az bir aday varsa (RGB tespiti veya termal aday) 640 model ayni
     karede calisir. Aday yoksa 640 calismaz (hiz kazanci buradan gelir).
  3. Her 320 adayi 640 adaylariyla goruntu merkez uzakligina gore birebir eslenir (match.center_gate_px):
       VERIFIED_640       : 640 da ayni yerde aday buldu ve 640 adayi RGB+termal eslesmis (priority 1)
       WEAKENED_640       : 640 ayni yerde aday buldu ama RGB+termal degil
       REJECTED_640       : 640 o yerde aday bulmadi
     640'in bulup 320'nin kacirdigi adaylar NEW_FROM_640 olarak eklenir.
  4. Cikti adaylari V2 aday alanlarini aynen tasir (sozlesme V4 ile uyumlu) + "cascade" ve "position_map_m".

Map koordinati (AerialLocalizer): aday piksel merkezi (termal maske merkezi, yoksa kutu merkezi), maskedeki medyan
derinlik (yoksa zemin duzlemi z = ground_z_m kesisimi), kamera ic parametreleri ve sensor zaman damgasindaki
map -> optik kamera TF'i (iki TF arasinda enterpolasyon). Kovaryans: piksel, derinlik, TF konum, TF tutum (roll/pitch/yaw)
ve govde merkezi modeli (kutu merkezi ile govde merkezi farki) bilesenleri toplanir.
motion_authorized her zaman false.
"""
import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np

import perception_runtime as prt
from perception_runtime import PerceptionRuntime, _num, linear_sum_assignment
from victim_localizer import PoseBuffer, cov_out, quat_to_matrix

CHI2_95_2D = 2.4477


def _center(b):
    return (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0


def _runtime(cfg_path, model_over):
    p = Path(cfg_path).resolve()
    cfg = json.loads(p.read_text(encoding="utf-8"))
    cfg = copy.deepcopy(cfg)
    cfg["aerial"]["model"] = model_over
    for prof in cfg["profiles"].values():
        prof.get("aerial", {}).pop("model", None)
    import os
    cwd = os.getcwd()
    os.chdir(p.parent)                       # model yollari config klasorune gore
    try:
        return PerceptionRuntime(cfg, sources=("aerial",))
    finally:
        os.chdir(cwd)


class AerialLocalizer:
    def __init__(self, acfg):
        self.c = acfg["localization"]
        self.fx, self.fy, self.cx, self.cy = self.c["intrinsics_fx_fy_cx_cy"]
        self.tf = PoseBuffer(self.c["map_frame_id"], self.c["camera_optical_frame_id"],
                             self.c["tf_max_interpolation_gap_s"], self.c["tf_max_extrapolation_s"], 120.0)

        self.static_T = None

    def add_transform(self, stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw):
        return self.tf.add(stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw)

    def set_static_transform(self, xyz, quat_xyzw):
        """Sabit kamera (simulasyon aerial_recon) icin /tf_static esdegeri."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_to_matrix(quat_xyzw), np.asarray(xyz, float)
        self.static_T = T

    def lookup(self, stamp_ns):
        if self.static_T is not None:
            return self.static_T, "static"
        return self.tf.lookup(int(stamp_ns))

    def locate(self, stamp_ns, u, v, depth_m):
        c = self.c
        T, why = self.lookup(stamp_ns)
        if T is None:
            return None, why
        R, t = T[:3, :3], T[:3, 3]
        ray = np.array([(u - self.cx) / self.fx, (v - self.cy) / self.fy, 1.0])
        if depth_m is not None and math.isfinite(depth_m) and depth_m > 0:
            z, src = float(depth_m), "depth"
        else:
            rw = R @ ray
            if abs(rw[2]) < 1e-6:
                return None, "ray_parallel_to_ground"
            z = (c["ground_z_m"] - t[2]) / rw[2]
            if z <= 0:
                return None, "ground_behind_camera"
            src = "ground_plane"
        pc = ray * z
        p = R @ pc + t
        rng = float(np.linalg.norm(pc))
        # kamera cercevesinde: piksel (yanal) + derinlik (eksenel) belirsizligi
        sl = c["pixel_sigma_px"] * z / self.fx
        sd = c["depth_sigma_m"] if src == "depth" else c["ground_plane_sigma_m"]
        Cc = np.diag([sl ** 2, sl ** 2, sd ** 2])
        C = R @ Cc @ R.T
        C += np.diag([c["tf_sigma_xy_m"] ** 2, c["tf_sigma_xy_m"] ** 2, c["tf_sigma_z_m"] ** 2])
        sa = math.radians(c["tf_sigma_attitude_deg"])
        C[:2, :2] += np.eye(2) * (sa * rng) ** 2               # tutum hatasi: menzille orantili yanal kayma
        C[:2, :2] += np.eye(2) * c["body_center_sigma_m"] ** 2   # gorunen bolge merkezi != govde merkezi
        hr = CHI2_95_2D * math.sqrt(max(np.linalg.eigvalsh(C[:2, :2]).max(), 0.0))
        return {"frame_id": c["map_frame_id"], "stamp_ns": int(stamp_ns), "xyz_m": [_num(x, 3) for x in p],
                "covariance_m2": cov_out(C), "sigma_xyz_m": [_num(math.sqrt(C[i, i]), 3) for i in range(3)],
                "horizontal_95_radius_m": _num(hr, 3), "range_m": _num(rng, 3), "pixel_uv": [_num(u, 1), _num(v, 1)],
                "range_source": src, "tf_lookup": why}, why


class AerialCascade:
    def __init__(self, cascade_config="aerial_cascade_config.json"):
        p = Path(cascade_config).resolve()
        self.cfg = json.loads(p.read_text(encoding="utf-8"))
        base = p.parent
        rc = base / self.cfg["runtime_config"]
        self.scan = _runtime(rc, self.cfg["scan_model"])
        self.verify = _runtime(rc, self.cfg["verify_model"])
        self.gate = float(self.cfg["match_gate_px"])
        self.loc = AerialLocalizer(self.cfg)
        self.stats = {"frames": 0, "verify_runs": 0}

    def add_transform(self, *a):
        return self.loc.add_transform(*a)

    def needs_verify(self, cands):
        """640 dogrulamasi gerekir mi?
        supported_thermal (varsayilan): 320 taramasinda insan bandinda (thermal_support) ve derinlik denetimini
          gecen (depth_valid != False) en az bir termal aday var; RGB eslesmesi olsun ya da olmasin (320'nin RGB'de
          kacirdigi kazazede de 640'a gider). Yalniz RGB (termal destegi olmayan) 320 tespiti 640'i tetiklemez.
        rgb_thermal_matched: yalniz 320'de RGB+termal eslesmis (priority 1) aday varsa.
        rgb_detection: 320'de herhangi bir RGB tespiti varsa.  any_scan_candidate: herhangi bir aday varsa."""
        pol = self.cfg["verify_policy"]
        if pol == "any_scan_candidate":
            return bool(cands)
        if pol == "rgb_detection":
            return any(c["rgb_support"] for c in cands)
        if pol == "rgb_thermal_matched":
            return any(c["priority"] == 1 for c in cands)
        return any(c["thermal_candidate"] and c["thermal_support"] and c["depth_valid"] is not False for c in cands)

    def _pair(self, A, B):
        if not A or not B:
            return {}
        cost = np.full((len(A), len(B)), prt._BIG)
        for i, a in enumerate(A):
            ca = _center(a["bbox_xyxy"])
            for j, b in enumerate(B):
                cb = _center(b["bbox_xyxy"])
                d = math.hypot(ca[0] - cb[0], ca[1] - cb[1])
                if d <= self.gate:
                    cost[i, j] = d
        r, c = linear_sum_assignment(cost)
        return {int(i): int(j) for i, j in zip(r, c) if cost[i, j] < prt._BIG}

    def _locate(self, cand, stamp, D, T=None):
        """Aday merkezi + derinlik -> map. V6 (localization.depth_source = thermal_mask): derinlik, kutudaki insan
        sicaklik bandindaki (termal maske) gecerli piksellerin medyanidir; kutunun tamami (arka plan/ortucu karisimi)
        yalniz maske yoksa kullanilir."""
        ev = cand.get("evidence") or {}
        uv = ev.get("thermal_centroid_uv") or list(_center(cand["bbox_xyxy"]))
        dep, src = None, None
        if D is not None:
            x0, y0, x1, y1 = [int(round(v)) for v in (ev.get("thermal_bbox_xyxy") or cand["bbox_xyxy"])]
            sl = (slice(max(0, y0), y1 + 1), slice(max(0, x0), x1 + 1))
            reg = D[sl]
            okd = np.isfinite(reg) & (reg > 0)
            if T is not None and self.cfg["localization"].get("depth_source") == "thermal_mask":
                lo, hi = self.cfg["localization"]["thermal_mask_band_k"]
                tk = T[sl].astype(np.float64) / 100.0
                m = okd & (tk >= lo) & (tk <= hi)
                if int(m.sum()) >= self.cfg["localization"].get("thermal_mask_min_pixels", 4):
                    dep, src = float(np.median(reg[m])), "thermal_mask_pixels"
            if dep is None and okd.any():
                dep, src = float(np.median(reg[okd])), "box_pixels"
        pos, why = self.loc.locate(stamp, float(uv[0]), float(uv[1]), dep)
        if pos is not None:
            pos["depth_pixels"] = src
        return pos, why

    def step(self, stamp_ns, rgb=None, thermal=None, depth=None, sensor_stamps_ns=None):
        t0 = time.perf_counter()
        o320 = self.scan.infer("aerial", stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                               sensor_stamps_ns=sensor_stamps_ns)
        t1 = time.perf_counter()
        need = self.needs_verify(o320["candidates"])
        o640, t2 = None, t1
        self.stats["frames"] += 1
        if need:
            o640 = self.verify.infer("aerial", stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                                     sensor_stamps_ns=sensor_stamps_ns)
            t2 = time.perf_counter()
            self.stats["verify_runs"] += 1
        D = None
        if depth is not None and o320["sensor_status"]["depth"] == "ok":
            D = depth.astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
        out_c = []
        if o640 is None:
            for c in o320["candidates"]:
                c = dict(c)
                c["cascade"] = {"stage": "SCAN_320_ONLY", "scan_320_confidence": c["confidence"],
                                "verify_640_confidence": None, "verify_640_status": None}
                out_c.append(c)
        else:
            pairs = self._pair(o320["candidates"], o640["candidates"])
            used = set(pairs.values())
            for i, c in enumerate(o320["candidates"]):
                if i in pairs:
                    v = dict(o640["candidates"][pairs[i]])
                    stg = "VERIFIED_640" if v["priority"] == 1 else "WEAKENED_640"
                    v["cascade"] = {"stage": stg, "scan_320_confidence": c["confidence"],
                                    "scan_320_status": c["status"], "verify_640_confidence": v["confidence"],
                                    "verify_640_status": v["status"]}
                    out_c.append(v)
                else:
                    c = dict(c)
                    c["priority"] = max(c["priority"], 3)
                    c["reasons"] = list(c["reasons"]) + ["not_confirmed_by_640"]
                    c["cascade"] = {"stage": "REJECTED_640", "scan_320_confidence": c["confidence"],
                                    "scan_320_status": c["status"], "verify_640_confidence": None,
                                    "verify_640_status": None}
                    out_c.append(c)
            for j, v in enumerate(o640["candidates"]):
                if j in used:
                    continue
                v = dict(v)
                v["cascade"] = {"stage": "NEW_FROM_640", "scan_320_confidence": None,
                                "verify_640_confidence": v["confidence"], "verify_640_status": v["status"]}
                out_c.append(v)
        Tck = thermal if (thermal is not None and o320["sensor_status"].get("thermal") == "ok") else None
        for c in out_c:
            pos, why = self._locate(c, stamp_ns, D, Tck)
            c["position_map_m"] = pos
            c["map_status"] = "ok" if pos is not None else why
        out_c.sort(key=lambda c: (c["priority"], -(c["confidence"] or 0.0)))
        for k, c in enumerate(out_c):
            c["candidate_id"] = f"aerial_{int(stamp_ns)}_{k:02d}"
        res = dict(o640 if o640 is not None else o320)
        lc = self.cfg["localization"]
        res["candidates"], res["candidate_count"] = out_c, len(out_c)
        res["cascade"] = {"scan_model": self.scan.models["aerial"].name, "scan_sha256": self.scan.models["aerial"].sha256,
                          "verify_model": self.verify.models["aerial"].name,
                          "verify_sha256": self.verify.models["aerial"].sha256,
                          "verify_ran": o640 is not None, "verify_policy": self.cfg["verify_policy"],
                          "latency_ms": {"scan_320": _num((t1 - t0) * 1000, 3),
                                         "verify_640": _num((t2 - t1) * 1000, 3) if o640 is not None else None,
                                         "total": _num((time.perf_counter() - t0) * 1000, 3)}}
        res["calibration"] = {"intrinsics_fx_fy_cx_cy": lc["intrinsics_fx_fy_cx_cy"],
                              "intrinsics_source": lc["_source"], "map_frame_id": lc["map_frame_id"],
                              "camera_optical_frame_id": lc["camera_optical_frame_id"],
                              "tf_lookup_at_sensor_stamp": self.loc.lookup(int(stamp_ns))[1],
                              "registration_validated": False}
        res["motion_authorized"] = False
        return res


class AerialCascadeV6(AerialCascade):
    """V6: 320 her karede tarar; 640 yalniz su durumlarda calisir (tetik nedenleri ciktida):
      new_candidate        : 320 adayi dogrulama onbelleginde (map konumu, verify_gate_m) eslesmiyor
      low_confidence       : eslesen adayin 320 guveni low_conf altinda
      significant_change   : eslesen adayin 320 guveni / kutu alani onbellektekinden belirgin farkli
      verification_expired : onbellekteki 640 karari verify_ttl_s'den eski
    Onbellek: her aday icin son 640 karari (VERIFIED / REJECTED), zamani, 320 guveni ve kutu alani.
    Cikti adayinda: cascade.stage (VERIFIED_640 / REJECTED_640 / WEAKENED_640 / NEW_FROM_640 / CACHED_VERIFIED_640 /
    CACHED_REJECTED_640 / SCAN_320_ONLY), cascade.active_verified, cascade.consumable, verification_age_s,
    trigger_reasons. Yalniz consumable=true aday aktif dogrulanmis hedef olarak tuketilebilir; REJECTED_640 ve
    onbellekten gelen reddedilmis aday asla consumable degildir."""

    def __init__(self, cascade_config="aerial_cascade_config.json"):
        super().__init__(cascade_config)
        self.v6 = self.cfg["v6_cache"]
        self.cache = []          # {"xy", "decision", "ns", "conf320", "area", "id"}
        self.next_id = 1

    def _match(self, xy):
        best, bd = None, self.v6["verify_gate_m"]
        for e in self.cache:
            d = math.hypot(xy[0] - e["xy"][0], xy[1] - e["xy"][1])
            if d <= bd:
                best, bd = e, d
        return best

    def step(self, stamp_ns, rgb=None, thermal=None, depth=None, sensor_stamps_ns=None):
        t0 = time.perf_counter()
        o320 = self.scan.infer("aerial", stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                               sensor_stamps_ns=sensor_stamps_ns)
        t1 = time.perf_counter()
        self.stats["frames"] += 1
        D = None
        if depth is not None and o320["sensor_status"]["depth"] == "ok":
            D = depth.astype(np.float32, copy=True)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
        Tck = thermal if (thermal is not None and o320["sensor_status"].get("thermal") == "ok") else None
        v6 = self.v6
        ttl = int(v6["verify_ttl_s"] * 1e9)
        cands = [c for c in o320["candidates"] if self.needs_verify([c])]       # insan bandinda termal destekli
        reasons, info320 = [], []
        for c in cands:
            pos, _ = self._locate(c, stamp_ns, D, Tck)
            xy = pos["xyz_m"][:2] if pos else None
            area = (c["bbox_xyxy"][2] - c["bbox_xyxy"][0]) * (c["bbox_xyxy"][3] - c["bbox_xyxy"][1])
            e = self._match(xy) if xy else None
            r = []
            if e is None:
                r.append("new_candidate")
            else:
                if stamp_ns - e["ns"] > ttl:
                    r.append("verification_expired")
                if (c["confidence"] or 0.0) < v6["low_conf"]:
                    r.append("low_confidence")
                if (abs((c["confidence"] or 0.0) - e["conf320"]) > v6["conf_change"]
                        or abs(area - e["area"]) / max(e["area"], 1.0) > v6["area_change"]):
                    r.append("significant_change")
            reasons += r
            info320.append((c, pos, xy, area, e, r))
        need = bool(reasons)
        o640, t2 = None, t1
        if need:
            o640 = self.verify.infer("aerial", stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                                     sensor_stamps_ns=sensor_stamps_ns)
            t2 = time.perf_counter()
            self.stats["verify_runs"] += 1
        out_c = []
        if o640 is not None:
            pairs = self._pair([x[0] for x in info320], o640["candidates"])
            used = set(pairs.values())
            for i, (c, pos, xy, area, e, r) in enumerate(info320):
                if i in pairs:
                    v = dict(o640["candidates"][pairs[i]])
                    dec = "VERIFIED" if v["priority"] == 1 else "REJECTED"
                    stage = "VERIFIED_640" if dec == "VERIFIED" else "WEAKENED_640"
                else:
                    v = dict(c)
                    v["priority"] = max(v["priority"], 3)
                    v["reasons"] = list(v["reasons"]) + ["not_confirmed_by_640"]
                    dec, stage = "REJECTED", "REJECTED_640"
                if xy is not None:
                    if e is None:
                        e = {"id": self.next_id}
                        self.next_id += 1
                        self.cache.append(e)
                    e.update(xy=xy, decision=dec, ns=stamp_ns, conf320=c["confidence"] or 0.0, area=area)
                v["cascade"] = {"stage": stage, "scan_320_confidence": c["confidence"],
                                "verify_640_confidence": v["confidence"] if i in pairs else None,
                                "trigger_reasons": r, "verification_age_s": 0.0,
                                "cache_id": e["id"] if xy is not None else None}
                out_c.append(v)
            for j, v in enumerate(o640["candidates"]):
                if j in used or not self.needs_verify([v]):
                    continue
                v = dict(v)
                pos, _ = self._locate(v, stamp_ns, D, Tck)
                dec = "VERIFIED" if v["priority"] == 1 else "REJECTED"
                if pos is not None:
                    xy = pos["xyz_m"][:2]
                    e = self._match(xy)
                    if e is None:
                        e = {"id": self.next_id}
                        self.next_id += 1
                        self.cache.append(e)
                    area = (v["bbox_xyxy"][2] - v["bbox_xyxy"][0]) * (v["bbox_xyxy"][3] - v["bbox_xyxy"][1])
                    e.update(xy=xy, decision=dec, ns=stamp_ns, conf320=0.0, area=area)
                v["cascade"] = {"stage": "NEW_FROM_640", "scan_320_confidence": None,
                                "verify_640_confidence": v["confidence"], "trigger_reasons": [],
                                "verification_age_s": 0.0, "cache_id": e["id"] if pos is not None else None}
                out_c.append(v)
        else:
            for c, pos, xy, area, e, r in info320:
                v = dict(c)
                age = (stamp_ns - e["ns"]) / 1e9
                if e["decision"] == "VERIFIED":
                    v["priority"] = 1
                    stage = "CACHED_VERIFIED_640"
                else:
                    v["priority"] = max(v["priority"], 3)
                    v["reasons"] = list(v["reasons"]) + ["rejected_by_640_cached"]
                    stage = "CACHED_REJECTED_640"
                v["cascade"] = {"stage": stage, "scan_320_confidence": c["confidence"], "verify_640_confidence": None,
                                "trigger_reasons": [], "verification_age_s": round(age, 3), "cache_id": e["id"]}
                out_c.append(v)
        # 320'de termal destekli olmayan adaylar: dogrulanmamis tarama adayi
        for c in o320["candidates"]:
            if c in cands:
                continue
            v = dict(c)
            v["priority"] = max(v["priority"], 3)
            v["cascade"] = {"stage": "SCAN_320_ONLY", "scan_320_confidence": c["confidence"],
                            "verify_640_confidence": None, "trigger_reasons": [], "verification_age_s": None,
                            "cache_id": None}
            out_c.append(v)
        for v in out_c:
            st = v["cascade"]["stage"]
            act = st in ("VERIFIED_640", "NEW_FROM_640", "CACHED_VERIFIED_640") and v["priority"] == 1
            v["cascade"]["active_verified"] = bool(act)
            v["cascade"]["consumable"] = bool(act)
            pos, why = self._locate(v, stamp_ns, D, Tck)
            v["position_map_m"] = pos
            v["map_status"] = "ok" if pos is not None else why
        out_c.sort(key=lambda c: (not c["cascade"]["active_verified"], c["priority"], -(c["confidence"] or 0.0)))
        for k, c in enumerate(out_c):
            c["candidate_id"] = f"aerial_{int(stamp_ns)}_{k:02d}"
        self.cache = [e for e in self.cache if stamp_ns - e["ns"] <= int(v6["cache_forget_s"] * 1e9)]
        res = dict(o640 if o640 is not None else o320)
        lc = self.cfg["localization"]
        res["candidates"], res["candidate_count"] = out_c, len(out_c)
        res["cascade"] = {"version": "v6_cache", "scan_model": self.scan.models["aerial"].name,
                          "verify_model": self.verify.models["aerial"].name, "verify_ran": o640 is not None,
                          "trigger_reasons": sorted(set(reasons)), "cache_size": len(self.cache),
                          "latency_ms": {"scan_320": _num((t1 - t0) * 1000, 3),
                                         "verify_640": _num((t2 - t1) * 1000, 3) if o640 is not None else None,
                                         "total": _num((time.perf_counter() - t0) * 1000, 3)},
                          "consumable_rule": "yalniz cascade.consumable=true aday aktif dogrulanmis hedef olarak kullanilir"}
        res["calibration"] = {"intrinsics_fx_fy_cx_cy": lc["intrinsics_fx_fy_cx_cy"], "intrinsics_source": lc["_source"],
                              "map_frame_id": lc["map_frame_id"], "camera_optical_frame_id": lc["camera_optical_frame_id"],
                              "tf_lookup_at_sensor_stamp": self.loc.lookup(int(stamp_ns))[1],
                              "registration_validated": False}
        res["motion_authorized"] = False
        return res


def main():
    ap = argparse.ArgumentParser(description="IHA 320 tarama + 640 dogrulama (tek kare PNG)")
    ap.add_argument("--rgb"), ap.add_argument("--thermal"), ap.add_argument("--depth")
    ap.add_argument("--config", default=str(Path(__file__).with_name("aerial_cascade_config.json")))
    a = ap.parse_args()
    cas = AerialCascade(a.config)
    st = cas.cfg["localization"]["static_tf_map_from_optical"]
    cas.loc.set_static_transform(st["xyz"], st["quat_xyzw"])
    rgb = prt.load_rgb_png(a.rgb)
    th = prt.load_thermal_png_centikelvin(a.thermal) if a.thermal else None
    d = prt.load_depth_png_mm_as_m(a.depth) if a.depth else None
    print(prt.to_json(cas.step(1, rgb=rgb, thermal=th, depth=d,
                               sensor_stamps_ns={"rgb": 1, "thermal": 1, "depth": 1})))


if __name__ == "__main__":
    main()
