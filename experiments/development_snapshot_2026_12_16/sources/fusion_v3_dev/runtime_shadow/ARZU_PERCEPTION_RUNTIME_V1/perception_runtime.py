"""RESCUE Perception Runtime V1: V4 kara + 640 hava modeli icin ortak, ROS'tan bagimsiz, salt-okuma cikarim arayuzu.

    from perception_runtime import PerceptionRuntime, to_json
    rt = PerceptionRuntime("config.json")
    out = rt.infer(source="ground", stamp_ns=stamp_ns, rgb=rgb, thermal=thermal, depth=depth,
                   sensor_stamps_ns={"rgb": stamp_ns, "thermal": stamp_ns, "depth": stamp_ns})
    print(to_json(out))

Girdi sozlesmesi (adapter tarafinda donusturulmus olmali):
    rgb      uint8   [H, W, 3]  RGB sirasi
    thermal  uint16  [H, W]     centikelvin (K = deger / 100)
    depth    float32 [H, W]     metre; <= 0, NaN, Inf gecersiz piksel sayilir
    kara H x W = 240 x 320, hava 640 x 640. Eksik modalite None verilir.

Bu modul hareket komutu uretmez, world/map koordinati hesaplamaz: position_world_m / position_map_m her zaman null,
motion_authorized ve registration_validated her zaman false. On/son isleme Arzu_V4_Teslim/tools/edge_pipeline.py'nin
degistirilmemis kopyasidir. Bagimliliklar: numpy, Pillow, onnxruntime (CPU), scipy.
"""
import hashlib
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from edge_pipeline import boxes, pre

SCHEMA_VERSION = "rescue_perception_runtime_v1"
SOURCES = ("ground", "aerial")
_BIG = 1e6


class InputError(ValueError):
    """Deterministik girdi hatasi. code alani makine tarafindan okunur."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


class ModelIntegrityError(RuntimeError):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _num(x, nd=4):
    """JSON icin: NaN/Inf/None -> None."""
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if math.isfinite(x) else None


def to_json(result, **kw):
    """allow_nan=False: NaN/Inf JSON'a yazilamaz (null + neden ile tasinir)."""
    return json.dumps(result, ensure_ascii=False, allow_nan=False, **kw)


# ---------------------------------------------------------------- girdi dogrulama
def _validate(source, stamp_ns, rgb, thermal, depth, sensor_stamps_ns, hw, max_skew_ns):
    """Cikarimdan once tum girdileri denetler. Sekil/dtype/birim hatasi -> InputError.
    Eksik modalite, tamamen gecersiz derinlik, zaman uyumsuzlugu -> hata degil, statu."""
    if source not in SOURCES:
        raise InputError("bad_source", f"source {source!r} not in {SOURCES}")
    if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, (int, np.integer)) or stamp_ns < 0:
        raise InputError("bad_stamp", "stamp_ns must be a non-negative integer (nanoseconds)")
    stamps = dict(sensor_stamps_ns or {})
    h, w = hw
    arrays = {"rgb": rgb, "thermal": thermal, "depth": depth}
    spec = {"rgb": (np.uint8, (h, w, 3)), "thermal": (np.uint16, (h, w)), "depth": (np.float32, (h, w))}
    status, reasons = {}, {}
    for k, a in arrays.items():
        if a is None:
            status[k] = "missing"
            continue
        if not isinstance(a, np.ndarray):
            raise InputError(f"{k}_type", f"{k} must be numpy.ndarray, got {type(a).__name__}")
        dt, shape = spec[k]
        if a.dtype != dt:
            raise InputError(f"{k}_dtype", f"{k} dtype {a.dtype} != {np.dtype(dt)}")
        if a.shape != shape:
            raise InputError(f"{k}_shape", f"{k} shape {a.shape} != {shape}")
        if k not in stamps:
            raise InputError("stamp_missing", f"sensor_stamps_ns has no entry for provided modality {k!r}")
        s = stamps[k]
        if isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 0:
            raise InputError("bad_stamp", f"sensor_stamps_ns[{k!r}] must be a non-negative integer")
        status[k] = "ok"
    # birim denetimi (yalnizca belirgin hatalar: Kelvin/Celsius verilen termal, mm verilen derinlik)
    if status["thermal"] == "ok":
        med = float(np.median(thermal))
        if not 20000.0 <= med <= 40000.0:
            raise InputError("thermal_unit", f"thermal median {med:.0f} outside 20000..40000 centikelvin (200..400 K)")
    depth_m = None
    if status["depth"] == "ok":
        finite = depth[np.isfinite(depth)]
        if finite.size and float(finite.max()) > 1000.0:
            raise InputError("depth_unit", f"depth max {float(finite.max()):.1f} > 1000: expected metres, not mm")
        depth_m = depth.astype(np.float32, copy=True)
        depth_m[~np.isfinite(depth_m) | (depth_m <= 0)] = np.nan
        if not np.isfinite(depth_m).any():
            status["depth"] = "invalid"
            reasons["depth"] = "no_valid_depth_pixels"
    # zaman: her modalite cercevenin stamp_ns degerine gore; tolerans disi modalite fuzyona girmez
    for k in arrays:
        if status[k] in ("ok", "invalid") and abs(int(stamps[k]) - int(stamp_ns)) > max_skew_ns:
            status[k] = "stamp_mismatch"
            reasons[k] = f"|stamp-{k} - stamp_ns| = {abs(int(stamps[k]) - int(stamp_ns))} ns > {max_skew_ns} ns"
    thermal_k = thermal.astype(np.float32) * np.float32(0.01) if status["thermal"] == "ok" else None
    rgb_ok = rgb if status["rgb"] == "ok" else None
    depth_ok = depth_m if status["depth"] == "ok" else None
    used_stamps = {k: (int(stamps[k]) if k in stamps else None) for k in arrays}
    return status, reasons, used_stamps, rgb_ok, thermal_k, depth_ok


# ---------------------------------------------------------------- kara kaniti (evaluate_v4.ground_feats ile ayni)
def ground_evidence(xyxy, T, D, cfg):
    tc, dc = cfg["thermal"], cfg["depth"]
    H, W = cfg["image_hw"]
    x1, y1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
    x2, y2 = min(W, int(math.ceil(xyxy[2]))), min(H, int(math.ceil(xyxy[3])))
    ev, reasons = {}, []
    band = None
    if T is None:
        ev.update(thermal_band_fraction=None, thermal_support=None)
    else:
        t = T[y1:y2, x1:x2]
        band = (t >= tc["human_band_k"][0]) & (t <= tc["human_band_k"][1])
        frac = float(band.mean()) if t.size else 0.0
        ev.update(thermal_band_fraction=frac, thermal_support=bool(frac >= tc["min_band_fraction"]))
        if not ev["thermal_support"]:
            reasons.append("thermal_support_absent")
    if D is None:
        ev.update(valid_depth_fraction=None, depth_valid=None, depth_median_m=None, depth_front_m=None,
                  localization_ready=False)
        return ev, reasons
    dd = D[y1:y2, x1:x2]
    fin = np.isfinite(dd)
    ev["valid_depth_fraction"] = float(fin.mean()) if dd.size else 0.0
    df = float(np.percentile(dd[fin], 20)) if fin.any() else float("nan")
    if band is not None and band.size and band.sum() >= 3 and np.isfinite(dd[band]).any():
        dh = float(np.nanmedian(dd[band]))
    else:
        dh = float("nan")
    ev["depth_median_m"], ev["depth_front_m"] = dh, df
    # depth_valid: insan bandi piksellerinde (termal yoksa kutuda) gecerli derinlik var mi
    ev["depth_valid"] = bool(math.isfinite(dh)) if T is not None else bool(math.isfinite(df))
    if not ev["depth_valid"]:
        reasons.append("depth_no_valid_pixels_on_candidate")
    gfx = (W / 2) / math.tan(dc["hfov_rad"] / 2)
    ready = False
    if ev["thermal_support"] and math.isfinite(dh) and math.isfinite(df):
        size = max((x2 - x1) * dh / gfx, (y2 - y1) * dh / gfx)
        consistent = abs(dh - df) <= dc["consistency_m"]
        ready = bool(consistent and size <= dc["max_physical_size_m"])
        if not consistent:
            reasons.append("depth_inconsistent")
        if size > dc["max_physical_size_m"]:
            reasons.append("physical_size_exceeds_limit")
    ev["localization_ready"] = ready
    return ev, reasons


# ---------------------------------------------------------------- hava termal adaylari (v4_data.thermal_candidates_from ile ayni)
def cv_ellipse_kernel(n):
    """cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)) ile ayni kural (cv2 runtime bagimliligi olmadan)."""
    k = np.zeros((n, n), bool)
    r = c = n // 2
    inv = 1.0 / (r * r) if r else 0.0
    for i in range(n):
        dy = i - r
        if abs(dy) <= r:
            dx = int(round(c * math.sqrt((r * r - dy * dy) * inv)))
            k[i, max(c - dx, 0):min(c + dx + 1, n)] = True
    return k


def thermal_candidates(T, tcfg):
    warm = T > tcfg["warm_k"]
    grouped = ndimage.binary_dilation(warm, structure=cv_ellipse_kernel(tcfg["group_kernel_px"]))
    lab, n = ndimage.label(grouped, structure=np.ones((3, 3), bool))
    lo, hi = tcfg["human_band_k"]
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):   # etiket penceresi: sonuc tum goruntuyle ayni, daha hizli
        m = (lab[sl] == i) & warm[sl]
        if m.sum() < tcfg["min_pixels"]:
            continue
        ys, xs = np.nonzero(m)
        ys, xs = ys + sl[0].start, xs + sl[1].start
        vals = T[ys, xs]
        out.append({"pixel": (float(xs.mean()), float(ys.mean())), "area": int(m.sum()),
                    "bbox": [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
                    "human_band_frac": float(np.mean((vals >= lo) & (vals <= hi))), "mask_idx": (ys, xs)})
    return out


def _center(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def pair_one_to_one(cands, dets, radius):
    """aerial_verify.pair_one_to_one ile ayni: kapi icinde toplam merkez uzakligi en kucuk birebir eslesme."""
    if not cands or not dets:
        return {}
    cost = np.full((len(cands), len(dets)), _BIG)
    for i, c in enumerate(cands):
        u, v = c["pixel"]
        for j, d in enumerate(dets):
            cx, cy = _center(d["xyxy"])
            du = math.hypot(cx - u, cy - v)
            if du < radius:
                cost[i, j] = du
    r, c_ = linear_sum_assignment(cost)
    return {int(i): int(j) for i, j in zip(r, c_) if cost[i, j] < _BIG}


def aerial_depth_ok(cand, D, dcfg):
    """evaluate_v4.aerial_depth_ok ile ayni: derinlikten alan ve cevreye gore yukseklik insan sinirlarinda mi."""
    ys, xs = cand["mask_idx"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        dz = np.nanmedian(D[ys, xs])
        o, i = dcfg["ring_outer_px"], dcfg["ring_inner_px"]
        # Halka yalnizca maske cevresindeki pencerede hesaplanir (pay = o // 2): tum goruntu dilatasyonuyla ayni sonuc.
        pad = o // 2
        y0, y1 = max(0, int(ys.min()) - pad), min(D.shape[0], int(ys.max()) + pad + 1)
        x0, x1 = max(0, int(xs.min()) - pad), min(D.shape[1], int(xs.max()) + pad + 1)
        m = np.zeros((y1 - y0, x1 - x0), bool)
        m[ys - y0, xs - x0] = True
        ring = ndimage.binary_dilation(m, np.ones((o, o), bool)) & ~ndimage.binary_dilation(m, np.ones((i, i), bool))
        win = D[y0:y1, x0:x1]
        dr = np.nanmedian(win[ring]) if ring.any() else np.nan
    if not np.isfinite(dz) or not np.isfinite(dr):
        return False
    area = len(xs) * (dz / dcfg["focal_px"]) ** 2
    height = dr - dz
    return bool(dcfg["area_m2"][0] <= area <= dcfg["area_m2"][1] and dcfg["height_m"][0] <= height <= dcfg["height_m"][1])


# ---------------------------------------------------------------- model oturumu
class _Model:
    def __init__(self, mcfg, ocfg, base):
        import onnxruntime as ort
        path = Path(mcfg["path"])
        path = path if path.is_absolute() else (base / path).resolve()
        if not path.exists():
            raise ModelIntegrityError(f"model not found: {path}")
        digest = sha256_file(path)
        if digest != mcfg["sha256"]:
            raise ModelIntegrityError(f"sha256 mismatch for {path}: {digest} != {mcfg['sha256']}")
        o = ort.SessionOptions()
        o.intra_op_num_threads, o.inter_op_num_threads = ocfg["intra_op_threads"], ocfg["inter_op_threads"]
        t0 = time.perf_counter()
        self.s = ort.InferenceSession(str(path), sess_options=o, providers=[ocfg["provider"]])
        self.load_ms = (time.perf_counter() - t0) * 1000
        self.inp = self.s.get_inputs()[0]
        sz = mcfg["imgsz"]
        if list(self.inp.shape) != [1, 3, sz, sz] or self.inp.type != "tensor(float)":
            raise ModelIntegrityError(f"unexpected input {self.inp.shape} {self.inp.type}")
        outs = self.s.get_outputs()
        if len(outs) != 1 or len(outs[0].shape) != 3 or outs[0].shape[:2] != [1, 5]:
            raise ModelIntegrityError(f"unexpected output {[x.shape for x in outs]}")
        t0 = time.perf_counter()
        for _ in range(ocfg["warmup_runs"]):
            self.s.run(None, {self.inp.name: np.zeros((1, 3, sz, sz), np.float32)})
        self.warmup_ms = (time.perf_counter() - t0) * 1000
        self.path, self.sha256, self.imgsz, self.name = str(path), digest, sz, mcfg["name"]
        self.providers = self.s.get_providers()

    def detect(self, rgb, conf, nms_iou, lat):
        t0 = time.perf_counter()
        x, meta = pre(Image.fromarray(rgb), self.imgsz)
        t1 = time.perf_counter()
        raw = self.s.run(None, {self.inp.name: x})[0]
        t2 = time.perf_counter()
        dets = boxes(raw, meta, conf, nms_iou)
        t3 = time.perf_counter()
        lat["pre"], lat["infer"], lat["nms"] = (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000
        return dets


# ---------------------------------------------------------------- ana arayuz
class PerceptionRuntime:
    def __init__(self, config="config.json", sources=SOURCES):
        if isinstance(config, (str, Path)):
            self.config_path = Path(config).resolve()
            self.cfg = json.loads(self.config_path.read_text(encoding="utf-8"))
            base = self.config_path.parent
        else:
            self.config_path, self.cfg, base = None, config, Path.cwd()
        if self.cfg.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"config schema_version != {SCHEMA_VERSION}")
        self.models = {s: _Model(self.cfg[s]["model"], self.cfg["onnx"], base) for s in sources}

    def model_info(self):
        return {s: {"name": m.name, "path": m.path, "sha256": m.sha256, "providers": m.providers,
                    "load_ms": _num(m.load_ms, 2), "warmup_ms": _num(m.warmup_ms, 2)} for s, m in self.models.items()}

    def infer(self, source, stamp_ns, rgb=None, thermal=None, depth=None, sensor_stamps_ns=None, calibration=None):
        t_start = time.perf_counter()
        if source not in self.models:
            raise InputError("source_not_loaded", f"source {source!r} not loaded in this runtime")
        cfg = self.cfg[source]
        status, reasons, stamps, rgb_ok, T, D = _validate(
            source, stamp_ns, rgb, thermal, depth, sensor_stamps_ns, tuple(cfg["image_hw"]),
            int(self.cfg["sync"]["max_sensor_skew_ns"]))
        lat = {"pre": None, "infer": None, "nms": None, "fusion": None, "total": None}
        model = self.models[source]
        dets = model.detect(rgb_ok, cfg["rgb"]["conf"], cfg["rgb"]["nms_iou"], lat) if rgb_ok is not None else []
        t_f = time.perf_counter()
        cands = self._ground(dets, T, D, cfg) if source == "ground" else self._aerial(dets, T, D, cfg)
        cands.sort(key=lambda c: (c["priority"], -(c["confidence"] or 0.0), -(c["thermal_band_fraction"] or 0.0)))
        for k, c in enumerate(cands):
            c["candidate_id"] = f"{source}_{int(stamp_ns)}_{k:02d}"
        lat["fusion"] = (time.perf_counter() - t_f) * 1000
        lat["total"] = (time.perf_counter() - t_start) * 1000
        return {
            "schema_version": SCHEMA_VERSION,
            "source": source,
            "stamp_ns": int(stamp_ns),
            "sensor_stamps_ns": stamps,
            "max_sensor_skew_ns": int(self.cfg["sync"]["max_sensor_skew_ns"]),
            "image_hw": list(cfg["image_hw"]),
            "sensor_status": status,
            "sensor_status_reason": reasons,
            "model": {"name": model.name, "sha256": model.sha256, "provider": model.providers[0]},
            "thresholds": {"conf": cfg["rgb"]["conf"], "nms_iou": cfg["rgb"]["nms_iou"]},
            "latency_ms": {k: _num(v, 3) for k, v in lat.items()},
            "candidate_count": len(cands),
            "candidates": cands,
            "calibration_received": calibration is not None,
            "registration_validated": False,
            "motion_authorized": False,
        }

    # ----- kara: her RGB tespiti bir aday; termal/derinlik yalnizca kanit ekler, aday silinmez
    def _ground(self, dets, T, D, cfg):
        out = []
        for d in dets:
            ev, why = ground_evidence(d["xyxy"], T, D, cfg)
            if T is None:
                st, prio, why = "RGB_CANDIDATE_THERMAL_UNAVAILABLE", 2, ["thermal_unavailable"] + why
            elif ev["thermal_support"]:
                st, prio = "RGB_THERMAL_CANDIDATE", 1
            else:
                st, prio = "RGB_ONLY_CANDIDATE", 3
            if D is None:
                why.append("depth_unavailable")
            out.append(self._cand(
                status=st, priority=prio, bbox=d["xyxy"], conf=d["confidence"], rgb_support=True,
                thermal_candidate=None, thermal_support=ev["thermal_support"],
                thermal_band_fraction=ev["thermal_band_fraction"], valid_depth_fraction=ev["valid_depth_fraction"],
                depth_valid=ev["depth_valid"], localization_ready=ev["localization_ready"],
                evidence={"bbox_from": "rgb_v4", "depth_median_m": _num(ev["depth_median_m"]),
                          "depth_front_m": _num(ev["depth_front_m"])}, reasons=why))
        return out

    # ----- hava: termal adaylar ve RGB kutulari birebir eslesir; eslesmeyenler korunur
    def _aerial(self, dets, T, D, cfg):
        tc = thermal_candidates(T, cfg["thermal"]) if T is not None else []
        pairs = pair_one_to_one(tc, dets, cfg["match"]["center_gate_px"])
        out = []
        for i, c in enumerate(tc):
            d = dets[pairs[i]] if i in pairs else None
            sup = bool(c["human_band_frac"] >= cfg["thermal"]["min_band_fraction"])
            if D is not None:
                ys, xs = c["mask_idx"]
                vdf = float(np.isfinite(D[ys, xs]).mean())
                dok = aerial_depth_ok(c, D, cfg["depth"])
            else:
                vdf, dok = None, None
            why = [] if sup else ["thermal_band_fraction_below_threshold"]
            if dok is False:
                why.append("depth_check_failed")
            if D is None:
                why.append("depth_unavailable")
            if d is None:
                why.append("no_rgb_match")
            prio = 1 if (d is not None and sup and dok is not False) else 2
            dist = math.hypot(_center(d["xyxy"])[0] - c["pixel"][0], _center(d["xyxy"])[1] - c["pixel"][1]) if d else None
            out.append(self._cand(
                status="RGB_THERMAL_MATCHED" if d is not None else "THERMAL_ONLY_CANDIDATE", priority=prio,
                bbox=d["xyxy"] if d is not None else c["bbox"], conf=d["confidence"] if d is not None else None,
                rgb_support=d is not None, thermal_candidate=True, thermal_support=sup,
                thermal_band_fraction=c["human_band_frac"], valid_depth_fraction=vdf, depth_valid=dok,
                localization_ready=bool(dok) if dok is not None else False,
                evidence={"bbox_from": "rgb_hava_640" if d is not None else "thermal_mask",
                          "thermal_bbox_xyxy": [_num(x, 1) for x in c["bbox"]],
                          "thermal_centroid_uv": [_num(x, 1) for x in c["pixel"]], "thermal_pixels": c["area"],
                          "center_distance_px": _num(dist, 2)}, reasons=why))
        used = set(pairs.values())
        for j, d in enumerate(dets):
            if j in used:
                continue
            if D is not None:
                H, W = cfg["image_hw"]
                x1, y1 = max(0, int(d["xyxy"][0])), max(0, int(d["xyxy"][1]))
                x2, y2 = min(W, int(math.ceil(d["xyxy"][2]))), min(H, int(math.ceil(d["xyxy"][3])))
                reg = D[y1:y2, x1:x2]
                vdf = float(np.isfinite(reg).mean()) if reg.size else 0.0
            else:
                vdf = None
            why = ["no_thermal_match"] if T is not None else ["thermal_unavailable"]
            why.append("depth_check_requires_thermal_mask" if D is not None else "depth_unavailable")
            out.append(self._cand(
                status="RGB_ONLY_CANDIDATE" if T is not None else "RGB_CANDIDATE_THERMAL_UNAVAILABLE", priority=3,
                bbox=d["xyxy"], conf=d["confidence"], rgb_support=True, thermal_candidate=False,
                thermal_support=False if T is not None else None, thermal_band_fraction=None,
                valid_depth_fraction=vdf, depth_valid=None, localization_ready=False,
                evidence={"bbox_from": "rgb_hava_640"}, reasons=why))
        return out

    @staticmethod
    def _cand(status, priority, bbox, conf, rgb_support, thermal_candidate, thermal_support, thermal_band_fraction,
              valid_depth_fraction, depth_valid, localization_ready, evidence, reasons):
        return {"candidate_id": None, "status": status, "priority": priority,
                "bbox_xyxy": [_num(x, 2) for x in bbox], "confidence": _num(conf),
                "rgb_support": rgb_support, "thermal_candidate": thermal_candidate, "thermal_support": thermal_support,
                "thermal_band_fraction": _num(thermal_band_fraction), "valid_depth_fraction": _num(valid_depth_fraction),
                "depth_valid": depth_valid, "localization_ready": localization_ready,
                "position_world_m": None, "position_map_m": None, "evidence": evidence, "reasons": reasons}


# ---------------------------------------------------------------- veri seti adapterleri (PNG -> sozlesme birimleri)
def load_rgb_png(path):
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def load_thermal_png_centikelvin(path):
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype.kind not in "ui" or a.min() < 0 or a.max() > 65535:
        raise InputError("thermal_png", f"unexpected thermal PNG {path}: {a.dtype}")
    return a.astype(np.uint16)


def load_depth_png_mm_as_m(path):
    """Veri seti PNG: uint16 mm, 0 = gecersiz -> float32 metre, gecersiz NaN."""
    with Image.open(path) as im:
        a = np.asarray(im)
    if a.dtype.kind not in "ui":
        raise InputError("depth_png", f"unexpected depth PNG {path}: {a.dtype}")
    d = a.astype(np.float32) / np.float32(1000.0)
    d[a == 0] = np.nan
    return d
