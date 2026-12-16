"""Otomatik testler: eksik sensor, gecersiz derinlik, eslesmeyen aday, zaman damgasi uyumsuzlugu ve girdi hatalari.

Calistirma: python -m pytest -q tests
Modeller paketteki models/ klasorundedir; bulunamazsa testler ATLANMAZ, hata verir.
Ornek kareler tests/data altindadir (dataset_kara_v4 ve dataset_hava_v4 test_yeni'den birer kare, degistirilmeden).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
import perception_runtime as pr  # noqa: E402
from perception_runtime import InputError, PerceptionRuntime, to_json  # noqa: E402

CFG = PKG / "config.json"
DATA = Path(__file__).resolve().parent / "data"
S = 5_000_000_000


def _model_paths():
    cfg = json.loads(CFG.read_text())
    return [(CFG.parent / cfg[s]["model"]["path"]).resolve() for s in ("ground", "aerial")]


def test_model_files_present():
    missing = [str(p) for p in _model_paths() if not p.exists()]
    assert not missing, f"model dosyalari bulunamadi: {missing}"




@pytest.fixture(scope="module")
def rt():
    return PerceptionRuntime(CFG)


def stamps(*keys, **override):
    d = {k: S for k in keys}
    d.update(override)
    return d


def _frame(kind):
    root = DATA / kind
    p = next((root / "images").glob("*.png"))
    return (pr.load_rgb_png(p), pr.load_thermal_png_centikelvin(root / "thermal" / p.name),
            pr.load_depth_png_mm_as_m(root / "depth" / p.name))


def ground_frame():
    """Gercek kara test karesi (etiketli kazazede iceren)."""
    return _frame("ground")


def aerial_frame():
    return _frame("aerial")


def assert_contract(out):
    to_json(out)                                   # NaN/Inf varsa ValueError
    assert out["motion_authorized"] is False and out["registration_validated"] is False
    for k in ("pre", "infer", "nms", "fusion", "total"):
        assert k in out["latency_ms"]
    for c in out["candidates"]:
        assert c["position_world_m"] is None and c["position_map_m"] is None
        for k in ("bbox_xyxy", "confidence", "thermal_support", "valid_depth_fraction", "depth_valid", "status",
                  "rgb_support", "localization_ready", "candidate_id"):
            assert k in c
    assert out["source"] in ("ground", "aerial") and isinstance(out["stamp_ns"], int)


# ------------------------------------------------------------ tam girdi
def test_ground_full_frame_contract(rt):
    rgb, th, d = ground_frame()
    out = rt.infer("ground", S, rgb, th, d, stamps("rgb", "thermal", "depth"))
    assert_contract(out)
    assert out["sensor_status"] == {"rgb": "ok", "thermal": "ok", "depth": "ok"}
    assert out["candidate_count"] >= 1
    for c in out["candidates"]:
        assert c["rgb_support"] is True and c["thermal_support"] in (True, False)
    pr_list = [c["priority"] for c in out["candidates"]]
    assert pr_list == sorted(pr_list)              # RGB+termal destekli adaylar once


# ------------------------------------------------------------ eksik sensor
def test_ground_missing_thermal_keeps_rgb_candidates(rt):
    rgb, th, d = ground_frame()
    full = rt.infer("ground", S, rgb, th, d, stamps("rgb", "thermal", "depth"))
    out = rt.infer("ground", S, rgb, None, d, stamps("rgb", "depth"))
    assert_contract(out)
    assert out["sensor_status"]["thermal"] == "missing"
    assert out["candidate_count"] == full["candidate_count"]
    for c in out["candidates"]:
        assert c["thermal_support"] is None and c["status"] == "RGB_CANDIDATE_THERMAL_UNAVAILABLE"
        assert c["confidence"] is not None and c["localization_ready"] is False


def test_ground_missing_depth(rt):
    rgb, th, _ = ground_frame()
    out = rt.infer("ground", S, rgb, th, None, stamps("rgb", "thermal"))
    assert_contract(out)
    assert out["sensor_status"]["depth"] == "missing"
    for c in out["candidates"]:
        assert c["valid_depth_fraction"] is None and c["depth_valid"] is None and c["localization_ready"] is False
        assert "depth_unavailable" in c["reasons"]


def test_ground_missing_rgb_no_candidates(rt):
    _, th, d = ground_frame()
    out = rt.infer("ground", S, None, th, d, stamps("thermal", "depth"))
    assert_contract(out)
    assert out["sensor_status"]["rgb"] == "missing" and out["candidate_count"] == 0
    assert out["latency_ms"]["infer"] is None


def test_aerial_missing_rgb_keeps_thermal_candidates_conf_null(rt):
    _, th, d = aerial_frame()
    out = rt.infer("aerial", S, None, th, d, stamps("thermal", "depth"))
    assert_contract(out)
    assert out["candidate_count"] >= 1
    for c in out["candidates"]:
        assert c["status"] == "THERMAL_ONLY_CANDIDATE" and c["confidence"] is None and c["rgb_support"] is False


def test_aerial_missing_thermal_rgb_candidates_thermal_null(rt):
    rgb, _, d = aerial_frame()
    out = rt.infer("aerial", S, rgb, None, d, stamps("rgb", "depth"))
    assert_contract(out)
    assert out["candidate_count"] >= 1
    for c in out["candidates"]:
        assert c["status"] == "RGB_CANDIDATE_THERMAL_UNAVAILABLE" and c["thermal_support"] is None


# ------------------------------------------------------------ gecersiz derinlik
@pytest.mark.parametrize("fill", [np.nan, 0.0, -1.0, np.inf])
def test_ground_invalid_depth_does_not_delete_candidates(rt, fill):
    rgb, th, d = ground_frame()
    full = rt.infer("ground", S, rgb, th, d, stamps("rgb", "thermal", "depth"))
    bad = np.full_like(d, fill)
    out = rt.infer("ground", S, rgb, th, bad, stamps("rgb", "thermal", "depth"))
    assert_contract(out)
    assert out["sensor_status"]["depth"] == "invalid"
    assert out["sensor_status_reason"]["depth"] == "no_valid_depth_pixels"
    assert out["candidate_count"] == full["candidate_count"]          # gercek adaylar silinmez
    assert [c["thermal_support"] for c in out["candidates"]] == [c["thermal_support"] for c in full["candidates"]]
    for c in out["candidates"]:
        assert c["localization_ready"] is False and c["valid_depth_fraction"] is None


def test_ground_evidence_partial_invalid_depth_reports_fraction():
    cfg = json.loads(CFG.read_text())["ground"]
    T = np.full((240, 320), 293.15, np.float32)
    T[50:100, 50:100] = 305.0                       # insan bandi
    D = np.full((240, 320), 3.0, np.float32)
    D[50:100, 50:75] = np.nan                       # kutunun yarisi gecersiz
    ev, why = pr.ground_evidence([50, 50, 100, 100], T, D, cfg)
    assert ev["thermal_support"] is True
    assert math.isclose(ev["valid_depth_fraction"], 0.5)
    assert ev["depth_valid"] is True and ev["localization_ready"] is True
    D[50:100, 50:100] = np.nan
    ev, why = pr.ground_evidence([50, 50, 100, 100], T, D, cfg)
    assert ev["valid_depth_fraction"] == 0.0 and ev["depth_valid"] is False and ev["localization_ready"] is False
    assert ev["thermal_support"] is True            # termal kanit korunur
    assert "depth_no_valid_pixels_on_candidate" in why


# ------------------------------------------------------------ eslesmeyen aday (hava, birebir)
def _aerial_cfg():
    return json.loads(CFG.read_text())["aerial"]


def _blob(T, cx, cy, r=6, k=306.0):
    T[cy - r:cy + r, cx - r:cx + r] = k


def test_aerial_one_to_one_unmatched_kept():
    cfg = _aerial_cfg()
    T = np.full((640, 640), 293.15, np.float32)
    _blob(T, 100, 100)          # RGB kutusuyla eslesecek
    _blob(T, 400, 400)          # RGB yok -> THERMAL_ONLY
    D = np.full((640, 640), 29.7, np.float32)
    D[94:106, 94:106] = 29.5
    D[394:406, 394:406] = 29.5
    dets = [{"xyxy": [92.0, 92.0, 108.0, 108.0], "confidence": 0.9},     # aday 1 ile eslesir
            {"xyxy": [250.0, 250.0, 270.0, 270.0], "confidence": 0.4}]   # termal yok -> RGB_ONLY
    rt_like = PerceptionRuntime.__new__(PerceptionRuntime)
    out = rt_like._aerial(dets, T, D, cfg)
    st = sorted(c["status"] for c in out)
    assert st == ["RGB_ONLY_CANDIDATE", "RGB_THERMAL_MATCHED", "THERMAL_ONLY_CANDIDATE"]
    only_t = next(c for c in out if c["status"] == "THERMAL_ONLY_CANDIDATE")
    assert only_t["confidence"] is None and only_t["rgb_support"] is False and only_t["thermal_support"] is True
    only_r = next(c for c in out if c["status"] == "RGB_ONLY_CANDIDATE")
    assert only_r["thermal_support"] is False and only_r["thermal_candidate"] is False and only_r["priority"] == 3


def test_aerial_one_box_cannot_confirm_two_candidates():
    cands = [{"pixel": (100.0, 100.0)}, {"pixel": (104.0, 100.0)}]
    dets = [{"xyxy": [92.0, 92.0, 108.0, 108.0], "confidence": 0.9}]
    pairs = pr.pair_one_to_one(cands, dets, 15.0)
    assert len(pairs) == 1 and list(pairs.values()) == [0]
    assert pr.pair_one_to_one(cands, [{"xyxy": [300, 300, 310, 310], "confidence": 0.9}], 15.0) == {}
    assert pr.pair_one_to_one(cands, [], 15.0) == {}


# ------------------------------------------------------------ zaman damgasi uyumsuzlugu
def test_ground_thermal_stamp_mismatch_not_fused(rt):
    rgb, th, d = ground_frame()
    out = rt.infer("ground", S, rgb, th, d, stamps("rgb", "thermal", "depth", thermal=S + 1))
    assert_contract(out)
    assert out["sensor_status"]["thermal"] == "stamp_mismatch" and "thermal" in out["sensor_status_reason"]
    assert out["candidate_count"] >= 1
    for c in out["candidates"]:
        assert c["thermal_support"] is None and c["status"] == "RGB_CANDIDATE_THERMAL_UNAVAILABLE"


def test_aerial_depth_stamp_mismatch_not_used(rt):
    rgb, th, d = aerial_frame()
    out = rt.infer("aerial", S, rgb, th, d, stamps("rgb", "thermal", "depth", depth=S - 50_000_000))
    assert_contract(out)
    assert out["sensor_status"]["depth"] == "stamp_mismatch"
    for c in out["candidates"]:
        assert c["depth_valid"] is None and c["valid_depth_fraction"] is None


def test_rgb_stamp_mismatch_reports_status_not_detections(rt):
    rgb, th, d = ground_frame()
    out = rt.infer("ground", S, rgb, th, d, stamps("rgb", "thermal", "depth", rgb=S + 10))
    assert out["sensor_status"]["rgb"] == "stamp_mismatch" and out["candidate_count"] == 0


def test_missing_stamp_for_provided_modality_is_error(rt):
    rgb, th, d = ground_frame()
    with pytest.raises(InputError) as e:
        rt.infer("ground", S, rgb, th, d, stamps("rgb", "thermal"))
    assert e.value.code == "stamp_missing"


# ------------------------------------------------------------ girdi hatalari (deterministik)
@pytest.mark.parametrize("kw,code", [
    ({"rgb": np.zeros((240, 320, 3), np.float32)}, "rgb_dtype"),
    ({"rgb": np.zeros((320, 240, 3), np.uint8)}, "rgb_shape"),
    ({"thermal": np.zeros((240, 320), np.float32)}, "thermal_dtype"),
    ({"thermal": np.full((240, 320), 293, np.uint16)}, "thermal_unit"),          # Kelvin verilmis
    ({"depth": np.full((240, 320), 3000.0, np.float32)}, "depth_unit"),          # mm verilmis
    ({"depth": np.zeros((240, 320), np.uint16)}, "depth_dtype"),
    ({"depth": [[0.0]]}, "depth_type"),
])
def test_input_errors(rt, kw, code):
    base = {"rgb": np.zeros((240, 320, 3), np.uint8), "thermal": np.full((240, 320), 29315, np.uint16),
            "depth": np.ones((240, 320), np.float32)}
    base.update(kw)
    with pytest.raises(InputError) as e:
        rt.infer("ground", S, sensor_stamps_ns=stamps("rgb", "thermal", "depth"), **base)
    assert e.value.code == code


@pytest.mark.parametrize("src,stamp,code", [("sky", S, "source_not_loaded"), ("ground", -1, "bad_stamp"),
                                            ("ground", 1.5, "bad_stamp")])
def test_bad_source_or_stamp(rt, src, stamp, code):
    with pytest.raises(InputError) as e:
        rt.infer(src, stamp, None, None, None, {})
    assert e.value.code == code


def test_model_hash_mismatch_refused():
    cfg = json.loads(CFG.read_text())
    cfg["ground"]["model"]["sha256"] = "0" * 64
    cfg["ground"]["model"]["path"] = str((CFG.parent / cfg["ground"]["model"]["path"]).resolve())
    with pytest.raises(pr.ModelIntegrityError):
        PerceptionRuntime(cfg, sources=("ground",))


def test_json_never_contains_nan():
    with pytest.raises(ValueError):
        to_json({"x": float("nan")})
    assert pr._num(float("nan")) is None and pr._num(float("inf")) is None


# ------------------------------------------------------------ cv2'siz yeniden yazilan parcalarin esdegerligi
def test_ellipse_kernel_matches_cv2():
    cv2 = pytest.importorskip("cv2")
    for n in (3, 5, 7, 9, 11, 15):
        assert np.array_equal(pr.cv_ellipse_kernel(n), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)) > 0)
