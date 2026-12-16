"""V2 testleri: profiller, compatibility (fusion_v3) kaniti, kara termal hipotez kanali, NumPy yedegi.

Calistirma: python -m pytest -q tests
SciPy kurulu degilse SciPy karsilastirma testleri atlanir (importorskip); diger testler NumPy yedegiyle calisir.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

PKG = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PKG))
import npcompat  # noqa: E402
import perception_runtime as pr  # noqa: E402
from perception_runtime import InputError, PerceptionRuntime, to_json  # noqa: E402

CFG = PKG / "config.json"
DATA = Path(__file__).resolve().parent / "data"
S = 7_000_000_000
ST3 = {"rgb": S, "thermal": S, "depth": S}

_spec = importlib.util.spec_from_file_location("fusion_v3_esra", PKG / "tools/reference/fusion_v3_esra.py")
esra = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(esra)


@pytest.fixture(scope="module")
def rt():
    return PerceptionRuntime(CFG)


def _frame(kind):
    root = DATA / kind
    p = next((root / "images").glob("*.png"))
    return (pr.load_rgb_png(p), pr.load_thermal_png_centikelvin(root / "thermal" / p.name),
            pr.load_depth_png_mm_as_m(root / "depth" / p.name))


def _bare(profile="compatibility", source="ground"):
    r = PerceptionRuntime.__new__(PerceptionRuntime)
    r.cfg = json.loads(CFG.read_text())
    r.profile_cfg = {p: {s: pr._merge(r.cfg[s], r.cfg["profiles"][p].get(s, {})) for s in pr.SOURCES}
                     for p in r.cfg["profiles"]}
    return r, r.profile_cfg[profile][source]


def _scene():
    """240x320: 20x20 sicak blok (305 K), arka plan 293 K, derinlik 5 m."""
    t = np.full((240, 320), 29315, np.uint16)
    t[100:120, 100:120] = 30500
    d = np.full((240, 320), 5.0, np.float32)
    return t, d


BOX = {"xyxy": [95.0, 95.0, 125.0, 125.0], "confidence": 0.9}


def _no_flags(out):
    to_json(out)
    assert out["motion_authorized"] is False and out["registration_validated"] is False
    for h in out["thermal_hypotheses"] or []:
        assert h["semantic_confirmed"] is False and h["motion_authorized"] is False
        assert h["localization_ready"] is False and h["localization_validated"] is False
        assert h["registration_validated"] is False
        assert h["position_world_m"] is None and h["position_map_m"] is None


# ------------------------------------------------------------ profiller
def test_default_profile_is_validation_and_unchanged(rt):
    rgb, th, d = _frame("ground")
    out = rt.infer("ground", S, rgb, th, d, ST3)
    _no_flags(out)
    assert out["profile"] == "validation"
    assert out["thresholds"] == {"conf": 0.50, "nms_iou": 0.30, "fusion": "validation_v1"}
    assert rt.cfg["ground"]["rgb"]["nms_iou"] == 0.30             # profil farki kaynak ayarini degistirmez


def test_compatibility_profile_thresholds(rt):
    rgb, th, d = _frame("ground")
    out = rt.infer("ground", S, rgb, th, d, ST3, profile="compatibility")
    _no_flags(out)
    assert out["thresholds"] == {"conf": 0.50, "nms_iou": 0.45, "fusion": "legacy_fusion_v3"}
    lc = rt.profile_cfg["compatibility"]["ground"]["legacy_fusion_v3"]
    assert lc["warm_ck"] == [30000, 31800] and lc["min_warm_pixels"] == 12 and lc["min_warm_box_fraction"] == 0.03
    for c in out["candidates"]:
        assert c["evidence"]["depth_evidence"]["method"] == "legacy_fusion_v3"


def test_bad_profile_is_error(rt):
    with pytest.raises(InputError) as e:
        rt.infer("ground", S, None, None, None, {}, profile="fast")
    assert e.value.code == "bad_profile"


def test_aerial_same_in_both_profiles(rt):
    rgb, th, d = _frame("aerial")
    a = rt.infer("aerial", S, rgb, th, d, ST3)
    b = rt.infer("aerial", S, rgb, th, d, ST3, profile="compatibility")
    assert a["candidates"] == b["candidates"] and a["thresholds"] == b["thresholds"]
    assert a["thermal_hypotheses"] is None and a["thermal_hypothesis_status"] == "not_applicable_aerial"


# ------------------------------------------------------------ compatibility: derinlik adayi silmez
def _compat(t, d, boxes=(BOX,)):
    r, cfg = _bare()
    D = None
    if d is not None:
        D = d.astype(np.float32, copy=True)
        D[~np.isfinite(D) | (D <= 0)] = np.nan
    return r._ground_compat(list(boxes), t, D, cfg)


def test_compat_continuous_depth_ready():
    t, d = _scene()
    c = _compat(t, d)[0]
    assert c["status"] == "RGB_THERMAL_CANDIDATE" and c["thermal_support"] is True
    assert c["evidence"]["depth_evidence"]["status"] == "RGB_THERMAL_DEPTH_CANDIDATE"
    assert c["depth_valid"] is True and c["localization_ready"] is True


def test_compat_insufficient_depth_keeps_rgb_thermal_candidate():
    t, d = _scene()
    d[100:120, 100:120] = np.nan
    c = _compat(t, d)[0]
    assert c["status"] == "RGB_THERMAL_CANDIDATE" and c["thermal_support"] is True     # aday korunur
    assert c["evidence"]["depth_evidence"]["status"] == "INSUFFICIENT_DEPTH"
    assert c["depth_valid"] is False and c["localization_ready"] is False
    assert "insufficient_depth" in c["reasons"]


def test_compat_local_discontinuity_keeps_rgb_thermal_candidate():
    t, d = _scene()
    d[100:120, 100:120] = np.where(np.indices((20, 20)).sum(0) % 2 == 0, 4.0, 9.0)   # dama tahtasi derinlik
    c = _compat(t, d)[0]
    assert c["status"] == "RGB_THERMAL_CANDIDATE"
    assert c["evidence"]["depth_evidence"]["status"] == "LOCAL_DEPTH_DISCONTINUITY"
    assert c["depth_valid"] is True and c["localization_ready"] is False
    assert "local_depth_discontinuity" in c["reasons"]


def test_compat_no_warm_support_is_rgb_only():
    t, d = _scene()
    t[:] = 29315
    c = _compat(t, d)[0]
    assert c["status"] == "RGB_ONLY_CANDIDATE" and c["thermal_support"] is False
    assert c["evidence"]["depth_evidence"]["status"] == "NO_WARM_SUPPORT" and c["localization_ready"] is False


def test_compat_missing_thermal_and_depth():
    t, d = _scene()
    c = _compat(None, d)[0]
    assert c["status"] == "RGB_CANDIDATE_THERMAL_UNAVAILABLE" and c["thermal_support"] is None
    c = _compat(t, None)[0]
    assert c["status"] == "RGB_THERMAL_CANDIDATE" and c["localization_ready"] is False
    assert c["depth_valid"] is None and "depth_unavailable" in c["reasons"]


@pytest.mark.parametrize("variant", ["ok", "nan", "checker", "cold", "few_warm", "edge"])
def test_compat_matches_fusion_v3_reference(variant):
    t, d = _scene()
    boxes = [BOX, {"xyxy": [0.0, 0.0, 30.5, 40.2], "confidence": 0.6}]
    if variant == "nan":
        d[100:120, 100:112] = np.nan
    elif variant == "checker":
        d[100:120, 100:120] = np.where(np.indices((20, 20)).sum(0) % 2 == 0, 4.0, 9.0)
    elif variant == "cold":
        t[:] = 29315
    elif variant == "few_warm":
        t[:] = 29315
        t[110:113, 110:113] = 30500
    elif variant == "edge":
        boxes = [{"xyxy": [300.2, 220.7, 320.0, 240.0], "confidence": 0.7}]
        t[225:240, 305:320] = 30500
    ref = esra.evidence_v3(d, t, boxes)["candidates"]
    got = _compat(t, d, boxes)
    assert len(ref) == len(got)
    for r, c in zip(ref, got):
        dep = c["evidence"]["depth_evidence"]
        assert dep["status"] == r["status"]
        for k in ("warm_pixels_in_box", "warm_box_fraction", "valid_warm_depth_fraction", "depth_median_m",
                  "depth_spread_m", "global_spread_flag", "neighbor_pairs", "local_continuity", "local_pixel_coverage"):
            rv = r.get(k)
            assert dep.get(k) == (round(rv, 4) if isinstance(rv, float) else rv), k


# ------------------------------------------------------------ kara termal hipotez kanali
def test_hypothesis_without_rgb_box(rt):
    t, d = _scene()
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    _no_flags(out)
    assert out["candidate_count"] == 0                        # RGB yok -> aday yok
    assert out["thermal_hypothesis_count"] == 1
    h = out["thermal_hypotheses"][0]
    assert h["status"] == "THERMAL_DEPTH_HYPOTHESIS" and h["rgb_support"] is False
    assert h["warm_pixels"] == 400 and h["valid_depth_pixels"] == 400 and h["depth_median_m"] == 5.0
    assert h["bbox_uv"] == [100, 100, 119, 119]


def test_hypothesis_not_mixed_into_candidates(rt):
    rgb, th, d = _frame("ground")
    for p in pr.PROFILES:
        out = rt.infer("ground", S, rgb, th, d, ST3, profile=p)
        _no_flags(out)
        assert all(c["status"] != "THERMAL_DEPTH_HYPOTHESIS" for c in out["candidates"])
        assert all(c["candidate_id"].startswith("ground_") and "_h" not in c["candidate_id"] for c in out["candidates"])


def test_hypothesis_same_in_both_profiles(rt):
    rgb, th, d = _frame("ground")
    a = rt.infer("ground", S, rgb, th, d, ST3)
    b = rt.infer("ground", S, rgb, th, d, ST3, profile="compatibility")
    assert a["thermal_hypotheses"] == b["thermal_hypotheses"]


def test_hypothesis_insufficient_depth_is_diagnostic_only(rt):
    t, d = _scene()
    d[100:120, 100:111] = np.nan                               # gecerli oran 9/20 < %50
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    h = out["thermal_hypotheses"][0]
    assert out["thermal_hypothesis_count"] == 0
    assert h["status"] == "THERMAL_REGION_INSUFFICIENT_DEPTH" and h["depth_median_m"] is None
    assert "valid_depth_ratio_below_minimum" in h["reasons"]


def test_hypothesis_small_region_below_12_valid_pixels(rt):
    t, d = _scene()
    t[:] = 29315
    t[50:53, 50:53] = 30500                                    # 9 piksel
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    assert out["thermal_hypothesis_count"] == 0
    assert out["thermal_hypotheses"][0]["reasons"][0] == "valid_depth_pixels_below_minimum"


def test_hypothesis_depth_range_0_1_to_30_m(rt):
    t, d = _scene()
    d[100:120, 100:120] = 45.0                                 # kara araligi disinda (havadaki 60 m sinir kullanilmaz)
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    assert out["thermal_hypothesis_count"] == 0


def test_hypothesis_temperature_band_inclusive_300_318K(rt):
    t, d = _scene()
    t[100:120, 100:110] = 30000
    t[100:120, 110:120] = 31800
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    assert out["thermal_hypotheses"][0]["warm_pixels"] == 400
    t[100:120, 100:120] = 31801                                # 318.01 K: bant disi
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    assert out["thermal_hypotheses"] == []


def test_hypothesis_8_connectivity(rt):
    t = np.full((240, 320), 29315, np.uint16)
    d = np.full((240, 320), 5.0, np.float32)
    for k in range(16):                                        # yalnizca kosegen komsu: 8-bagli tek bolge
        t[50 + k, 50 + k] = 30500
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S})
    assert len(out["thermal_hypotheses"]) == 1 and out["thermal_hypotheses"][0]["warm_pixels"] == 16


def test_hypothesis_missing_depth_and_stamp_mismatch(rt):
    t, d = _scene()
    out = rt.infer("ground", S, None, t, None, {"thermal": S})
    assert out["thermal_hypothesis_status"] == "depth_unavailable" and out["thermal_hypothesis_count"] == 0
    assert out["thermal_hypotheses"][0]["reasons"][0] == "depth_unavailable"
    out = rt.infer("ground", S, None, t, d, {"thermal": S, "depth": S + 1})
    assert out["sensor_status"]["depth"] == "stamp_mismatch" and out["thermal_hypothesis_count"] == 0
    out = rt.infer("ground", S, None, t, d, {"thermal": S + 1, "depth": S})
    assert out["thermal_hypothesis_status"] == "thermal_unavailable" and out["thermal_hypotheses"] == []
    out = rt.infer("ground", S, None, None, d, {"depth": S})
    assert out["thermal_hypothesis_status"] == "thermal_unavailable"


def test_hypothesis_invalid_depth(rt):
    t, d = _scene()
    out = rt.infer("ground", S, None, t, np.full_like(d, np.nan), {"thermal": S, "depth": S})
    assert out["sensor_status"]["depth"] == "invalid" and out["thermal_hypothesis_count"] == 0


# ------------------------------------------------------------ NumPy yedegi == SciPy
def test_npcompat_label_find_objects_dilation_match_scipy():
    nd = pytest.importorskip("scipy.ndimage")
    rng = np.random.default_rng(0)
    for p in (0.02, 0.1, 0.4):
        m = rng.random((97, 131)) < p
        l1, n1 = nd.label(m, structure=np.ones((3, 3), bool))
        l2, n2 = npcompat.label8(m)
        assert n1 == n2 and np.array_equal(l1, l2)
        assert nd.find_objects(l1) == npcompat.find_objects(l2, n2)
        for s in (pr.cv_ellipse_kernel(9), np.ones((15, 15), bool), np.ones((7, 7), bool)):
            assert np.array_equal(nd.binary_dilation(m, structure=s), npcompat.binary_dilation(m, s))
    assert npcompat.label8(np.zeros((5, 5), bool))[1] == 0 and npcompat.find_objects(np.zeros((5, 5), int)) == []


def test_npcompat_linear_sum_assignment_matches_scipy():
    opt = pytest.importorskip("scipy.optimize")
    rng = np.random.default_rng(1)
    for _ in range(300):
        n, m = rng.integers(1, 9, size=2)
        c = rng.random((n, m)) * 20
        c[rng.random((n, m)) < 0.4] = pr._BIG                  # kapi disi
        r1, k1 = opt.linear_sum_assignment(c)
        r2, k2 = npcompat.linear_sum_assignment(c)
        assert np.isclose(c[r1, k1].sum(), c[r2, k2].sum())
        assert np.array_equal(r1, r2) and np.array_equal(k1, k2)
    assert len(npcompat.linear_sum_assignment(np.zeros((0, 3)))[0]) == 0


def test_numpy_backend_end_to_end_equal(rt, monkeypatch):
    pytest.importorskip("scipy")
    outs = {}
    for b in ("scipy", "numpy"):
        monkeypatch.setattr(pr, "BACKEND", b)
        rows = []
        for src in ("ground", "aerial"):
            rgb, th, d = _frame(src)
            for p in pr.PROFILES:
                o = rt.infer(src, S, rgb, th, d, ST3, profile=p)
                rows.append({k: v for k, v in o.items() if k not in ("latency_ms", "array_backend")})
        outs[b] = rows
    assert outs["scipy"] == outs["numpy"]
