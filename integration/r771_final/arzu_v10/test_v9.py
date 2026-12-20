"""V9 birim testleri (Gazebo/ROS gerekmez): World->Map dogrulamasi, hava taramasi, R18 gorevi, varis dogrulamasi,
kimlik yonetimi, web paneli, JSON arayuzu.
  python -m pytest test_v9.py -q
"""
import json
import math
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

import observation_advisor as adv
import vla_interface as vi
import web_panel as wp
from aerial_survey import AerialSurvey
from arrival_verifier import ArrivalVerifier
from map_frame import WorldMapConsistency, WorldMapTransform, validate_registration
from r18_task import R18TaskBuilder, validate_task
from target_manager import TargetManager, Victim
from test_v8 import NS, feed, gtarget

HERE = Path(__file__).resolve().parent
ESRA_REG = HERE / "reports/esra_ornek/registration_r19_3.json"
SAHRA_R18 = [Path.home() / "rescue_ugv/sahra_r18/r18_nav",
             Path("/mnt/c/Users/arzun/OneDrive/Masaüstü/RESCUE_VLA_Proje/sahra_r18/r18_nav_kaynak/r18_nav")]


def reg(validated=True, xy=(-12.77, -1.19), yaw=0.0, p90=0.05, **kw):
    d = {"world_from_map": {"xy_m": list(xy), "yaw_deg": yaw}, "registration_validated": validated,
         "p90_nn_error_m": p90, "source": "test"}
    d.update(kw)
    return d


def wm_from(r):
    w = WorldMapTransform()
    w.set_from_registration(r)
    return w


# ====================================================================== madde 2: World -> Map
def test_registration_validation_esra_real_file_is_not_validated():
    v = validate_registration(ESRA_REG)
    assert v["status"] == "NOT_VALIDATED" and "registration_validated_false" in v["reasons"]
    w = wm_from(ESRA_REG)
    assert w.available and not w.validated and w.info()["validation_status"] == "NOT_VALIDATED"
    assert abs(w.sigma_xy - 0.07326707532180494) < 1e-9          # p90 hatasi konum sigmasi


def test_registration_validation_statuses():
    assert validate_registration(reg())["status"] == "VALIDATED"
    assert validate_registration({"x": 1})["status"] == "INVALID"
    assert validate_registration(reg(xy=(float("nan"), 0)))["status"] == "INVALID"
    assert validate_registration(reg(p90=-1))["status"] == "INVALID"
    assert validate_registration(reg(ground_truth_used=True))["status"] == "INVALID"
    assert validate_registration("/yok/boyle/dosya.json")["status"] == "INVALID"
    with pytest.raises(ValueError):
        WorldMapTransform().set_from_registration(reg(yaw=None))


def test_world_to_map_covariance_matches_monte_carlo():
    """Analitik kovaryans (konum sigma^2 + yaw sigma^2 r^2) Monte Carlo ile ayni mertebede olmali (yaklasik, kucuk aci)."""
    w = wm_from(reg(p90=0.10, yaw=20.0))
    w.sigma_yaw = math.radians(2.0)
    p_world = w.map_to_world(np.array([6.0, -3.0]))
    C_in = np.diag([0.04, 0.09])
    _, C = w.world_to_map(p_world, C_in)
    rng = np.random.default_rng(0)
    pts = []
    for _ in range(40000):
        t = w.t + rng.normal(0, w.sigma_xy, 2)
        yaw = w.yaw + rng.normal(0, w.sigma_yaw)
        q = p_world + rng.multivariate_normal([0, 0], C_in)
        c, s = math.cos(-yaw), math.sin(-yaw)
        d = q - t
        pts.append([c * d[0] - s * d[1], s * d[0] + c * d[1]])
    Cmc = np.cov(np.array(pts).T)
    # analitik model izotrop ve temkinli: her yonde MC varyansindan kucuk olmamali, 2 kattan buyuk olmamali
    ev_a, ev_m = np.linalg.eigvalsh(C), np.linalg.eigvalsh(Cmc)
    assert ev_a.max() >= 0.9 * ev_m.max() and np.trace(C) <= 2.0 * np.trace(Cmc)


def test_runtime_consistency_detects_wrong_transform():
    rng = np.random.default_rng(1)
    truth = [np.array([2.0, 3.0]), np.array([-4.0, 6.0]), np.array([5.0, -2.0])]
    Ca, Cg = np.eye(2) * 0.04, np.eye(2) * 0.01
    ok, bad = WorldMapConsistency(), WorldMapConsistency()
    for i, p in enumerate(truth):
        ok.add(f"V{i}", p + rng.normal(0, 0.15, 2), Ca, p + rng.normal(0, 0.05, 2), Cg)
        bad.add(f"V{i}", p + np.array([0.9, -0.6]), Ca, p, Cg)          # 1.08 m sistematik kayma
    assert ok.summary()["status"] == "CONSISTENT"
    s = bad.summary()
    assert s["status"] == "INCONSISTENT" and s["systematic_offset_suspected"] is True
    assert WorldMapConsistency().summary()["status"] == "INSUFFICIENT_DATA"


# ====================================================================== madde 1: hava taramasi
def test_survey_plan_covers_whole_area():
    s = AerialSurvey((-14, -14, 14, 14), 15.0, 554.2562584220407, 640, 640, side_overlap=0.5)
    wps = s.plan_waypoints()
    for k, (x, y, z) in enumerate(wps):
        s.add_frame(k * NS, (x, y), z)
    c = s.coverage()
    assert c["covered_fraction"] == 1.0 and c["uncovered_cells"] == 0
    assert abs(c["footprint_m"][0] - 15.0 * 640 / 554.2562584220407) < 0.01
    s2 = AerialSurvey((-14, -14, 14, 14), 15.0, 554.2562584220407, 640, 640)
    s2.add_frame(0, (0, 0), 15.0)
    assert 0 < s2.coverage()["covered_fraction"] < 1.0          # tek kare tum alani kapsamaz -> raporlanir


def _aerial_victim(mgr, vid, pts, C, t0=10, rgbth=True):
    v = Victim(vid, t0 * NS)
    for k, p in enumerate(pts):
        v.aerial_hist.append(((t0 + k) * NS, np.asarray(p, float), np.asarray(C, float), 0.8, rgbth, f"A{vid}"))
    v.aerial_keys.add(f"A{vid}")
    mgr.victims.append(v)
    return v


def test_survey_finalize_position_and_uncertainty_not_shrunk():
    w = wm_from(reg())
    mgr = TargetManager(world_map=w)
    C1 = np.eye(2) * 0.25                                       # tek gozlem sigma 0.5 m
    v = _aerial_victim(mgr, "V001", [(1.0, 2.0), (1.1, 2.1), (0.9, 1.9), (1.05, 2.0)], C1)
    _aerial_victim(mgr, "V002", [(5.0, 5.0)], C1)
    s = AerialSurvey((-14, -14, 14, 14), 15.0, 554.2562584220407, 640)
    rep = s.finalize(mgr, 20 * NS)
    r1 = {r["victim_id"]: r for r in rep["victims"]}
    assert r1["V001"]["status"] == "AERIAL_CONFIRMED" and r1["V002"]["status"] == "AERIAL_SINGLE_OBSERVATION"
    assert np.allclose(r1["V001"]["map_xy"], [1.025, 2.0], atol=1e-6)
    assert r1["V001"]["sigma_h_m"] >= 0.5                       # 4 gozlem belirsizligi kucultmez
    assert v.survey is r1["V001"] and np.allclose(v.pos["aerial"][0], [1.025, 2.0])
    assert rep["confirmed_victims"] == ["V001"] and rep["motion_authorized"] is False


# ====================================================================== madde 3: R18 gorevi
def _sahra_validate():
    for p in SAHRA_R18:
        if (p / "r18_executor.py").exists():
            sys.path.insert(0, str(p))
            try:
                import r18_executor
                return r18_executor.validate_task
            finally:
                sys.path.remove(str(p))
    return None


def _surveyed(validated=True, sigma_obs=0.3, n=3):
    mgr = TargetManager(world_map=wm_from(reg(validated=validated)))
    _aerial_victim(mgr, "V001", [(1.0 + 0.01 * k, 2.0) for k in range(n)], np.eye(2) * sigma_obs ** 2)
    AerialSurvey((-14, -14, 14, 14), 15.0, 554.2562584220407, 640).finalize(mgr, 20 * NS)
    return mgr


def test_r18_task_format_and_sahra_validator():
    mgr = _surveyed()
    b = R18TaskBuilder("demo1")
    tasks, cands = b.build_all(mgr, 21 * NS)
    assert len(tasks) == 1 and cands[0]["sendable"]
    t = tasks[0]
    assert list(t) == ["task_id", "target_id", "target_xy_map", "target_uncertainty", "observation_range",
                       "deadline", "map_stamp", "session_id"]
    assert t["target_id"] == "V001" and "/" not in t["task_id"] and t["observation_range"] == 2.175
    assert validate_task(t) is None
    sv = _sahra_validate()
    if sv is not None:
        assert sv(t) is None                                     # Sahra'nin kendi dogrulayicisi
    assert t["target_uncertainty"] >= mgr.victims[0].survey["sigma_h_m"]     # yukari yuvarlama
    json.dumps(t, allow_nan=False)
    t2, _ = b.candidate(mgr.victims[0], mgr.world_map, 22 * NS)
    assert t2["task_id"] != t["task_id"]                         # benzersiz gorev kimligi


def test_r18_task_refused_unvalidated_map_large_sigma_single_obs():
    _, c = R18TaskBuilder("s").build_all(_surveyed(validated=False), 1)
    assert not c[0]["sendable"] and "WORLD_MAP_NOT_VALIDATED" in c[0]["reasons"]
    t, c = R18TaskBuilder("s", require_validated_world_map=False).build_all(_surveyed(validated=False), 1)
    assert t and "WORLD_MAP_NOT_VALIDATED_ACCEPTED_BY_TASK_MANAGER" in c[0]["warnings"]
    _, c = R18TaskBuilder("s").build_all(_surveyed(sigma_obs=1.5), 1)
    assert not c[0]["sendable"] and "TARGET_UNCERTAINTY_ABOVE_R18_LIMIT" in c[0]["reasons"] and c[0]["task"] is None
    _, c = R18TaskBuilder("s").build_all(_surveyed(n=1), 1)
    assert "AERIAL_NOT_CONFIRMED" in c[0]["reasons"]
    with pytest.raises(ValueError):
        R18TaskBuilder("a/b")


# ====================================================================== madde 4: varis dogrulamasi
def _arrival_setup():
    mgr = _surveyed()                                            # V001 hava konumu ~ (1.01, 2.0)
    t = 100 * NS
    for k in range(4):                                           # yaklasma: kara dogrulamasi olusur
        feed(mgr, t + k * NS // 2, [gtarget("T0001", (1.05, 2.02), confirmed=True)], k)
    return mgr, t + 3 * NS // 2


def test_arrival_same_victim_verified():
    mgr, t = _arrival_setup()
    r = ArrivalVerifier(mgr).verify("V001", t)
    assert r["status"] == "SAME_VICTIM_VERIFIED", r
    assert all(r["checks"].values()) and r["window"]["sensors"] == ["depth", "rgb", "thermal"]
    assert r["ground_track_ids"] == ["T0001"] and r["motion_authorized"] is False


def test_arrival_historical_only_is_not_current():
    mgr, t = _arrival_setup()
    r = ArrivalVerifier(mgr).verify("V001", t + 10 * NS)        # 10 s sonra: gecmis var, guncel yok
    assert r["status"] in ("NOT_OBSERVED_BY_GROUND", "NOT_CURRENTLY_CONFIRMED")
    assert r["status"] != "SAME_VICTIM_VERIFIED" and r["checks"]["CURRENT_GROUND_CONFIRMATION"] is False


def test_arrival_aerial_observations_do_not_count():
    mgr = _surveyed()
    v = mgr.victims[0]
    v.hist_confirmed = True
    for k in range(4):
        v.obs.append((100 * NS + k, f"a{k}", {}, True, "aerial", ("rgb", "thermal", "depth")))
    r = ArrivalVerifier(mgr).verify("V001", 100 * NS + 5)
    assert r["status"] == "NOT_OBSERVED_BY_GROUND"


def test_arrival_missing_depth_and_wrong_position_and_ambiguous():
    mgr = _surveyed()
    t = 100 * NS
    nod = gtarget("T0001", (1.05, 2.02), confirmed=True)
    nod["image"]["sensors"] = ["rgb", "thermal"]
    for k in range(4):
        feed(mgr, t + k * NS // 2, [dict(nod)], k)
    assert ArrivalVerifier(mgr).verify("V001", t + 3 * NS // 2)["status"] == "MODALITY_MISSING"

    mgr = _surveyed()
    v = mgr.victims[0]
    for k in range(4):                                           # kara izi baska yerde, ama V001'e bagli (zorla)
        v.ground_keys.add("T0009")
        feed(mgr, t + k * NS // 2, [gtarget("T0009", (1.95, 2.0), confirmed=True)], k)
    r = ArrivalVerifier(mgr).verify("V001", t + 3 * NS // 2)
    assert r["status"] == "POSITION_INCONSISTENT" and not r["checks"]["SAME_VICTIM"]

    mgr, tt = _arrival_setup()
    other = Victim("V050", tt)
    other.pos["ground"] = (np.array([1.2, 2.3]), np.eye(2) * 0.01, tt)
    other.obs.append((tt, "z", {}, True, "ground", ("rgb", "thermal", "depth")))
    mgr.victims.append(other)
    assert ArrivalVerifier(mgr).verify("V001", tt)["status"] == "AMBIGUOUS"


# ====================================================================== madde 5: kimlik yonetimi
def test_secondary_track_within_1m_is_same_victim_and_listed():
    """Sahra R18 A2: T0001 dogrulanmis, ayni kazazedenin 0.9 m uzagindaki ikinci iz T0002. V9'da ikisi ayni V-kimligi."""
    mgr = TargetManager()
    t = 100 * NS
    feed(mgr, t, [gtarget("T0001", (5.0, 1.0), confirmed=True)], 1)
    snap = feed(mgr, t + NS // 2, [gtarget("T0001", (5.0, 1.0), confirmed=True), gtarget("T0002", (5.9, 1.0))], 2)
    assert len(snap) == 1 and snap[0]["victim"].id == "V001"
    v = mgr.victims[0]
    assert v.ground_track_ids == ["T0001", "T0002"] and "T0002" in v.secondary_tracks
    assert v.secondary_tracks["T0002"]["max_dist_m"] == pytest.approx(0.9, abs=1e-6)
    env = vi.build_envelope(mgr, snap, t + NS // 2, "ground", {"flags": []}, {}, None)
    assert env["targets"][0]["identity"]["ground_track_ids"] == ["T0001", "T0002"]


def test_two_victims_seen_together_beyond_1m_never_merge():
    mgr = TargetManager()
    t = 100 * NS
    for k in range(3):
        snap = feed(mgr, t + k * NS // 2, [gtarget("T0001", (5.0, 1.0), confirmed=True),
                                           gtarget("T0002", (5.0, 2.3), confirmed=True)], k)
    assert len(snap) == 2 and frozenset(("V001", "V002")) in mgr.cannot_link


def test_aerial_relinks_expired_ground_only_victim_same_gate():
    """D2 canli kosusu (ilk deneme): kara robotu kazazedeyi uzaktan gordu (V001), izi bitti; hava taramasi ayni kisiyi
    0.37 m icinde gordu ve yeni kimlik (V004) acildi. V9: kara izi yasamayan yalniz-kara kazazedesi ayni kapida
    (d2 <= 5.991, <= 1.0 m) hava gozlemine baglanir. 1.0 m'den uzaktaki ya da izi aktif olan baglanmaz."""
    wm = WorldMapTransform()
    wm.set_world_from_map([0.0, 0.0], 0.0, validated=True, source="test", sigma_xy_m=0.05)
    m = TargetManager(world_map=wm)
    feed(m, 100 * NS, [gtarget("T1", (10.0, 5.0))], 1)
    g = {"process": True, "independent": True, "content_hash": "ha", "sensor_hashes": {}}

    def cand(cid, xy):
        return {"candidate_id": f"a{cid}", "confidence": 0.9, "thermal_support": True,
                "cascade": {"consumable": True, "cache_id": cid},
                "position_map_m": {"frame_id": "map", "xyz_m": [xy[0], xy[1], 0.2],
                                   "covariance_m2": [[0.04, 0, 0], [0, 0.04, 0], [0, 0, 0.02]]}}
    # kara izi T1 hala aktif (gts icinde): eslestiriciye birakilir, konum aramasi ona baglamaz
    live = [gtarget("T1", (10.0, 5.0))]
    m.update_aerial({"stamp_ns": 101 * NS, "candidates": [cand(7, (13.0, 5.0))]}, g, live, 101 * NS)
    assert len(m.victims) == 2                                   # 3 m uzak: yeni kimlik
    # iz bitti (gts bos): 0.37 m icindeki hava gozlemi ayni kimlik
    m.update_aerial({"stamp_ns": 200 * NS, "candidates": [cand(9, (10.3, 5.2))]}, g, [], 200 * NS)
    assert len(m.victims) == 2 and "A9" in m.victims[0].aerial_keys and m.victims[0].id == "V001"
    # 1.0 m disi: baglanmaz
    m.update_aerial({"stamp_ns": 201 * NS, "candidates": [cand(11, (10.0, 6.3))]}, g, [], 201 * NS)
    assert len(m.victims) == 3


def test_ground_only_victim_merges_into_single_aerial_survey_record():
    """D2 canli kosusu: kara izi gecerli map konumu olmadan acildi (yeni V005), sonra hava kaydi V003'un 0.22 m
    yaninda goruldu. V9: tek hava kaydinin kapisinda -> birlesir, eski (hava) kimlik kalir. Iki hava kaydi kapidaysa
    birlestirilmez (GROUND_AERIAL_LINK_AMBIGUOUS)."""
    wm = WorldMapTransform()
    wm.set_world_from_map([0.0, 0.0], 0.0, validated=True, source="test", sigma_xy_m=0.05)
    g = {"process": True, "independent": True, "content_hash": "ha", "sensor_hashes": {}}

    def cand(cid, xy):
        return {"candidate_id": f"a{cid}", "confidence": 0.9, "thermal_support": True,
                "cascade": {"consumable": True, "cache_id": cid},
                "position_map_m": {"frame_id": "map", "xyz_m": [xy[0], xy[1], 0.2],
                                   "covariance_m2": [[0.36, 0, 0], [0, 0.36, 0], [0, 0, 0.02]]}}
    m = TargetManager(world_map=wm)
    m.update_aerial({"stamp_ns": 10 * NS, "candidates": [cand(1, (-6.77, 10.29))]}, g, [], 10 * NS)
    nomap = gtarget("T0003", (0, 0))
    nomap["position_map_m"] = None                         # ilk karede gecerli map konumu yok -> yeni kimlik
    feed(m, 100 * NS, [nomap], 1)
    assert [v.id for v in m.victims] == ["V001", "V002"]
    feed(m, 100 * NS + NS // 2, [gtarget("T0003", (-6.66, 10.09))], 2)
    assert [v.id for v in m.victims] == ["V001"]
    assert "T0003" in m.victims[0].ground_keys and "A1" in m.victims[0].aerial_keys
    assert any(e["event"] == "MERGED" and e["why"] == "ground_in_aerial_survey_gate" for e in m.events)
    # iki hava kaydi ayni kapida: birlestirme yok
    m2 = TargetManager(world_map=wm)
    m2.update_aerial({"stamp_ns": 10 * NS, "candidates": [cand(1, (0.0, 0.0)), cand(2, (0.0, 1.4))]}, g, [], 10 * NS)
    feed(m2, 100 * NS, [nomap], 1)
    feed(m2, 100 * NS + NS // 2, [gtarget("T0003", (0.0, 0.7))], 2)
    assert len(m2.victims) == 3
    assert any(e["event"] == "GROUND_AERIAL_LINK_AMBIGUOUS" for e in m2.events)


def test_new_ground_track_merges_into_surveyed_victim_with_old_ground_track():
    """D2 canli kosusu: V001 = once kara (T0001) + sonra hava taramasi. Gozlem noktasinda yeni kara izi T0006 map
    konumsuz acildi (V006). V9: V001 bu karede baska izle gorulmuyorsa T0006 ona baglanir. V001 ayni karede
    gorulseydi (iki iz) birlestirme yapilmazdi."""
    wm = WorldMapTransform()
    wm.set_world_from_map([0.0, 0.0], 0.0, validated=True, source="test", sigma_xy_m=0.05)
    g = {"process": True, "independent": True, "content_hash": "ha", "sensor_hashes": {}}
    cand = {"candidate_id": "a1", "confidence": 0.9, "thermal_support": True, "cascade": {"consumable": True, "cache_id": 1},
            "position_map_m": {"frame_id": "map", "xyz_m": [19.35, 5.03, 0.2],
                               "covariance_m2": [[0.36, 0, 0], [0, 0.36, 0], [0, 0, 0.02]]}}
    m = TargetManager(world_map=wm)
    feed(m, 10 * NS, [gtarget("T0001", (19.6, 5.2))], 1)
    m.update_aerial({"stamp_ns": 50 * NS, "candidates": [cand]}, g, [], 50 * NS)
    assert len(m.victims) == 1 and m.victims[0].aerial_keys == {"A1"}
    nomap = gtarget("T0006", (0, 0))
    nomap["position_map_m"] = None
    feed(m, 300 * NS, [nomap], 2)
    feed(m, 300 * NS + NS // 2, [gtarget("T0006", (19.34, 4.88))], 3)
    assert [v.id for v in m.victims] == ["V001"] and {"T0001", "T0006"} <= m.victims[0].ground_keys


def test_merge_with_observations_does_not_crash_v8_regression():
    a, b = Victim("V001", 1), Victim("V002", 2)
    a.obs.append((1, "h", {"rgb": "x"}, True, "ground", ("rgb",)))
    b.obs.append((2, "k", {"rgb": "y"}, True, "aerial", ("rgb",)))
    b.obs.append((1, "h", {"rgb": "x"}, True, "ground", ("rgb",)))
    a.merge_from(b)
    assert [o[0] for o in a.obs] == [1, 2]


# ====================================================================== madde 6: web paneli
def _png_ok(p):
    b = Path(p).read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    w, h = struct.unpack(">II", b[16:24])
    i = b.index(b"IDAT")
    n = struct.unpack(">I", b[i - 4:i])[0]
    raw = zlib.decompress(b[i + 4:i + 4 + n])
    assert len(raw) == h * (1 + 3 * w)
    return w, h


def test_temperature_stats_centikelvin_to_celsius():
    th = np.full((20, 20), 29315, np.uint16)                    # 20 C zemin
    th[5:10, 5:10] = 31015                                      # 37 C insan
    s = wp.temperature_stats(th, [4, 4, 12, 12])
    assert s["human_band_median_c"] == pytest.approx(37.0, abs=0.01) and s["bbox_max_c"] == pytest.approx(37.0, abs=0.01)
    assert s["human_band_pixels"] == 25


def test_panel_export_files_and_fields(tmp_path):
    mgr, t = _arrival_setup()
    v = mgr.victims[0]
    v.last_img["ground"] = {"stamp_ns": t, "bbox_uv": [10, 10, 30, 40], "track_id": "T0001", "sensors": ["rgb"]}
    th = np.full((60, 80), 29315, np.uint16)
    th[12:38, 12:28] = 30965
    assert wp.capture(v, "ground", t, np.zeros((60, 80, 3), np.uint8), th, np.ones((60, 80), np.float32))
    ver = ArrivalVerifier(mgr).verify("V001", t)
    snap = mgr.snapshot(t, advisor=adv.advise)
    env = vi.build_envelope(mgr, snap, t, "ground", {"flags": []}, {}, mgr.world_map)
    tasks, _ = R18TaskBuilder("p").build_all(mgr, t)
    res = wp.PanelExporter(tmp_path).export(mgr, env, None, [ver], tasks)
    r = json.loads((tmp_path / "result.json").read_text())
    x = r["victims"][0]
    assert x["victim_id"] == "V001" and x["arrival_verification"] == "SAME_VICTIM_VERIFIED"
    assert x["temperature"]["human_band_median_c"] == pytest.approx(36.5, abs=0.01)
    assert x["map_xy"] is not None and x["world_xy"] is not None and x["detection_confidence"] == 0.8
    assert r["motion_authorized"] is False and (tmp_path / "index.html").exists()
    for k in ("thermal", "rgb", "depth"):
        _png_ok(tmp_path / x["images"][k])
    assert env["targets"][0]["temperature"]["source"] == "ground"
    vi.to_json(env)


# ====================================================================== JSON arayuzu
def test_envelope_v9_fields_and_motion_false():
    mgr, t = _arrival_setup()
    env = vi.build_envelope(mgr, mgr.snapshot(t, advisor=adv.advise), t, "ground", {"flags": []}, {}, mgr.world_map)
    d = json.loads(vi.to_json(env))
    assert d["schema"] == "rescue_perception_v9" and d["motion_authorized"] is False
    tg = d["targets"][0]
    for k in vi.TARGET_FIELDS + ("identity", "aerial_survey", "confidence_score", "temperature"):
        assert k in tg
    assert tg["aerial_survey"]["status"] == "AERIAL_CONFIRMED" and tg["motion_authorized"] is False
    assert d["world_map"]["validation_status"] == "VALIDATED"
    assert all(o["sensors"] is not None for o in tg["observation_content_hashes"])


def test_panel_lists_only_confirmed_victims_and_separates_candidates():
    res = {"victims": [{"victim_id": "V001", "historical_confirmation": False, "aerial_survey": {"status": "AERIAL_CONFIRMED"}},
                       {"victim_id": "V002", "historical_confirmation": True, "aerial_survey": None},
                       {"victim_id": "V003", "historical_confirmation": False, "aerial_survey": None,
                        "temperature": {"human_band_median_c": 37.8}}], "victim_count": 3}
    r = wp.split_confirmed(res)
    assert [v["victim_id"] for v in r["victims"]] == ["V001", "V002"] and r["victim_count"] == 2
    assert [c["victim_id"] for c in r["unconfirmed_candidates"]] == ["V003"]
    assert wp.split_confirmed(r) == r                     # tekrar uygulanabilir
