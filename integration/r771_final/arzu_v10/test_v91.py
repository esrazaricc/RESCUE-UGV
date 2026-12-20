"""V9.1 birim testleri (Esra V9.1): yakin kisiler, ortak World->Map kaymasi, otomatik R18, canli panel."""
import json
import time
import urllib.request

import numpy as np

import web_panel as wp
from aerial_survey import AerialSurvey
from arrival_verifier import ArrivalVerifier
from map_frame import WorldMapConsistency, WorldMapTransform
from target_manager import TargetManager
from test_v8 import NS, feed, gtarget
from test_v9 import _aerial_victim, _arrival_setup, reg, wm_from

G = {"process": True, "independent": True, "content_hash": "ha", "sensor_hashes": {}}


def _cand(cid, xy, cov=0.36):
    return {"candidate_id": f"a{cid}", "confidence": 0.9, "thermal_support": True,
            "cascade": {"consumable": True, "cache_id": cid},
            "position_map_m": {"frame_id": "map", "xyz_m": [xy[0], xy[1], 0.2],
                               "covariance_m2": [[cov, 0, 0], [0, cov, 0], [0, 0, 0.02]]}}


def _wm():
    wm = WorldMapTransform()
    wm.set_world_from_map([0.0, 0.0], 0.0, validated=True, source="test", sigma_xy_m=0.05)
    return wm


# ---------------------------------------------------------------- madde 3: yakin kazazedeler
def test_two_aerial_detections_same_frame_one_identity_marks_multi_person():
    """W1 ID_09: govde merkezleri 0.9 m olan iki kisi ayni karede A1, A2 olarak goruldu, tek kimlige (V001) baglandi."""
    m = TargetManager(world_map=_wm())
    m.update_aerial({"stamp_ns": 10 * NS, "candidates": [_cand(1, (0.0, 0.0)), _cand(2, (0.0, 0.9))]}, G, [], 10 * NS)
    assert len(m.victims) == 1
    mp = m.victims[0].multi_person
    assert mp is not None and mp["aerial_keys"] == ["A1", "A2"] and mp["source"] == "aerial_same_frame"


def test_single_person_successive_frames_new_cache_id_is_not_multi_person():
    m = TargetManager(world_map=_wm())
    m.update_aerial({"stamp_ns": 10 * NS, "candidates": [_cand(1, (0.0, 0.0))]}, G, [], 10 * NS)
    m.update_aerial({"stamp_ns": 11 * NS, "candidates": [_cand(2, (0.05, 0.02))]}, dict(G, content_hash="hb"), [],
                    11 * NS)
    assert len(m.victims) == 1 and m.victims[0].multi_person is None


def test_two_people_far_apart_same_frame_are_separate_and_not_multi_person():
    m = TargetManager(world_map=_wm())
    m.update_aerial({"stamp_ns": 10 * NS, "candidates": [_cand(1, (0.0, 0.0)), _cand(2, (0.0, 1.4))]}, G, [], 10 * NS)
    assert len(m.victims) == 2 and all(v.multi_person is None for v in m.victims)


def test_arrival_not_verified_when_identity_has_multi_person_evidence():
    mgr, t = _arrival_setup()
    assert ArrivalVerifier(mgr).verify("V001", t)["status"] == "SAME_VICTIM_VERIFIED"
    mgr.victims[0].multi_person = {"stamp_ns": 10 * NS, "aerial_keys": ["A1", "A2"], "source": "aerial_same_frame"}
    r = ArrivalVerifier(mgr).verify("V001", t)
    assert r["status"] == "AMBIGUOUS" and "UNAMBIGUOUS" in r["reasons"]
    assert r["multi_person_evidence"]["aerial_keys"] == ["A1", "A2"] and r["motion_authorized"] is False


# ---------------------------------------------------------------- madde 4: ortak kayma
def _pairs(offset, rng, wm, truth, sa=0.55, sg=0.2, noise_a=0.12, noise_g=0.08, dyaw_deg=0.0):
    c = WorldMapConsistency(world_map=wm)
    a = np.radians(dyaw_deg)
    Rk = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    for i, p in enumerate(truth):
        p = np.asarray(p, float)
        _, Cm = wm.world_to_map(p, np.eye(2) * sa ** 2)          # canli sistemdeki gibi: olcum + donusum belirsizligi
        c.add(f"V{i}", Rk @ p + rng.normal(0, noise_a, 2) + np.asarray(offset), Cm, p + rng.normal(0, noise_g, 2),
              np.eye(2) * sg ** 2)
    return c.summary()


def test_common_offset_detects_deliberate_registration_shift_v9_kayik_case():
    """V9 D2 E2E_KAYIK: kayit +0.35 m / +1.5 derece kaydirildi; artiklar ~(-0.61,-0.17), (-0.94,-0.11). V9 monitoru
    CONSISTENT dedi. V9.1: ortak kayma testi OFFSET_SUSPECTED vermeli; mevcut 5.991 kapisi degismedi."""
    wm = WorldMapTransform()
    wm.set_world_from_map([0, 0], 0.0, validated=True, source="t", sigma_xy_m=0.05)
    c = WorldMapConsistency(world_map=wm)
    for vid, xy, e in (("V003", (14.0, 9.0), (-0.613, -0.174)), ("V002", (18.0, 6.0), (-0.939, -0.114))):
        _, Ca = wm.world_to_map(xy, np.eye(2) * 0.55 ** 2)
        c.add(vid, np.asarray(xy), Ca, np.asarray(xy) + np.asarray(e), np.eye(2) * 0.2 ** 2)
    s = c.summary()
    assert s["median_d2"] <= 5.991                        # kazazede basina test hala gecer (V9 davranisi)
    assert s["status"] == "OFFSET_SUSPECTED" and s["systematic_offset_suspected"] is True, s["common_offset"]
    assert s["common_offset"]["residuals_same_direction"] is True


def test_common_offset_no_false_alarm_on_correct_registration_monte_carlo():
    wm = WorldMapTransform()
    wm.set_world_from_map([0, 0], 0.0, validated=True, source="t", sigma_xy_m=0.05)
    rng = np.random.default_rng(7)
    truth = [(14.0, 9.0), (18.0, 6.0), (10.0, 15.0)]
    fa = sum(_pairs((0, 0), rng, wm, truth)["status"] != "CONSISTENT" for _ in range(400))
    assert fa / 400 <= 0.05, fa


def test_common_offset_detection_rate_for_v9_kayik_perturbation():
    """Ortak artik V9 E2E_KAYIK canli kosusunda olculen ortalama (-0.776, -0.144) m (0.35 m + 1.5 derece kayit
    kaymasinin o geometrideki etkisi). Beyan edilen kayit belirsizligi icinde kalan kucuk kaymalar (ornegin
    r ~ 17 m'de ~0.4 m; 1 derece varsayilan yaw belirsizligi ~0.3 m) isaretlenmez; raporda yazili."""
    wm = WorldMapTransform()
    wm.set_world_from_map([0, 0], 0.0, validated=True, source="t", sigma_xy_m=0.05)
    rng = np.random.default_rng(8)
    truth = [(14.0, 9.0), (18.0, 6.0), (10.0, 15.0)]
    hit = sum(_pairs((0.776, 0.144), rng, wm, truth)["status"] == "OFFSET_SUSPECTED" for _ in range(400))
    assert hit / 400 >= 0.3, hit                           # olculen ~%40 (V9 yontemi ~%4.5)
    hit1 = sum(_pairs((0.983, 0.182), rng, wm, truth)["status"] != "CONSISTENT" for _ in range(400))
    assert hit1 / 400 >= 0.95, hit1                        # 1.0 m: ~%99 (V9 ~%79)


def test_common_offset_requires_two_victims_and_world_map():
    c = WorldMapConsistency()                              # world_map yok: V9 davranisi, common_offset None
    c.add("V1", (1, 1), np.eye(2) * 0.3, (1.5, 1), np.eye(2) * 0.04)
    c.add("V2", (2, 1), np.eye(2) * 0.3, (2.5, 1), np.eye(2) * 0.04)
    assert c.summary()["common_offset"] is None


# ---------------------------------------------------------------- madde 1: otomatik R18
def test_auto_r18_creates_task_once_from_independent_aerial_observations_without_finish():
    import live_perception as lpm

    lp = lpm.LivePerception.__new__(lpm.LivePerception)        # modelsiz: yalniz yonetici + gorev mantigi
    wm = wm_from(reg(validated=True))
    lp.world_map = wm
    lp.mgr = TargetManager(world_map=wm)
    lp.survey = AerialSurvey((-14, -14, 14, 14), 15.0, 554.2562584220407, 640,
                             min_independent=lp.mgr.c["min_independent"],
                             min_rgb_thermal=lp.mgr.c["min_rgb_thermal_in_window"])
    lp.task_builder = None
    v = _aerial_victim(lp.mgr, "V001", [(1.0, 2.0)], np.eye(2) * 0.09)          # tek gozlem: gorev yok
    new, cands = lp.auto_r18("auto", 20 * NS)
    assert new == [] and cands[0]["reasons"] == ["AERIAL_NOT_CONFIRMED"]
    v.aerial_hist.append((21 * NS, np.array([1.02, 2.01]), np.eye(2) * 0.09, 0.8, True, "AV001"))
    new, cands = lp.auto_r18("auto", 22 * NS)
    assert len(new) == 1
    frozen = list(v.survey["map_xy"])
    v.aerial_hist.append((23 * NS, np.array([1.5, 2.5]), np.eye(2) * 0.09, 0.8, True, "AV001"))
    new2, _ = lp.auto_r18("auto", 24 * NS)
    assert new2 == [] and v.survey["map_xy"] == frozen    # gorev bir kez; gonderilen hedef konum degismez


def test_auto_r18_refuses_unvalidated_world_map():
    import live_perception as lpm

    lp = lpm.LivePerception.__new__(lpm.LivePerception)
    wm = wm_from(reg(validated=False))
    lp.world_map, lp.mgr, lp.task_builder = wm, TargetManager(world_map=wm), None
    lp.survey = AerialSurvey((-14, -14, 14, 14), 15.0, 554.2562584220407, 640)
    _aerial_victim(lp.mgr, "V001", [(1.0, 2.0), (1.01, 2.0), (1.0, 2.02)], np.eye(2) * 0.09)
    new, cands = lp.auto_r18("auto", 30 * NS, require_validated_world_map=True)
    assert new == [] and "WORLD_MAP_NOT_VALIDATED" in cands[0]["reasons"]


# ---------------------------------------------------------------- madde 5: canli panel
def test_live_panel_serves_result_and_thermal_and_updates(tmp_path):
    mgr, t = _arrival_setup()
    v = mgr.victims[0]
    th = np.full((48, 64), 30715, np.uint16)                 # 34 C santikelvin
    th[10:30, 20:40] = 30915
    v.last_img["ground"] = {"stamp_ns": t, "bbox_uv": [20, 10, 40, 30], "track_id": "T0001",
                            "sensors": ["rgb", "thermal", "depth"], "secondary": False, "thermal_bbox_uv": None}
    wp.capture(v, "ground", t, np.zeros((48, 64, 3), np.uint8), th, np.full((48, 64), 2.0, np.float32))
    env = {"stamp_ns": t, "targets": [], "world_map": {}}
    exp = wp.PanelExporter(tmp_path)
    try:
        exp.export(mgr, env)
    except Exception:
        exp.export(mgr, None)
    srv, url = wp.serve(tmp_path, port=0)
    try:
        assert url.endswith("/live.html")
        base = url.rsplit("/", 1)[0]
        html = urllib.request.urlopen(url, timeout=5).read().decode()
        assert "result.json" in html and "setInterval" in html
        res = json.loads(urllib.request.urlopen(base + "/result.json", timeout=5).read())
        img = res["victims"][0]["images"].get("thermal")
        assert img and urllib.request.urlopen(base + "/" + img, timeout=5).read()[:8] == b"\x89PNG\r\n\x1a\n"
        s0 = res["stamp_ns"]
        time.sleep(0.01)
        exp.export(mgr, dict(env, stamp_ns=t + NS))
        res2 = json.loads(urllib.request.urlopen(base + "/result.json", timeout=5).read())
        assert res2["stamp_ns"] != s0 or res2 != res
    finally:
        srv.shutdown()


# ---------------------------------------------------------------- madde 2: W1 ucuncu kazazede (ortulu, RGB esik alti)
def test_thermal_only_ground_observations_give_alternative_view_hint_not_verification():
    from test_v9 import _surveyed
    mgr = _surveyed()
    t = 100 * NS
    for k in range(4):                                     # termal+derinlik var, RGB+termal eslesmesi yok (W1 dummy)
        feed(mgr, t + k * NS // 2, [gtarget("T0006", (1.05, 2.02), confirmed=True, rgbth=False)], k)
    r = ArrivalVerifier(mgr).verify("V001", t + 3 * NS // 2)
    assert r["status"] == "NOT_CURRENTLY_CONFIRMED"
    h = r["reobserve_hint"]
    assert h["kind"] == "ALTERNATIVE_VIEW" and h["suggested_min_bearing_change_deg"] == 90
    assert h["motion_authorized"] is False
