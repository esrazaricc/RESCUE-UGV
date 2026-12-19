"""V8 birim testleri (Gazebo/ROS gerekmez): akis denetimi, World->Map, TargetManager, VictimRegistry, tavsiye, JSON arayuzu.
  python -m pytest test_v8.py -q
"""
import json
import math

import numpy as np
import pytest

import observation_advisor as adv
import vla_interface as vi
from live_stream import StreamGuard
from map_frame import WorldMapTransform
from target_manager import TargetManager

NS = 1_000_000_000


def arrs(seed=0, dtype_scale=1):
    r = np.random.default_rng(seed)
    return {"rgb": r.integers(0, 255, (8, 8, 3), dtype=np.uint8), "thermal": r.integers(29000, 31000, (8, 8)).astype(np.uint16),
            "depth": r.random((8, 8)).astype(np.float32) + 1}


def stamps(t, d=0):
    return {"rgb": t, "thermal": t + d, "depth": t}


# ---------------------------------------------------------------- StreamGuard
def test_guard_independent_frame_ok():
    g = StreamGuard("ground")
    r = g.check(10 * NS, stamps(10 * NS), arrs(1), now_ns=10 * NS)
    assert r["independent"] and r["flags"] == [] and r["usable_for_confirmation"]


def test_guard_flags_repeated_stale_desync_outoforder_stall_missing():
    g = StreamGuard("ground")
    a = arrs(1)
    g.check(10 * NS, stamps(10 * NS), a, now_ns=10 * NS)
    r = g.check(11 * NS, stamps(11 * NS), a, now_ns=11 * NS)                  # ayni icerik
    assert "REPEATED_CONTENT" in r["flags"] and not r["independent"] and r["process"]
    r = g.check(12 * NS, stamps(12 * NS, d=200_000_000), arrs(2), now_ns=12 * NS)   # termal 200 ms kayik
    assert "DESYNC" in r["flags"] and not r["independent"]
    r = g.check(13 * NS, stamps(13 * NS), arrs(3), now_ns=15 * NS)             # 2 s eski
    assert "STALE" in r["flags"] and not r["independent"]
    r = g.check(5 * NS, stamps(5 * NS), arrs(4), now_ns=16 * NS)               # geri giden damga
    assert "OUT_OF_ORDER" in r["flags"] and not r["process"]
    r = g.check(13 * NS, stamps(13 * NS), arrs(5), now_ns=13 * NS)             # ayni damga
    assert "DUPLICATE_STAMP" in r["flags"] and not r["process"]
    s = stamps(20 * NS)
    s["thermal"] = 12 * NS + 200_000_000                                        # termal damgasi ilerlemedi
    r = g.check(20 * NS, s, arrs(6), now_ns=20 * NS)
    assert any(f.startswith("SENSOR_STALLED:thermal") for f in r["flags"]) and not r["independent"]
    b = arrs(7)
    b["depth"] = None
    r = g.check(21 * NS, {"rgb": 21 * NS, "thermal": 21 * NS}, b, now_ns=21 * NS)
    assert "MISSING:depth" in r["flags"] and not r["usable_for_confirmation"]


def test_guard_health_stalled_stream():
    g = StreamGuard("ground")
    g.check(10 * NS, stamps(10 * NS), arrs(1), now_ns=10 * NS)
    assert g.health(10 * NS)["stream_status"] == "LIVE"
    assert g.health(13 * NS)["stream_status"] == "STALLED"


# ---------------------------------------------------------------- World -> Map
def test_world_map_roundtrip_and_unavailable():
    w = WorldMapTransform()
    assert not w.available and w.world_to_map([1, 2], np.eye(2)) == (None, None)
    w.set_from_registration({"world_from_map": {"xy_m": [-12.8, -1.2], "yaw_deg": 30.0}, "registration_validated": False,
                             "p90_nn_error_m": 0.07})
    p_map = np.array([3.0, -2.0])
    p_world = w.map_to_world(p_map)
    back, C = w.world_to_map(p_world, 0.01 * np.eye(2))
    assert np.allclose(back, p_map, atol=1e-9) and C[0, 0] > 0.01     # donusum belirsizligi eklenir
    assert w.info()["validated"] is False
    with pytest.raises(ValueError):
        WorldMapTransform().set_from_registration({"status": "x"})


# ---------------------------------------------------------------- yapay hedefler
def gtarget(tid, xy, observed=True, confirmed=False, conf=0.8, rgbth=True, state="LOST_TEMPORARY"):
    return {"target_id": tid, "state": "ACTIVE", "evidence_level": "MULTI_OBSERVATION_CONFIRMED" if confirmed else "RGB_THERMAL_CANDIDATE",
            "observed_this_frame": observed, "report": {"report_key": tid, "aliases": []}, "identity": {"status": "STABLE"},
            "image": {"rgb_status": "RGB_THERMAL_CANDIDATE" if rgbth else "RGB_CANDIDATE_THERMAL_UNAVAILABLE", "sensors": ["rgb", "thermal", "depth"],
                      "thermal_support": rgbth}, "rgb": {"last_confidence": conf},
            "distance": {"range_to_center_m": 3.0}, "visibility": {"status": "FULL", "occlusion_suspected": False},
            "position": {"estimated_center": {"center_estimation": {"visible_body_ratio": 0.95, "partial_view": False,
                                                                     "alternative_view": {"required": False}}}},
            "verification": {"confirmed": confirmed},
            "position_map_m": {"frame_id": "map", "xyz_m": [xy[0], xy[1], 0.2], "covariance_m2": [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]],
                               "map_status": "VALID"}}


def feed(mgr, t_ns, targets, seed, independent=True):
    g = {"process": True, "independent": independent, "content_hash": f"h{seed}", "sensor_hashes": {"rgb": f"r{seed}", "thermal": f"t{seed}", "depth": f"d{seed}"}}
    mgr.update_ground({"stamp_ns": t_ns, "targets": targets}, g, t_ns)
    return mgr.snapshot(t_ns, advisor=adv.advise)


def by(snap, vid):
    return next(r for r in snap if r["victim"].id == vid)


def test_history_confirmation_alone_is_not_current():
    """V7 ornegindeki sorun: gecmiste CONFIRMED ama guncel pencerede tek bagimsiz gozlem."""
    m = TargetManager()
    t = 100 * NS
    for k in range(6):                                    # 6 bagimsiz gozlem, 0.5 s aralik -> dogrulandi
        snap = feed(m, t + k * NS // 2, [gtarget("T1", (5, 1), confirmed=True)], k)
    r = by(snap, "V001")
    assert r["current"] and r["status"] == "CONFIRMED"
    # simdi tek bagimsiz gozlem (onceki gozlemler pencere disinda)
    t2 = t + 20 * NS
    snap = feed(m, t2, [gtarget("T1", (5, 1), confirmed=True)], 99)
    r = by(snap, "V001")
    assert not r["current"] and len(r["window"]) == 1
    assert r["status"] == "REOBSERVATION_REQUIRED" and r["victim"].hist_confirmed
    assert r["recommendation"][0] != "CURRENT_CONFIRMATION_SUFFICIENT"
    env = vi.build_envelope(m, snap, t2, "ground", {}, {}, None)
    tg = env["targets"][0]
    assert tg["historical_confirmation"]["confirmed"] and not tg["current_confirmation"]["confirmed"]
    assert tg["independent_observation_count"] == 1 and tg["seen_current_frame"] is True


def test_repeated_content_not_independent():
    m = TargetManager()
    t = 100 * NS
    for k in range(6):
        snap = feed(m, t + k * NS // 2, [gtarget("T1", (5, 1), confirmed=True)], 1)     # ayni icerik hash
    r = by(snap, "V001")
    assert len(r["window"]) <= 1 and not r["current"]
    for k in range(6):
        snap = feed(m, t + 10 * NS + k * NS // 2, [gtarget("T1", (5, 1), confirmed=True)], 50 + k, independent=False)
    assert not by(snap, "V001")["current"]               # saglikli olmayan kareler bagimsiz sayilmaz


def test_lost_does_not_present_position_and_memory_inflates():
    m = TargetManager()
    t = 100 * NS
    for k in range(4):
        snap = feed(m, t + k * NS // 2, [gtarget("T1", (5, 1))], k)
    snap = m.snapshot(t + 4 * NS, advisor=adv.advise)                       # 2.5 s gorulmedi: bellekte
    r = by(snap, "V001")
    assert r["status"] == "TRACKED" and r["map_xy"] is not None and r["position_status"] == "REMEMBERED"
    s_obs = by(m.snapshot(t + 3 * NS // 2 + 0, advisor=adv.advise), "V001")["position_uncertainty_m"]
    assert r["position_uncertainty_m"] > s_obs
    snap = m.snapshot(t + 30 * NS, advisor=adv.advise)
    r = by(snap, "V001")
    assert r["status"] == "LOST" and r["map_xy"] is None and r["last_known_map_xy"] is not None
    assert r["recommendation"][0] == "TARGET_LOST"


def test_reported_identity_preserved_on_reobservation():
    m = TargetManager()
    t = 100 * NS
    for k in range(6):
        snap = feed(m, t + k * NS // 2, [gtarget("T1", (5, 1), confirmed=True)], k)
    assert m.mark_reported("V001", t + 4 * NS)
    snap = m.snapshot(t + 40 * NS)                                          # uzun sure gorulmedi
    assert by(snap, "V001")["status"] == "REPORTED"
    for k in range(3):                                                      # yeniden gozlem, tracker yeni kimlik verdi
        snap = feed(m, t + 41 * NS + k * NS // 2, [gtarget("T7", (5.1, 1.05), confirmed=False)], 200 + k)
    assert len(m.victims) == 1 and by(snap, "V001")["status"] == "REPORTED"
    assert by(snap, "V001")["victim"].ground_keys >= {"T1", "T7"}


def test_close_victims_not_merged_and_cannot_link():
    m = TargetManager()
    t = 100 * NS
    for k in range(8):
        snap = feed(m, t + k * NS // 2, [gtarget("T1", (5, 1), confirmed=True), gtarget("T2", (5, 2.2), confirmed=True)], k)
    assert len(m.victims) == 2
    assert frozenset(("V001", "V002")) in m.cannot_link
    ids = {by(snap, v)["map_xy"][1] for v in ("V001", "V002")}
    assert len(ids) == 2
    # tracker kimlikleri degisir, konum kapisi bire bir atar (iki hedef tek kazazedeye baglanmaz)
    snap = feed(m, t + 10 * NS, [gtarget("T8", (5, 1.02)), gtarget("T9", (5, 2.18))], 300)
    assert len(m.victims) == 2
    assert m.victims[0].ground_keys >= {"T8"} and m.victims[1].ground_keys >= {"T9"}
    # birlestirme denemesi cannot-link nedeniyle reddedilir
    a, b = m.victims
    m._merge(a, b, "test")
    assert len(m.victims) == 2 and any(e["event"] == "MERGE_REFUSED_CANNOT_LINK" for e in m.events)


def test_far_apart_new_track_creates_new_victim():
    m = TargetManager()
    t = 100 * NS
    feed(m, t, [gtarget("T1", (5, 1))], 1)
    feed(m, t + NS // 2, [gtarget("T2", (9, -3))], 2)
    assert len(m.victims) == 2


def test_aerial_candidate_requires_world_map_and_associates():
    wm = WorldMapTransform()
    m = TargetManager(world_map=wm)
    cand = {"candidate_id": "a0", "confidence": 0.9, "thermal_support": True,
            "cascade": {"consumable": True, "cache_id": 1},
            "position_map_m": {"frame_id": "map", "xyz_m": [10.0, 5.0, 0.2], "covariance_m2": [[0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.02]]}}
    g = {"process": True, "independent": True, "content_hash": "ha", "sensor_hashes": {}}
    warns = m.update_aerial({"stamp_ns": 100 * NS, "candidates": [cand]}, g, [], 100 * NS)
    assert warns == ["WORLD_MAP_TRANSFORM_UNAVAILABLE"] and not m.victims          # donusum yok: konum uretilmez
    wm.set_world_from_map([1.0, 1.0], 0.0, validated=True, source="test", sigma_xy_m=0.05)
    m.update_aerial({"stamp_ns": 101 * NS, "candidates": [cand]}, g, [], 101 * NS)
    assert len(m.victims) == 1
    v = m.victims[0]
    assert np.allclose(v.pos["aerial"][0], [9.0, 4.0])                              # world -> map
    # kara hedefi ayni konumda belirir: tek kazazede
    feed(m, 102 * NS, [gtarget("T1", (9.05, 4.02))], 1)
    assert len(m.victims) == 1 and "T1" in m.victims[0].ground_keys and m.victims[0].aerial_keys == {"A1"}


# ---------------------------------------------------------------- tavsiye + arayuz
def test_advisor_tags():
    m = TargetManager()
    t = 100 * NS
    snap = None
    for k in range(6):
        snap = feed(m, t + k * NS // 2, [gtarget("T1", (5, 1), confirmed=True)], k)
    assert by(snap, "V001")["recommendation"][0] == "CURRENT_CONFIRMATION_SUFFICIENT"
    v = m.victims[0]
    rec = {"victim": v, "status": "TRACKED", "current": False, "in_ground_view": False}
    assert adv.advise(rec)[0] == "TARGET_OUT_OF_VIEW"
    rec["in_ground_view"] = True
    v.alt_view = True
    assert adv.advise(rec)[0] == "ALTERNATIVE_VIEW_REQUIRED"
    v.alt_view, v.partial = False, True
    assert adv.advise(rec)[0] == "TARGET_PARTIALLY_OCCLUDED"
    v.partial, v.range_m = False, 6.0
    assert adv.advise(rec)[0] == "OUTSIDE_RELIABLE_RANGE"
    v.range_m = 2.0
    assert adv.advise(rec)[0] == "REOBSERVE_TARGET"
    rec["status"] = "LOST"
    assert adv.advise(rec)[0] == "TARGET_LOST"
    # tavsiye hareket/hiz alani icermez
    for tag in adv.TAGS:
        assert not any(k in tag.lower() for k in ("velocity", "cmd", "speed"))


def test_json_interface_fields_and_motion_false():
    m = TargetManager()
    snap = feed(m, 100 * NS, [gtarget("T1", (5, 1))], 1)
    env = vi.build_envelope(m, snap, 100 * NS, "ground", {"flags": []}, {}, None)
    s = vi.to_json(env)
    d = json.loads(s)
    assert d["motion_authorized"] is False
    for t in d["targets"]:
        assert set(vi.TARGET_FIELDS) <= set(t) and t["motion_authorized"] is False
        assert t["frame_id"] == "map" and t["stamp_ns"] == 100 * NS
    assert "NaN" not in s


def test_no_ground_truth_or_fixed_world_coordinates_in_runtime_modules():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parent
    for f in ("live_stream.py", "map_frame.py", "target_manager.py", "observation_advisor.py", "vla_interface.py",
              "live_perception.py", "aerial_survey.py", "r18_task.py", "arrival_verifier.py", "web_panel.py"):
        src = (root / f).read_text(encoding="utf-8")
        # V9: map_frame, Esra'nin registration.json'undaki "ground_truth_used" BAYRAGINI okur (true ise kaydi
        # reddetmek icin). Bu alan adi GT verisi degildir; taramadan yalniz bu anahtar cikarilir.
        code = re.sub(r'""".*?"""', "", src, flags=re.S).replace("# ", "#").replace('"ground_truth_used"', "")
        assert "ground_truth" not in code
        assert "center_gt" not in src and "odom_origin_world" not in src


def test_live_perception_models_loaded_once_and_continuous():
    pytest.importorskip("onnxruntime")
    from live_perception import LivePerception
    lp = LivePerception(use_aerial=False)
    ids = lp._ids()
    r = np.random.default_rng(0)
    for k in range(3):
        t = (50 + k) * NS
        lp.process_ground(t, r.integers(0, 255, (240, 320, 3), dtype=np.uint8),
                          r.integers(29000, 31000, (240, 320)).astype(np.uint16),
                          (r.random((240, 320)) + 1).astype(np.float32), stamps(t), now_ns=t)
    env = lp.tick(53 * NS)
    assert lp._ids() == ids and lp.models_unchanged()
    assert lp.stats["ground_frames"] == 3 and env["motion_authorized"] is False


def test_secondary_track_within_duplicate_distance_is_same_victim():
    """E2 canli deney hatasi: ayni kazazedenin ~0.9 m yaninda ikinci iz -> yeni kazazede acilmamali."""
    m = TargetManager()
    t = 100 * NS
    for k in range(3):
        feed(m, t + k * NS // 2, [gtarget("T1", (8.7, 0.0), confirmed=True)], k)
    feed(m, t + 2 * NS, [gtarget("T1", (8.7, 0.0), confirmed=True), gtarget("T4", (9.57, 0.1))], 10)
    assert len(m.victims) == 1 and "T4" in m.victims[0].ground_keys
    assert not m.cannot_link
    # 1.3 m ayrik iki iz iki ayri kisidir
    feed(m, t + 3 * NS, [gtarget("T1", (8.7, 0.0)), gtarget("T5", (8.7, 1.5))], 11)
    feed(m, t + 4 * NS, [gtarget("T1", (8.7, 0.0)), gtarget("T5", (8.7, 1.5))], 12)
    assert len(m.victims) == 2 and m.cannot_link


def test_three_victims_tracked_in_one_mission():
    m = TargetManager()
    t = 100 * NS
    pos = [(5, 1), (5, 3.5), (9, -2)]
    for k in range(8):
        snap = feed(m, t + k * NS // 2, [gtarget(f"T{i + 1}", p, confirmed=True) for i, p in enumerate(pos)], k)
    assert [r["victim"].id for r in snap] == ["V001", "V002", "V003"]
    assert all(r["status"] == "CONFIRMED" for r in snap)
    m.mark_reported("V002", t + 5 * NS)
    snap = feed(m, t + 6 * NS, [gtarget(f"T{i + 1}", p, confirmed=True) for i, p in enumerate(pos)], 77)
    assert by(snap, "V002")["status"] == "REPORTED" and by(snap, "V001")["status"] != "REPORTED"
    assert len({tuple(r["map_xy"]) for r in snap}) == 3


def test_esra_real_registration_file_loads_and_converts_aerial_candidate():
    """Esra'nin deposundan alinan gercek registration.json (experiments/r19_3/evidence) calisma zamaninda yuklenir."""
    from pathlib import Path
    f = Path(__file__).resolve().parent / "reports/esra_ornek/registration_r19_3.json"
    if not f.exists():
        pytest.skip("ornek registration.json yok")
    reg = json.loads(f.read_text())
    wm = WorldMapTransform()
    wm.set_from_registration(f)
    assert wm.available and wm.validated is False                      # dosyada registration_validated=false
    assert math.isclose(wm.sigma_xy, reg["p90_nn_error_m"], rel_tol=0.0, abs_tol=0.05)
    wfm = reg["world_from_map"]
    p_world = np.array([wfm["xy_m"][0] + 2.0, wfm["xy_m"][1] - 1.0])   # map'te (2, -1) civari bir nokta
    p_map, C = wm.world_to_map(p_world, 0.01 * np.eye(2))
    th = math.radians(wfm["yaw_deg"])
    exp = np.array([[math.cos(-th), -math.sin(-th)], [math.sin(-th), math.cos(-th)]]) @ np.array([2.0, -1.0])
    assert np.allclose(p_map, [2.0, -1.0], atol=1e-6) or np.allclose(p_map, exp, atol=1e-6)
    m = TargetManager(world_map=wm)
    cand = {"candidate_id": "a0", "confidence": 0.9, "thermal_support": True, "cascade": {"consumable": True, "cache_id": 5},
            "position_map_m": {"frame_id": "world", "xyz_m": [float(p_world[0]), float(p_world[1]), 0.2],
                               "covariance_m2": [[0.02, 0, 0], [0, 0.02, 0], [0, 0, 0.02]]}}
    g = {"process": True, "independent": True, "content_hash": "hx", "sensor_hashes": {}}
    m.update_aerial({"stamp_ns": 100 * NS, "candidates": [cand]}, g, [], 100 * NS)
    assert len(m.victims) == 1 and np.allclose(m.victims[0].pos["aerial"][0], p_map, atol=1e-9)
    assert m.victims[0].pos["aerial"][1][0, 0] > 0.02                    # donusum belirsizligi eklendi
