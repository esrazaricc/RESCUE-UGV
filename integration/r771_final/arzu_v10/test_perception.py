#!/usr/bin/env python3
"""Algilama ve takip testleri.

  python -m pytest -q test_perception.py                     # sentetik testler (ek veri gerekmez)
  RESCUE_SIM_RAW=<sim_test/raw> RESCUE_V3_DIR=<perception_runtime_v3> python -m pytest -q test_perception.py
                                                             # + kayitli simulasyonlarda V3 ile aynilik
  python test_perception.py --sim-raw <sim_test/raw> --v3-dir <perception_runtime_v3> --out reports/TEST_RESULTS_SIM.json
                                                             # simulasyon sonuc raporu (asagida)
Simulasyon raporu her kayit icin:
  * V3 ile aynilik: V3 target_tracker ve bu modul ayni karelerle calistirilir; V3'te olan tum alanlar ayni mi
    (gecikme alanlari haric). V4'te eklenen alanlar (position.*.base, distance.robot_center_*, surface_base,
    approach, geometry) karsilastirmaya girmez. Hedefe donusmeyen gozlemlerin nedeni ("reason") ayri sayilir:
    V4 geometrik kurali bir RGB-only gozlemin nedenini "geometry_implausible_for_human" yapabilir.
  * Robot merkezi konum / mesafe hatasi: gozlenen ve kazazedeyle eslesen hedefin base (rescue_ugv/chassis)
    cercevesindeki tahmini merkezi, Gazebo gercek pozundan hesaplanan kazazede merkeziyle karsilastirilir
    (yatay konum hatasi ve robot merkezine yatay mesafe hatasi). Gercek poz YALNIZCA burada kullanilir.
    Kazazede eslestirme V3 degerlendirmesiyle aynidir (sim_test/tools/evaluate.py: gt_visibility, box_match).
"""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import perception_runtime as prt  # noqa: E402
from victim_localizer import PoseBuffer, make_T, rpy_to_matrix  # noqa: E402
from victim_tracker import STATES, GroundTargetTracker, TrackedGroundRuntime  # noqa: E402
from multimodal_verifier import Obs  # noqa: E402

CFG = json.loads((ROOT / "tracking_config.json").read_text())
RCFG = json.loads((ROOT / "config.json").read_text())
HC = RCFG["ground"]["thermal_hypothesis"]
S0 = 1_000_000_000_000
NEW_KEYS = {"base", "robot_center_frame_id", "robot_center_to_estimated_center_m",
            "robot_center_to_estimated_center_horizontal_m", "robot_center_to_measured_surface_m",
            "robot_center_to_measured_surface_horizontal_m", "surface_base", "approach", "geometry",
            "robot_center_to_estimated_center_horizontal_sigma_m", "robot_center_to_nearest_surface_horizontal_m",
            "robot_center_to_nearest_surface_horizontal_sigma_m"}
LATENCY_KEYS = {"latency_ms", "total_latency_ms"}


def pose(x, y, yaw):
    return make_T(rpy_to_matrix(0, 0, yaw), np.array([x, y, 0.21]))


def render(tracker, T_odom_base, targets, size=(1.7, 0.35), temp_ck=30800):   # V5: yatan yetiskin boyu
    """Sentetik termal + derinlik: her hedef (odom noktasi) kameraya izdusurulur, sicak dikdortgen cizilir."""
    H, W = tracker.H, tracker.W
    th = np.full((H, W), 29315, np.uint16)
    D = np.full((H, W), 25.0, np.float32)
    T_oc = T_odom_base @ tracker.T_base_cam
    boxes = []
    for p in targets:
        pc = np.linalg.solve(T_oc, np.append(p, 1.0))[:3]
        if pc[2] <= 0.2:
            boxes.append(None)
            continue
        u = tracker.fx * pc[0] / pc[2] + tracker.cx
        v = tracker.fy * pc[1] / pc[2] + tracker.cy
        hw, hh = size[0] * tracker.fx / pc[2] / 2, size[1] * tracker.fy / pc[2] / 2
        x0, x1 = int(max(0, u - hw)), int(min(W - 1, u + hw))
        y0, y1 = int(max(0, v - hh)), int(min(H - 1, v + hh))
        if x1 - x0 < 2 or y1 - y0 < 2 or u < 0 or u >= W:
            boxes.append(None)
            continue
        th[y0:y1 + 1, x0:x1 + 1] = temp_ck
        D[y0:y1 + 1, x0:x1 + 1] = pc[2] - 0.15
        boxes.append((x0, y0, x1, y1))
    return th, D, boxes


def v2_out(stamp, th, D, rgb_boxes=(), conf=0.8, thermal_support=True):
    hyps = prt.ground_thermal_hypotheses(th, D, HC)
    for k, h in enumerate(hyps):
        h["hypothesis_id"] = f"ground_{stamp}_h{k:02d}"
    cands = []
    for k, b in enumerate(rgb_boxes):
        cands.append({"candidate_id": f"ground_{stamp}_{k:02d}", "status": "RGB_THERMAL_CANDIDATE" if thermal_support
                      else "RGB_ONLY_CANDIDATE", "bbox_xyxy": [b[0], b[1], b[2] + 1, b[3] + 1], "confidence": conf,
                      "thermal_support": thermal_support, "thermal_band_fraction": 0.5})
    return {"candidates": cands, "thermal_hypotheses": hyps,
            "sensor_stamps_ns": {"rgb": stamp, "thermal": stamp, "depth": stamp}}


def new_tracker(**over):
    cfg = copy.deepcopy(CFG)
    for k, v in over.items():
        sec, key = k.split("__")
        cfg[sec][key] = v
    t = GroundTargetTracker(cfg)
    t.pose_mode = "odometry"
    return t


def step(tr, stamp, T, pts, rgb=False, thermal_support=True, content=None, temp_ck=30800):
    th, D, boxes = render(tr, T, pts, temp_ck=temp_ck)
    out = v2_out(stamp, th, D, [b for b in boxes if b is not None] if rgb else (), thermal_support=thermal_support)
    return tr.update(out, th, D, stamp, T, "exact", content_hash=content)


def base_truth(T_odom_base, p):
    return np.linalg.solve(T_odom_base, np.append(p, 1.0))[:3]


# ================================================================ V3 testleri (ayni davranis)
def test_pose_buffer_interpolation_and_rejections():
    pb = PoseBuffer("rescue_ugv/odom", "rescue_ugv/chassis", 0.25, 0.05, 30)
    q0 = (0, 0, 0, 1)
    q1 = (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4))      # 90 derece
    assert pb.add(S0, "rescue_ugv/odom", "rescue_ugv/chassis", (0, 0, 0), q0)[0]
    assert pb.add(S0 + 100_000_000, "rescue_ugv/odom", "rescue_ugv/chassis", (1, 0, 0), q1)[0]
    T, why = pb.lookup(S0 + 50_000_000)
    assert why == "interpolated"
    assert np.allclose(T[:3, 3], [0.5, 0, 0])
    assert abs(math.atan2(T[1, 0], T[0, 0]) - math.pi / 4) < 1e-6
    assert pb.add(S0 + 200_000_000, "odom", "rescue_ugv/chassis", (1, 0, 0), q1) == (False, "unexpected_frames")
    assert pb.add(S0, "rescue_ugv/odom", "rescue_ugv/chassis", (1, 0, 0), q1) == (False, "non_monotonic_stamp")
    assert pb.lookup(S0 + 140_000_000)[1] == "nearest_latest"
    assert pb.lookup(S0 + 300_000_000) == (None, "stamp_after_latest_odometry")
    assert pb.add(S0 + 800_000_000, "rescue_ugv/odom", "rescue_ugv/chassis", (2, 0, 0), q1)[0]
    assert pb.lookup(S0 + 500_000_000) == (None, "odometry_gap_too_large")


def test_same_frame_twice_is_not_a_new_observation():
    tr = new_tracker()
    T = pose(0, 0, 0)
    p = np.array([6.0, 0.3, 0.2])
    t1, _, _ = step(tr, S0, T, [p], content=("c", 1))
    assert len(t1) == 1 and t1[0]["observations"]["total_observation_count"] == 1
    t2, _, i2 = step(tr, S0, T, [p], content=("c", 1))
    assert i2["duplicate_frame"] and i2["duplicate_reason"] == "same_sensor_stamps"
    assert t2[0]["observations"]["total_observation_count"] == 1
    t3, _, i3 = step(tr, S0 + 500_000_000, T, [p], content=("c", 1))    # ayni icerik, yeni damga
    assert i3["duplicate_reason"] == "same_sensor_content"
    assert t3[0]["observations"]["total_observation_count"] == 1
    t4, _, i4 = step(tr, S0 + 1_000_000_000, T, [p], content=("c", 2))
    assert not i4["duplicate_frame"] and t4[0]["observations"]["total_observation_count"] == 2


def test_out_of_order_frame_ignored():
    tr = new_tracker()
    step(tr, S0 + 1_000_000_000, pose(0, 0, 0), [np.array([6.0, 0, 0.2])])
    _, _, info = step(tr, S0, pose(0, 0, 0), [np.array([6.0, 0, 0.2])])
    assert info["out_of_order_frame"]


def test_thermal_only_target_and_rgb_only_not_tracked():
    tr = new_tracker()
    T = pose(0, 0, 0)
    targets, _, _ = step(tr, S0, T, [np.array([12.0, 0.0, 0.2])])
    assert len(targets) == 1
    t = targets[0]
    assert t["state"] == "THERMAL_ONLY" and t["thermal"]["thermal_only"]
    assert t["sensors_used"] == ["depth", "thermal", "odometry"]
    assert t["semantic_confirmed"] is False and t["motion_authorized"] is False
    assert t["position"]["estimated_center"]["odom"]["frame_id"] == "rescue_ugv/odom"
    assert t["position"]["estimated_center"]["camera"]["frame_id"] == "rescue_ugv/chassis/front_camera_optical"
    tr2 = new_tracker()
    th = np.full((240, 320), 29315, np.uint16)
    D = np.full((240, 320), 6.0, np.float32)
    out = v2_out(S0, th, D, [(150, 100, 180, 130)], thermal_support=False)
    targets, un, _ = tr2.update(out, th, D, S0, T, "exact")
    assert targets == [] and un[0]["reason"] == "rgb_only_no_thermal_support"


def test_position_estimate_close_to_truth():
    tr = new_tracker()
    p = np.array([7.0, -1.0, 0.2])
    targets, _, _ = step(tr, S0, pose(0, 0, 0), [p])
    est = np.array(targets[0]["position"]["estimated_center"]["odom"]["xyz_m"])
    assert np.hypot(*(est[:2] - p[:2])) < 0.3
    surf = targets[0]["position"]["measured_surface"]["camera"]
    assert surf["frame_id"] == "rescue_ugv/chassis/front_camera_optical" and surf["measured_this_frame"]


def test_same_id_while_moving_and_confirmation_needs_viewpoint():
    tr = new_tracker()
    p = np.array([8.0, 1.0, 0.2])
    ids, states = set(), []
    for k in range(6):          # robot ileri ve yana ilerler (0.3 m / kare)
        targets, _, _ = step(tr, S0 + k * 500_000_000, pose(0.3 * k, -0.1 * k, 0.05 * k), [p], rgb=True)
        assert len(targets) == 1
        ids.add(targets[0]["target_id"])
        states.append(targets[0]["state"])
    assert ids == {"T0001"}
    assert states[0] == "RGB_THERMAL" and states[-1] == "MULTI_OBSERVATION_CONFIRMED"
    tr2 = new_tracker()          # sabit kamera: gorus degismez -> dogrulanmaz
    for k in range(6):
        targets, _, _ = step(tr2, S0 + k * 500_000_000, pose(0, 0, 0), [p], rgb=True, content=("k", k))
    assert targets[0]["state"] == "RGB_THERMAL"
    assert targets[0]["verification"]["criteria"]["viewpoint_change"] is False


def test_two_targets_keep_distinct_ids():
    tr = new_tracker()
    a, b = np.array([7.0, 1.5, 0.2]), np.array([7.0, -1.5, 0.2])
    seen = {}
    for k in range(4):
        targets, _, _ = step(tr, S0 + k * 500_000_000, pose(0.2 * k, 0, 0), [a, b])
        for t in targets:
            est = np.array(t["position"]["estimated_center"]["odom"]["xyz_m"])
            seen.setdefault("a" if est[1] > 0 else "b", set()).add(t["target_id"])
    assert len(seen["a"]) == 1 and len(seen["b"]) == 1 and seen["a"] != seen["b"]


def test_lost_temporary_then_reacquired_with_same_id():
    tr = new_tracker()
    p = np.array([6.0, 0.0, 0.2])
    step(tr, S0, pose(0, 0, 0), [p])
    step(tr, S0 + 500_000_000, pose(0.2, 0, 0), [p])
    for k in range(2, 8):       # robot donup hedefe sirtini doner -> silinmez, LOST_TEMPORARY
        targets, _, _ = step(tr, S0 + k * 500_000_000, pose(0.2, 0, math.pi), [p])
    assert len(targets) == 1 and targets[0]["state"] == "LOST_TEMPORARY"
    assert targets[0]["visibility"]["in_view_predicted"] is False
    targets, _, _ = step(tr, S0 + 9 * 500_000_000, pose(0.4, 0.1, 0.1), [p])
    assert targets[0]["target_id"] == "T0001" and targets[0]["observations"]["reacquired_count"] == 1


def test_ttl_expiry_and_reid_memory():
    tr = new_tracker(lifecycle__ttl_s=5.0)
    p = np.array([6.0, 0.0, 0.2])
    step(tr, S0, pose(0, 0, 0), [p])
    targets, _, _ = step(tr, S0 + 6_000_000_000, pose(0, 0, math.pi), [p])
    assert targets[0]["state"] == "EXPIRED" and targets[0]["verification"]["expire_reason"] == "ttl_exceeded"
    targets, _, _ = step(tr, S0 + 7_000_000_000, pose(0.1, 0, 0), [p])
    assert targets[0]["target_id"] == "T0001" and targets[0]["state"] != "EXPIRED"


def test_visible_misses_expire_false_target():
    tr = new_tracker()
    step(tr, S0, pose(0, 0, 0), [np.array([5.0, 0.0, 0.2])])
    for k in range(1, 8):
        th = np.full((240, 320), 29315, np.uint16)
        D = np.full((240, 320), 25.0, np.float32)
        targets, _, _ = tr.update(v2_out(S0 + k * 500_000_000, th, D), th, D, S0 + k * 500_000_000,
                                  pose(0.05 * k, 0, 0), "exact")
    assert targets[0]["state"] == "EXPIRED"
    assert targets[0]["verification"]["expire_reason"] == "not_redetected_while_in_view"


def test_occluded_target_is_not_counted_as_visible_miss():
    tr = new_tracker()
    step(tr, S0, pose(0, 0, 0), [np.array([6.0, 0.0, 0.2])])
    for k in range(1, 8):        # hedefin onunde 3 m'de duvar -> gorunur kacirma sayilmaz
        th = np.full((240, 320), 29315, np.uint16)
        D = np.full((240, 320), 3.0, np.float32)
        targets, _, _ = tr.update(v2_out(S0 + k * 500_000_000, th, D), th, D, S0 + k * 500_000_000,
                                  pose(0, 0.01 * k, 0), "exact")
    assert targets[0]["state"] == "LOST_TEMPORARY"
    assert targets[0]["observations"]["consecutive_visible_misses"] == 0


def test_old_observations_do_not_count_after_validity():
    tr = new_tracker(lifecycle__observation_validity_s=3.0, lifecycle__ttl_s=100.0)
    p = np.array([8.0, 1.0, 0.2])
    for k in range(5):
        targets, _, _ = step(tr, S0 + k * 500_000_000, pose(0.3 * k, -0.1 * k, 0.05 * k), [p], rgb=True)
    assert targets[0]["state"] == "MULTI_OBSERVATION_CONFIRMED"
    targets, _, _ = step(tr, S0 + 20_000_000_000, pose(1.5, -0.5, math.pi), [p])
    assert targets[0]["evidence_level"] == "THERMAL_ONLY"
    assert targets[0]["observations"]["valid_observation_count"] == 0
    assert targets[0]["observations"]["total_observation_count"] == 5


def test_no_pose_reports_untracked_only():
    tr = new_tracker()
    th, D, _ = render(tr, pose(0, 0, 0), [np.array([6.0, 0, 0.2])])
    targets, un, _ = tr.update(v2_out(S0, th, D), th, D, S0, None, "no_odometry")
    assert targets == [] and un[0]["reason"] == "pose_unavailable" and un[0]["surface_camera"] is not None


def test_edge_truncation_flag():
    # V5: kenardaki gozlem yeni hedef acmaz (untracked); var olan hedef kenara kayinca guncellenir ve isaretlenir
    tr = new_tracker()
    targets, un, _ = step(tr, S0, pose(0, 0, 0), [np.array([4.0, 2.9, 0.2])])
    assert not targets and un and un[0]["reason"] == "edge_truncated_no_new_target"
    assert un[0]["edge_truncated"] is True
    p = np.array([4.0, 1.0, 0.2])
    step(tr, S0 + 200_000_000, pose(0, 0, 0), [p])
    targets, _, _ = step(tr, S0 + 400_000_000, pose(0, 0, -0.35), [p])
    assert targets and targets[0]["visibility"]["edge_truncated"] is True
    assert targets[0]["visibility"]["status"].startswith("EDGE_TRUNCATED")


# ================================================================ V5 testleri
def _ep069_frame(tr, stamp, x0, x1):
    """episode_069 benzeri kare: ~9.7 m'de 4-6 px yuksekliginde sicak serit, kutu sol kenarda (donus sirasinda)."""
    H, W = tr.H, tr.W
    th = np.full((H, W), 29315, np.uint16)
    D = np.full((H, W), 25.0, np.float32)
    th[119:125, x0:x1 + 1] = 30500
    D[119:125, x0:x1 + 1] = np.linspace(9.4, 10.1, x1 - x0 + 1)[None, :]
    out = v2_out(stamp, th, D, [(x0, 119, x1, 124)], conf=0.55)
    return out, th, D


def test_episode_069_edge_strip_creates_no_target_v5():
    tr = new_tracker()
    T = pose(0, 0, 0)
    reasons = []
    for k, (x0, x1) in enumerate(((14, 34), (6, 28), (5, 25))):
        out, th, D = _ep069_frame(tr, S0 + k * 100_000_000, x0, x1)
        targets, un, _ = tr.update(out, th, D, S0 + k * 100_000_000, T, "exact")
        assert not targets
        reasons += [u["reason"] for u in un]
    assert reasons and set(reasons) == {"edge_truncated_no_new_target"}


def test_episode_069_edge_strip_v4_behaviour_would_create_target():
    tr = new_tracker(v5__edge_observation_can_create_target=True)
    out, th, D = _ep069_frame(tr, S0, 14, 34)
    targets, _, _ = tr.update(out, th, D, S0, pose(0, 0, 0), "exact")
    assert len(targets) == 1          # V4 davranisi: kenar seridi hedef acar


def _hot_small(tr, size, n=6):
    p = np.array([4.0, 0.3, 0.2])
    st = None
    for k in range(n):
        th, D, boxes = render(tr, pose(0.3 * k, -0.1 * k, 0.05 * k), [p], size=size)
        out = v2_out(S0 + k * 500_000_000, th, D, [b for b in boxes if b is not None])
        targets, _, _ = tr.update(out, th, D, S0 + k * 500_000_000, pose(0.3 * k, -0.1 * k, 0.05 * k), "exact")
        st = targets[0]
    return st


def test_small_full_view_hot_object_is_not_confirmed():
    t = _hot_small(new_tracker(), (0.7, 0.4))          # kopek / su kabi boyutu
    assert t["state"] == "RGB_THERMAL"
    assert t["verification"]["criteria"]["full_view_human_size"] is False
    assert t["size_check"]["full_view_human_size_verified"] is False
    assert t["size_check"]["status"] == "TOO_SMALL_FOR_HUMAN"


def test_occluded_target_without_full_view_is_not_blocked_by_size_rule():
    tr = new_tracker()
    p = np.array([4.0, 0.3, 0.2])
    for k in range(6):
        T = pose(0.3 * k, -0.1 * k, 0.05 * k)
        th, D, boxes = render(tr, T, [p], size=(0.7, 0.4))
        out = v2_out(S0 + k * 500_000_000, th, D, [b for b in boxes if b is not None])
        obs = tr.ver.observations(out, th, D)
        assert obs                                      # gercek ortulme yerine: her gozlem ortulu isaretlenir
        tr.ver.observations = (lambda o, T_, D_, f=tr.ver.observations: [setattr(x, "occl", True) or
                                                                          tr.ver.v5_flags(x) or x for x in f(o, T_, D_)])
        targets, _, _ = tr.update(out, th, D, S0 + k * 500_000_000, T, "exact")
        tr.ver.observations = tr.ver.__class__.observations.__get__(tr.ver)
    t = targets[0]
    assert t["size_check"]["status"] == "UNKNOWN_NO_FULL_VIEW"
    assert t["verification"]["criteria"]["full_view_human_size"] is True


def test_adult_sized_target_is_confirmed():
    t = _hot_small(new_tracker(), (1.7, 0.35))
    assert t["state"] == "MULTI_OBSERVATION_CONFIRMED"
    assert t["size_check"]["full_view_human_size_verified"] is True


def test_close_pair_in_one_rgb_box_is_split_and_ids_kept():
    tr = new_tracker()
    a, b = np.array([5.0, 0.7, 0.2]), np.array([5.0, -0.7, 0.2])
    ids = []
    for k in range(5):
        T = pose(0.1 * k, 0, 0)
        th, D, boxes = render(tr, T, [a, b], size=(0.9, 0.35))
        bb = [x for x in boxes if x is not None]
        merged = (min(x[0] for x in bb), min(x[1] for x in bb), max(x[2] for x in bb), max(x[3] for x in bb))
        out = v2_out(S0 + k * 300_000_000, th, D, [merged])          # YOLO tek kutu
        targets, _, _ = tr.update(out, th, D, S0 + k * 300_000_000, T, "exact")
        ids.append(sorted(t["target_id"] for t in targets))
        assert all(t["image"]["split"] == "rgb_box_split_by_thermal_components" for t in targets)
    assert all(x == ["T0001", "T0002"] for x in ids)


def test_merged_observation_between_two_targets_is_ambiguous():
    tr = new_tracker()
    a, b = np.array([5.0, 0.6, 0.2]), np.array([5.0, -0.6, 0.2])
    T = pose(0, 0, 0)

    def st(stamp, pts):
        th, D, boxes = render(tr, T, pts, size=(0.6, 0.35))
        return tr.update(v2_out(stamp, th, D, [x for x in boxes if x is not None]), th, D, stamp, T, "exact")
    st(S0, [a, b])
    assert len(tr.tracks) == 2
    xa = {t: tr.tracks[t]["x"].copy() for t in tr.tracks}
    targets, un, _ = st(S0 + 300_000_000, [np.array([5.0, 0.0, 0.2])])     # iki kazazedenin arasinda tek gozlem
    assert any(u["reason"] == "ambiguous_between_close_targets" for u in un)
    assert all(np.allclose(tr.tracks[t]["x"], xa[t]) for t in xa)        # hicbir hedef surulenmedi


def test_map_position_uses_time_synced_tf():
    trt = TrackedGroundRuntime.__new__(TrackedGroundRuntime)
    trt.cfg = copy.deepcopy(CFG)
    trt.tracker = new_tracker()
    trt.pose_mode = "odometry"
    tr = trt.tracker
    # map -> odom: t=S0'da (10, 5), yaw 90 derece; t=S0+1s'de (12, 5)
    trt.add_transform(S0, "map", "rescue_ugv/odom", (10.0, 5.0, 0.0), (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)))
    trt.add_transform(S0 + 1_000_000_000, "map", "rescue_ugv/odom", (12.0, 5.0, 0.0),
                      (0, 0, math.sin(math.pi / 4), math.cos(math.pi / 4)))
    p = np.array([4.0, 0.0, 0.2])
    targets, _, _ = step(tr, S0 + 500_000_000, pose(0, 0, 0), [p], rgb=True)
    m = targets[0]["position_map_m"]
    assert m["frame_id"] == "map" and m["tf_lookup"] == "interpolated"
    xo = tr.tracks["T0001"]["x"]
    assert abs(m["xyz_m"][0] - (11.0 - xo[1])) < 0.01 and abs(m["xyz_m"][1] - (5.0 + xo[0])) < 0.01
    assert m["horizontal_95_radius_m"] > targets[0]["position"]["estimated_center"]["odom"]["horizontal_95_radius_m"]
    assert targets[0]["calibration"]["map_available"] is True
    # TF yoksa map konumu yok, neden raporlanir
    tr2 = new_tracker()
    t2, _, _ = step(tr2, S0, pose(0, 0, 0), [p], rgb=True)
    assert t2[0]["position_map_m"] is None and t2[0]["calibration"]["map_tf_lookup_at_sensor_stamp"] == "no_odometry"


def test_approach_calibration_applied():
    c = copy.deepcopy(CFG)
    c["approach"]["v6"]["enabled"] = False            # V5 kalibrasyon yolu (V6'da etkin degil) ayri denetlenir
    c["approach"]["calibration"] = {"center_distance_bias_m": 0.2, "sigma_a_m": 0.05, "sigma_b_per_m": 0.0}
    tr = GroundTargetTracker(c)
    p = np.array([2.3 + 0.36 * 0, 0.0, 0.2])
    T = pose(0, 0, 0)
    for k in range(12):
        targets, _, _ = step(tr, S0 + k * 200_000_000, T, [p], rgb=True)
    a = targets[0]["approach"]["center_distance_horizontal_m"]
    assert a["calibration_applied"] and abs(a["median"] - (a["median_uncorrected"] - 0.2)) < 1e-3


@pytest.fixture(scope="module")
def trt():
    return TrackedGroundRuntime(ROOT / "tracking_config.json")


def test_v2_output_unchanged_and_json(trt):
    rgb = np.full((240, 320, 3), 128, np.uint8)
    th = np.full((240, 320), 29315, np.uint16)
    th[100:110, 150:180] = 30800
    D = np.full((240, 320), 8.0, np.float32)
    st = {"rgb": S0, "thermal": S0, "depth": S0}
    ref = trt.rt.infer("ground", S0, rgb=rgb, thermal=th, depth=D, sensor_stamps_ns=st, profile="validation")
    trt.add_odometry(S0 - 10_000_000, "rescue_ugv/odom", "rescue_ugv/chassis", (0, 0, 0), (0, 0, 0, 1))
    trt.add_odometry(S0 + 40_000_000, "rescue_ugv/odom", "rescue_ugv/chassis", (0.02, 0, 0), (0, 0, 0, 1))
    out = trt.step(S0, rgb=rgb, thermal=th, depth=D, sensor_stamps_ns=st)
    for k, v in ref.items():
        if k == "latency_ms":
            assert set(out[k]) == set(v)
            continue
        assert out[k] == v, k
    assert set(out) - set(ref) == {"targets", "untracked_observations", "tracking"}
    assert out["tracking"]["pose_lookup"] == "interpolated" and out["tracking"]["motion_authorized"] is False
    assert out["targets"][0]["state"] == "THERMAL_ONLY"
    prt.to_json(out)


def test_states_are_from_allowed_set():
    assert STATES == ("THERMAL_ONLY", "RGB_THERMAL", "MULTI_OBSERVATION_CONFIRMED", "LOST_TEMPORARY", "EXPIRED")


# ================================================================ V4: robot merkezine gore konum / mesafe
def test_robot_center_position_and_distance():
    tr = new_tracker()
    T = pose(1.0, -2.0, 0.4)                       # robot odom'da (1,-2), 0.4 rad donuk
    p = np.array([5.0, -0.5, 0.2])
    targets, _, _ = step(tr, S0, T, [p])
    t = targets[0]
    cb = t["position"]["estimated_center"]["base"]
    assert cb["frame_id"] == "rescue_ugv/chassis"
    truth = base_truth(T, p)
    est = np.array(cb["xyz_m"])
    assert np.hypot(*(est[:2] - truth[:2])) < 0.3
    assert abs(cb["robot_center_horizontal_distance_m"] - math.hypot(*truth[:2])) < 0.3
    assert abs(cb["robot_center_horizontal_distance_m"] - math.hypot(*est[:2])) < 2e-3
    assert abs(cb["robot_center_distance_m"] - float(np.linalg.norm(est))) < 2e-3
    d = t["distance"]
    assert d["robot_center_frame_id"] == "rescue_ugv/chassis"
    assert d["robot_center_to_estimated_center_horizontal_m"] == cb["robot_center_horizontal_distance_m"]
    sb = t["position"]["measured_surface"]["base"]
    assert sb["measured_this_frame"] and d["robot_center_to_measured_surface_m"] == sb["robot_center_distance_m"]
    # base kovaryansi ayni belirsizligin donusumu: iz (trace) cercevelerden bagimsiz
    Co = np.array(t["position"]["estimated_center"]["odom"]["covariance_m2"])
    Cb = np.array(cb["covariance_m2"])
    assert abs(np.trace(Co) - np.trace(Cb)) < 1e-3


def test_robot_center_is_rigid_transform_of_camera_estimate():
    tr = new_tracker()
    T = pose(0, 0, 0)
    targets, _, _ = step(tr, S0, T, [np.array([3.0, 0.4, 0.2])])
    t = targets[0]
    pc = np.array(t["position"]["estimated_center"]["camera"]["xyz_m"])
    pb = np.array(t["position"]["estimated_center"]["base"]["xyz_m"])
    assert np.allclose(tr.T_base_cam[:3, :3] @ pc + tr.T_base_cam[:3, 3], pb, atol=2e-3)


def test_robot_center_distance_updates_while_robot_moves():
    tr = new_tracker()
    p = np.array([6.0, 0.0, 0.2])
    for k in range(5):
        T = pose(0.8 * k, 0.0, 0.0)
        targets, _, _ = step(tr, S0 + k * 500_000_000, T, [p])
        d = targets[0]["distance"]["robot_center_to_estimated_center_horizontal_m"]
        assert targets[0]["target_id"] == "T0001"
        assert abs(d - (6.0 - 0.8 * k)) < 0.3


def test_untracked_observation_has_robot_center_surface():
    tr = new_tracker()
    th, D, _ = render(tr, pose(0, 0, 0), [np.array([4.0, 0, 0.2])])
    _, un, _ = tr.update(v2_out(S0, th, D), th, D, S0, None, "no_odometry")
    assert un[0]["surface_base"]["frame_id"] == "rescue_ugv/chassis"
    assert abs(un[0]["surface_base"]["robot_center_horizontal_distance_m"] - (4.0 - 0.15)) < 0.3


# ================================================================ V4: birden fazla kazazede, sicak cevre nesnesi
def test_three_victims_same_frame_distinct_ids_while_moving():
    tr = new_tracker()
    pts = [np.array([7.0, 2.0, 0.2]), np.array([7.0, 0.0, 0.2]), np.array([7.0, -2.0, 0.2])]
    seen = {}
    for k in range(5):
        targets, _, _ = step(tr, S0 + k * 500_000_000, pose(0.3 * k, 0.05 * k, 0.02 * k), pts)
        assert len(targets) == 3
        for t in targets:
            y = t["position"]["estimated_center"]["odom"]["xyz_m"][1]
            seen.setdefault(int(round(y / 2.0)), set()).add(t["target_id"])
    assert sorted(seen) == [-1, 0, 1] and all(len(v) == 1 for v in seen.values())
    assert len(set.union(*seen.values())) == 3


def test_hot_object_outside_human_band_creates_no_target():
    tr = new_tracker()
    for temp in (32000, 33500):                    # 320 K, 335 K (insan bandi 300-318 K disi)
        targets, un, _ = step(tr, S0, pose(0, 0, 0), [np.array([5.0, 0.0, 0.2])], temp_ck=temp)
        assert targets == [] and un == []
        tr = new_tracker()


# ================================================================ V4: geometrik uygunluk
def test_large_warm_region_is_geometry_implausible():
    tr = new_tracker()
    T = pose(0, 0, 0)
    th, D, _ = render(tr, T, [np.array([6.0, 0.0, 0.2])], size=(3.0, 0.35))      # 3 m genis sicak yuzey
    targets, un, _ = tr.update(v2_out(S0, th, D), th, D, S0, T, "exact")
    assert targets == [] and un[0]["reason"] == "geometry_implausible_for_human"
    assert un[0]["geometry"]["plausible_for_human"] is False and un[0]["geometry"]["extent_max_m"] > 2.2


def test_human_sized_region_is_geometry_plausible():
    tr = new_tracker()
    targets, _, _ = step(tr, S0, pose(0, 0, 0), [np.array([6.0, 0.0, 0.2])])
    assert targets[0]["image"]["geometry"]["plausible_for_human"] is True


# ================================================================ V4: 1,8-2 m yaklasma dogrulamasi
def approach_run(dist, n=12, dt=0.2, rgb=True, move=0.0, **over):
    tr = new_tracker(**over)
    # V4/V5 karar mantigi testleri: V6 govde modeli ve V6 varis yolu kapali (V6 icin ayri testler asagida)
    tr.cfg["body_model"]["enabled"] = False
    tr.cfg["approach"]["v6"]["enabled"] = False
    tr.cfg["approach"]["content_repeat_policy"] = "v5"
    # V4 karar mantigi testleri: sentetik veride sistematik sapma yok -> V5 kalibrasyonu (sim sapmasi) uygulanmaz.
    # Kalibrasyon ayrica test_approach_calibration_applied ile denetlenir.
    tr.cfg["approach"].pop("calibration", None)
    tr.appr.ac = tr.cfg["approach"]
    p = np.array([dist, 0.0, 0.2])
    for k in range(n):
        targets, _, _ = step(tr, S0 + int(k * dt * 1e9), pose(move * k, 0, 0), [p], rgb=rgb)
    return targets[0]


def test_approach_in_band_but_uncertain_is_not_arrival():
    t = approach_run(1.9)
    a = t["approach"]
    assert all(a["criteria"].values())
    assert abs(a["center_distance_horizontal_m"]["median"] - 1.9) < 0.15
    assert a["arrival_verified"] is False and a["status"] == "IN_BAND_UNCERTAIN"
    assert a["center_distance_horizontal_m"]["sigma_total_m"] >= 0.25        # merkez modeli tabani
    assert a["nearest_surface_distance_horizontal_m"]["median"] < a["center_distance_horizontal_m"]["median"]
    assert a["motion_authorized"] is False and t["motion_authorized"] is False


def test_approach_verified_only_when_uncertainty_fits_band():
    t = approach_run(1.9, observation__center_sigma_full_m=0.02, observation__center_sigma_partial_m=0.02)
    assert t["approach"]["status"] == "ARRIVAL_VERIFIED" and t["approach"]["arrival_verified"] is True


def test_approach_out_of_band_and_moving_and_thermal_only():
    assert approach_run(1.5)["approach"]["criteria"]["median_distance_in_band"] is False
    assert approach_run(2.4)["approach"]["criteria"]["median_distance_in_band"] is False
    a = approach_run(2.3, move=0.03)["approach"]                         # robot 0.03 m/kare ilerliyor
    assert a["criteria"]["robot_stationary"] is False and a["arrival_verified"] is False
    a = approach_run(1.9, rgb=False)["approach"]                         # yalniz termal+derinlik
    assert a["criteria"]["min_multimodal_observations"] is False and a["arrival_verified"] is False


def test_approach_needs_twelve_frames_and_two_seconds():
    a = approach_run(1.9, n=8)["approach"]
    assert a["criteria"]["distinct_stamps"] is False
    a = approach_run(1.9, n=12, dt=0.1)["approach"]                      # 12 kare, 1.1 s
    assert a["criteria"]["min_duration_s"] is False


def test_duplicate_frames_do_not_fill_approach_window():
    tr = new_tracker()
    p = np.array([1.9, 0.0, 0.2])
    for k in range(6):
        step(tr, S0 + k * 200_000_000, pose(0, 0, 0), [p], rgb=True, content=("u", k))
    for k in range(6):                                                   # ayni kare tekrar
        targets, _, info = step(tr, S0 + 5 * 200_000_000, pose(0, 0, 0), [p], rgb=True, content=("u", 5))
    assert targets[0]["approach"]["window"]["frames"] == 6


# ================================================================ V4: odometri / koordinat duzeltmesi
def test_id_kept_after_odometry_jump():
    tr = new_tracker()
    p = np.array([6.0, 0.5, 0.2])
    jump = make_T(rpy_to_matrix(0, 0, math.radians(5)), np.array([0.3, -0.2, 0.0]))
    ids = set()
    for k in range(10):
        T = pose(0.2 * k, 0, 0)
        Tin = T if k < 5 else jump @ T                                   # 5. kareden sonra odometride sicrama
        th, D, _ = render(tr, T, [p])                                    # sensor gercek pozdan
        targets, _, _ = tr.update(v2_out(S0 + k * 500_000_000, th, D), th, D, S0 + k * 500_000_000, Tin, "exact")
        ids |= {t["target_id"] for t in targets}
    assert ids == {"T0001"}


# ================================================================ uyumluluk: rescue_verify_observer.py degistirilmeden
OBSERVER = Path(os.environ.get("RESCUE_OBSERVER", ROOT.parent / "rescue_global_final" / "rescue_verify_observer.py"))
COMPAT_RUN = ROOT / "data" / "sim_W1_B_victims"


def _fake_ros(run, cfg):
    """rclpy / sensor_msgs / tf2 yerine kayittan mesaj veren en kucuk sahte katman (yalnizca bu test)."""
    import types
    from types import SimpleNamespace as NS
    from victim_localizer import _R_LO
    from scipy.spatial.transform import Rotation
    frames = [json.loads(l) for l in open(run / "frames.jsonl")]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    cam, fr = cfg["camera"], cfg["frames"]
    fx, fy, cx, cy = cam["intrinsics_fx_fy_cx_cy"]

    def stamp(ns):
        return NS(sec=ns // 10**9, nanosec=ns % 10**9)

    def image(arr, enc, ns):
        a = np.ascontiguousarray(arr)
        h, w = a.shape[:2]
        return NS(header=NS(stamp=stamp(ns), frame_id="rescue_ugv/chassis/front_camera"), width=w, height=h,
                  encoding=enc, is_bigendian=0, step=a.nbytes // h, data=a.tobytes())

    info = NS(header=NS(stamp=stamp(0), frame_id="rescue_ugv/chassis/front_camera"), width=320, height=240,
              k=[fx, 0, cx, 0, fy, cy, 0, 0, 1])
    queue = []
    for t in ("rgb", "thermal", "depth"):
        queue.append(("info", t, info))
    oi = 0
    for m in frames:
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            tf = NS(header=NS(stamp=stamp(o["stamp_ns"]), frame_id=o["frame_id"]), child_frame_id=o["child_frame_id"],
                    transform=NS(translation=NS(x=o["xyz"][0], y=o["xyz"][1], z=o["xyz"][2]),
                                 rotation=NS(x=o["quat_xyzw"][0], y=o["quat_xyzw"][1], z=o["quat_xyzw"][2],
                                             w=o["quat_xyzw"][3])))
            queue.append(("tf", None, NS(transforms=[tf])))
            oi += 1
        rgb, th, d = prt.load_npz_triplet(run / m["file"])
        queue += [("img", "rgb", image(rgb, "rgb8", s)), ("img", "thermal", image(th, "mono16", s)),
                  ("img", "depth", image(d, "32FC1", s))]
    subs = {}
    R = rpy_to_matrix(*cam["base_from_camera_rpy_rad"]) @ _R_LO
    q = Rotation.from_matrix(R).as_quat()
    p = cam["base_from_camera_xyz_m"]

    class Node:
        def create_subscription(self, typ, topic, cb, qos):
            subs[topic] = cb

        def destroy_node(self):
            pass

    def spin_once(node, timeout_sec=0):
        for _ in range(8):
            if not queue:
                return
            kind, k, msg = queue.pop(0)
            if kind == "info":
                subs[{"rgb": "/rescue_ugv/camera", "thermal": "/rescue_ugv/thermal",
                      "depth": "/rescue_ugv/depth"}[k] + "/camera_info"](msg)
            elif kind == "tf":
                subs["/tf"](msg)
            else:
                subs[{"rgb": "/rescue_ugv/camera", "thermal": "/rescue_ugv/thermal", "depth": "/rescue_ugv/depth"}[k]](msg)

    class Buffer:
        def lookup_transform(self, target, source, t):
            assert target == fr["base_frame_id"] and source == fr["optical_frame_id"]
            return NS(transform=NS(translation=NS(x=p[0], y=p[1], z=p[2]), rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3])))

    mods = {
        "rclpy": types.ModuleType("rclpy"), "rclpy.qos": types.ModuleType("rclpy.qos"),
        "rclpy.time": types.ModuleType("rclpy.time"), "sensor_msgs": types.ModuleType("sensor_msgs"),
        "sensor_msgs.msg": types.ModuleType("sensor_msgs.msg"), "tf2_msgs": types.ModuleType("tf2_msgs"),
        "tf2_msgs.msg": types.ModuleType("tf2_msgs.msg"), "tf2_ros": types.ModuleType("tf2_ros")}
    r = mods["rclpy"]
    r.init, r.ok, r.try_shutdown = (lambda: None), (lambda: bool(queue)), (lambda: None)
    r.create_node, r.spin_once = (lambda name: Node()), spin_once
    mods["rclpy.qos"].QoSProfile = lambda **kw: kw
    mods["rclpy.qos"].ReliabilityPolicy = NS(BEST_EFFORT=1)
    mods["rclpy.qos"].DurabilityPolicy = NS(VOLATILE=2)
    mods["rclpy.time"].Time = lambda *a, **k: 0
    mods["sensor_msgs.msg"].Image, mods["sensor_msgs.msg"].CameraInfo = object, object
    mods["tf2_msgs.msg"].TFMessage = object
    mods["tf2_ros"].Buffer = Buffer
    mods["tf2_ros"].TransformListener = lambda *a, **k: None
    mods["tf2_ros"].TransformException = RuntimeError
    return mods


@pytest.mark.skipif(not OBSERVER.exists() or not (COMPAT_RUN / "frames.jsonl").exists(),
                    reason="rescue_verify_observer.py veya data/sim_W1_B_victims yok")
def test_unmodified_observer_runs_with_this_module(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    import importlib.util
    mods = _fake_ros(COMPAT_RUN, CFG)
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    spec = importlib.util.spec_from_file_location("rescue_verify_observer_under_test", OBSERVER)
    obs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obs)
    from victim_tracker import TrackedGroundRuntime as TGR
    assert obs.MODEL_SHA == TGR(ROOT / "tracking_config.json").rt.model_info()["ground"]["sha256"]
    out = tmp_path / "ground"
    monkeypatch.setattr(sys, "argv", ["observer", "--out", str(out), "--live-feed", str(tmp_path / "feed.json"),
                                      "--frames", "12", "--timeout", "60", "--runtime", str(ROOT)])
    rc = obs.main()
    rep = json.loads((out / "GROUND_LIVE_REPORT.json").read_text())
    assert rc == 0 and rep["status"] == "GROUND_LIVE_COMPLETE" and rep["error"] is None, rep["error"]
    assert rep["completed"] == 12 and rep["camera_metadata_checked"]
    last = rep["samples"][-1]["result"]
    assert last["tracking"]["schema_version"] == "rescue_target_tracking_v3"
    assert all("approach" in t and "base" in t["position"]["estimated_center"] for t in last["targets"])


# ================================================================ kayitli simulasyon: V3 ile aynilik
def _untracked_reason_changes(o4, o3):
    """V4 geometrik kural yalnizca hedefe donusmeyen gozlemlerin nedenini degistirebilir."""
    r4 = [u["reason"] for u in o4["untracked_observations"]]
    r3 = [u["reason"] for u in o3["untracked_observations"]]
    return sum(1 for a, b in zip(r4, r3) if a != b) + abs(len(r4) - len(r3))


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in NEW_KEYS and k not in LATENCY_KEYS and k != "reason"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _feed(run, trts, stride=1):
    frames = [json.loads(l) for l in open(run / "frames.jsonl")][::stride]
    odo = [json.loads(l) for l in open(run / "odometry.jsonl")]
    oi = 0
    for m in frames:
        s = m["stamp_ns"]
        while oi < len(odo) and odo[oi]["stamp_ns"] <= s + 60_000_000:
            o = odo[oi]
            for t in trts:
                t.add_odometry(o["stamp_ns"], o["frame_id"], o["child_frame_id"], o["xyz"], o["quat_xyzw"])
            oi += 1
        rgb, th, d = prt.load_npz_triplet(run / m["file"])
        yield m, (rgb, th, d), [t.step(s, rgb=rgb, thermal=th, depth=d, sensor_stamps_ns=m["sensor_stamps_ns"])
                                for t in trts]


def _v3_runtime(v3_dir, rt):
    import importlib.util
    spec = importlib.util.spec_from_file_location("target_tracker_v3", Path(v3_dir) / "target_tracker.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TrackedGroundRuntime(Path(v3_dir) / "tracking_config.json", runtime=rt)


SIM_RAW, V3_DIR = os.environ.get("RESCUE_SIM_RAW"), os.environ.get("RESCUE_V3_DIR")


@pytest.mark.skipif(not (SIM_RAW and V3_DIR), reason="RESCUE_SIM_RAW ve RESCUE_V3_DIR verilmedi")
def test_recorded_runs_identical_to_v3():
    runs = sorted(p for p in Path(SIM_RAW).iterdir() if (p / "frames.jsonl").exists())
    assert runs
    for run in runs:
        a = TrackedGroundRuntime(ROOT / "tracking_config.json")
        b = _v3_runtime(V3_DIR, a.rt)
        for m, _, (o4, o3) in _feed(run, [a, b]):
            assert _strip(o4) == _strip(o3), (run.name, m["stamp_ns"])
            for u4, u3 in zip(o4["untracked_observations"], o3["untracked_observations"]):
                assert u4["reason"] == u3["reason"] or u4["reason"] == "geometry_implausible_for_human"


# ================================================================ simulasyon sonuc raporu
def sim_report(raw, v3_dir, stride=1):
    sys.path.insert(0, str(Path(v3_dir) / "sim_test" / "tools"))
    import geom3  # noqa: E402
    from evaluate import box_match, gt_visibility  # noqa: E402
    res, all_pos, all_dist = [], [], []
    for run in sorted(p for p in Path(raw).iterdir() if (p / "frames.jsonl").exists()):
        gt = json.load(open(run / "ground_truth.json"))
        gtf = {f["stamp_ns"]: f for f in gt["frames"]}
        victims = {v["id"]: v for v in gt["victims"]}
        a = TrackedGroundRuntime(ROOT / "tracking_config.json")
        b = _v3_runtime(v3_dir, a.rt)
        n, same, diffs, reason_changes = 0, 0, [], 0
        pos_err, dist_err, rigid_err, n_obs = [], [], [], 0
        for m, (rgb, th, d), (o4, o3) in _feed(run, [a, b], stride):
            n += 1
            reason_changes += _untracked_reason_changes(o4, o3)
            if _strip(o4) == _strip(o3):
                same += 1
            elif len(diffs) < 5:
                diffs.append(m["stamp_ns"])
            fr = gtf[m["stamp_ns"]]
            D = d.astype(np.float64)
            D[~np.isfinite(D) | (D <= 0)] = np.nan
            vis = gt_visibility(th, D, fr, gt["victims"])
            cx, cy, cyaw = fr["chassis_xy_yaw"]
            c, s = math.cos(cyaw), math.sin(cyaw)
            for t in o4["targets"]:
                if not (t["observed_this_frame"] and t["image"] is not None):
                    continue
                vm = box_match(tuple(t["image"]["bbox_uv"]), vis)
                if vm is None:
                    continue
                n_obs += 1
                g = victims[vm]["center"]
                gx, gy = g[0] - cx, g[1] - cy
                gb = np.array([c * gx + s * gy, -s * gx + c * gy])           # gercek merkez, base (yatay)
                eb = np.array(t["position"]["estimated_center"]["base"]["xyz_m"][:2])
                pos_err.append(float(np.linalg.norm(eb - gb)))
                dist_err.append(abs(t["distance"]["robot_center_to_estimated_center_horizontal_m"]
                                    - float(np.linalg.norm(gb))))
                pc = np.array(t["position"]["estimated_center"]["camera"]["xyz_m"])
                pb = a.tracker.T_base_cam[:3, :3] @ pc + a.tracker.T_base_cam[:3, 3]
                rigid_err.append(float(np.linalg.norm(pb - np.array(t["position"]["estimated_center"]["base"]["xyz_m"]))))
        q = (lambda v: {"n": len(v), "median": round(float(np.median(v)), 3), "p90": round(float(np.percentile(v, 90)), 3),
                        "max": round(float(np.max(v)), 3)} if v else {"n": 0})
        r = {"run": run.name, "frames": n, "identical_to_v3_frames": same, "first_differing_stamps": diffs,
             "untracked_reason_changed_to_geometry": reason_changes,
             "matched_target_observations": n_obs,
             "robot_center_horizontal_position_error_m": q(pos_err),
             "robot_center_horizontal_distance_error_m": q(dist_err),
             "base_vs_camera_rigid_transform_max_m": round(max(rigid_err), 4) if rigid_err else None}
        print(json.dumps(r), flush=True)
        res.append(r)
        all_pos += pos_err
        all_dist += dist_err
    return {"stride": stride, "runs": res,
            "total_frames": sum(r["frames"] for r in res),
            "total_identical_to_v3": sum(r["identical_to_v3_frames"] for r in res),
            "total_untracked_reason_changes": sum(r["untracked_reason_changed_to_geometry"] for r in res),
            "all_runs_robot_center_horizontal_position_error_m": q(all_pos),
            "all_runs_robot_center_horizontal_distance_error_m": q(all_dist),
            "note": "Gercek poz yalnizca bu degerlendirmede kullanildi. Konum hatasi: base cercevesinde yatay; "
                    "kazazede merkezi = ayak-bas orta noktasi (sim_test/tools/scene_geom.py victim_gt)."}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-raw", required=True)
    ap.add_argument("--v3-dir", required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rep = sim_report(a.sim_raw, a.v3_dir, a.stride)
    Path(a.out).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print("identical", rep["total_identical_to_v3"], "/", rep["total_frames"])


if __name__ == "__main__":
    main()


# ================================================================ V5 IHA (map izdusumu; model gerektirmez)
def _aerial_loc():
    from aerial_cascade import AerialLocalizer
    c = json.loads((ROOT / "aerial_cascade_config.json").read_text(encoding="utf-8"))
    return AerialLocalizer(c), c


def test_aerial_map_projection_static_camera():
    loc, c = _aerial_loc()
    st = c["localization"]["static_tf_map_from_optical"]
    loc.set_static_transform(st["xyz"], st["quat_xyzw"])
    p, why = loc.locate(1, 319.5, 319.5, 30.0)          # goruntu merkezi -> kameranin altindaki zemin
    assert why == "static" and abs(p["xyz_m"][0]) < 1e-6 and abs(p["xyz_m"][1]) < 1e-6 and abs(p["xyz_m"][2]) < 1e-6
    f = c["localization"]["intrinsics_fx_fy_cx_cy"][0]
    p, _ = loc.locate(1, 319.5 + f * 2 / 30, 319.5 - f * 1 / 30, 30.0)   # sag = -y, yukari = +x
    assert abs(p["xyz_m"][0] - 1.0) < 1e-3 and abs(p["xyz_m"][1] + 2.0) < 1e-3
    g, _ = loc.locate(1, 319.5 + f * 2 / 30, 319.5 - f * 1 / 30, None)  # derinlik yok -> zemin duzlemi
    assert g["range_source"] == "ground_plane" and abs(g["xyz_m"][0] - 1.0) < 1e-3
    assert g["horizontal_95_radius_m"] >= p["horizontal_95_radius_m"]


def test_aerial_map_projection_uses_time_synced_tf():
    loc, c = _aerial_loc()
    q = c["localization"]["static_tf_map_from_optical"]["quat_xyzw"]
    loc.add_transform(1_000_000_000, "map", "aerial_recon/sensor_link/aerial_rgb_optical", (0.0, 0.0, 30.0), q)
    loc.add_transform(1_200_000_000, "map", "aerial_recon/sensor_link/aerial_rgb_optical", (2.0, 0.0, 30.0), q)
    p, why = loc.locate(1_100_000_000, 319.5, 319.5, 30.0)
    assert why == "interpolated" and abs(p["xyz_m"][0] - 1.0) < 1e-6
    p, why = loc.locate(5_000_000_000, 319.5, 319.5, 30.0)
    assert p is None and why == "stamp_after_latest_odometry"


def _depth_pair_frame(tr, stamp, gap_depth=True):
    """Tek sicak bolge, tek RGB kutusu: solda 5.0 m'de, sagda (bitisik) 6.3 m'de iki govde (gap_depth=True);
    gap_depth=False: ayni genislikte tek govde, derinlik 5.0 -> 6.3 m surekli (uc uca gorulen yatan insan)."""
    H, W = tr.H, tr.W
    th = np.full((H, W), 29315, np.uint16)
    D = np.full((H, W), 25.0, np.float32)
    th[125:140, 120:180] = 30800
    if gap_depth:
        D[125:140, 120:150] = 5.0
        D[125:140, 150:180] = 6.3
    else:
        D[125:140, 120:180] = np.linspace(5.0, 6.3, 60)[None, :]
    return v2_out(stamp, th, D, [(120, 125, 179, 139)]), th, D


def test_one_warm_region_two_depths_is_split_v5():
    tr = new_tracker(v5__split_3d_enabled=True)          # 3B bolme varsayilanda kapali (rapor: denemeler)
    out, th, D = _depth_pair_frame(tr, S0)
    targets, _, _ = tr.update(out, th, D, S0, pose(0, 0, 0), "exact")
    assert len(targets) == 2
    assert {t["image"]["split"] for t in targets} == {"rgb_box_split_by_3d_gap"}


def test_one_continuous_body_is_not_split_v5():
    tr = new_tracker(v5__split_3d_enabled=True)
    out, th, D = _depth_pair_frame(tr, S0, gap_depth=False)
    targets, _, _ = tr.update(out, th, D, S0, pose(0, 0, 0), "exact")
    assert len(targets) == 1 and targets[0]["image"]["split"] is None


def test_3d_split_disabled_by_default():
    tr = new_tracker()
    out, th, D = _depth_pair_frame(tr, S0)
    targets, _, _ = tr.update(out, th, D, S0, pose(0, 0, 0), "exact")
    assert len(targets) == 1



# ================================================================ V6: varis dogrulamasi ve govde merkezi
BM = CFG["body_model"]


def _lying_side(tr, T, c, temp_ck=30800):
    """Yandan gorulen yatan govde: merkez c (odom), eksen kameraya dik; gorunen yuzey merkezden W/2 onde,
    boy L, yukseklik ~0.37 m. Sicak dikdortgen + sabit derinlik (yuzey)."""
    H, W = tr.H, tr.W
    th = np.full((H, W), 29315, np.uint16)
    D = np.full((H, W), 25.0, np.float32)
    T_oc = T @ tr.T_base_cam
    pc = np.linalg.solve(T_oc, np.append(c, 1.0))[:3]
    z = pc[2] - BM["width_m"] / 2.0
    u, v = tr.fx * pc[0] / z + tr.cx, tr.fy * pc[1] / z + tr.cy
    hw = BM["length_m"] * tr.fx / z / 2
    top_v = tr.fy * (pc[1] - (0.37 - 0.2)) / z + tr.cy        # ust yukseklik ~0.37 m (merkez z 0.2)
    bot_v = tr.fy * (pc[1] + 0.2) / z + tr.cy
    x0, x1, y0, y1 = int(u - hw), int(u + hw), int(top_v), int(bot_v)
    th[y0:y1 + 1, x0:x1 + 1] = temp_ck
    D[y0:y1 + 1, x0:x1 + 1] = z
    return th, D, (x0, y0, x1, y1)


def _v6_run(d, n_unique=2, n_repeat=12, move_during_repeat=0.0, dt=0.2):
    tr = new_tracker()
    c = np.array([d, 0.0, 0.2])                     # base orijinine (robot merkezi) uzaklik d
    k = 0
    for j in range(3):                              # hedef once uzaktan (tam gorunur) gorulur, robot yaklasir
        T = pose(-0.9 + 0.2 * j, 0.0, 0.0)
        th, D, box = _lying_side(tr, T, c)
        tr.update(v2_out(S0 + k, th, D, [box]), th, D, S0 + k, T, "exact", content_hash=("far", j))
        k += int(dt * 1e9)
    for i in range(n_unique + n_repeat):
        T = pose(0.0 if i < n_unique else move_during_repeat * (i - n_unique + 1), 0.0, 0.0)
        if i < n_unique:
            th, D, box = _lying_side(tr, pose(0, 0, 0.0), c)
            th = th.copy()
            th[0, i] = 29316                                            # benzersiz icerik (gorunmez piksel farki)
            frame = (v2_out(S0 + k, th, D, [box]), th, D)
            h = ("content", i)
        else:
            h = ("content", n_unique - 1)                               # ayni icerik, yeni zaman damgasi
        o, thh, DD = frame
        o = dict(o, sensor_stamps_ns={"rgb": S0 + k, "thermal": S0 + k, "depth": S0 + k})
        targets, _, info = tr.update(o, thh, DD, S0 + k, T, "exact", content_hash=h)
        k += int(dt * 1e9)
    return targets, info


def test_v6_body_center_side_view_is_accurate():
    tr = new_tracker()
    c = np.array([1.9, 0.0, 0.2])
    th, D, box = _lying_side(tr, pose(0, 0, 0), c)
    obs = tr.ver.observations(v2_out(S0, th, D, [box]), th, D)
    cb, _ = tr.loc.base_from_camera(obs[0].center_c, obs[0].cov_center_c)
    assert obs[0].center_model["mode"] == "full_length"
    assert abs(math.hypot(cb[0], cb[1]) - 1.9) < 0.03


def test_v6_arrival_verified_in_band_with_stationary_repeats():
    t, info = _v6_run(1.9)
    a = t[0]["approach"]
    assert a["status"] == "ARRIVAL_VERIFIED", a
    assert a["window"]["content_repeat_observations"] >= 10 and a["window"]["unique_content_observations"] <= 2
    s = a["center_distance_horizontal_m"]
    assert s["sigma_total_m"] >= s["sigma_fused_m"]          # tekrarlar araligi daraltmaz
    assert info.get("content_repeat") == "STATIONARY_REPEAT"


def test_v6_out_of_band_stop_is_not_arrival():
    for d in (2.3, 1.6):
        t, _ = _v6_run(d)
        assert t[0]["approach"]["arrival_verified"] is False
        assert t[0]["approach"]["status"] == "NOT_IN_BAND_OR_INSUFFICIENT"


def test_v6_band_edge_is_uncertain_not_verified():
    t, _ = _v6_run(1.83)
    a = t[0]["approach"]
    assert a["arrival_verified"] is False and a["status"] in ("IN_BAND_UNCERTAIN", "NOT_IN_BAND_OR_INSUFFICIENT")


def test_v6_frozen_sensor_while_moving_blocks_arrival():
    t, info = _v6_run(1.9, move_during_repeat=0.05)
    a = t[0]["approach"]
    assert info.get("content_repeat") == "FROZEN_SENSOR"
    assert a["arrival_verified"] is False and a["criteria"]["sensor_not_frozen"] is False


def test_v6_moving_robot_is_not_arrival():
    tr = new_tracker()
    c = np.array([2.3, 0.0, 0.2])
    for i in range(14):
        T = pose(0.03 * i, 0.0, 0.0)                     # hareket halinde, banda giriyor
        th, D, box = _lying_side(tr, T, c)
        t, _, _ = tr.update(v2_out(S0 + i * 200_000_000, th, D, [box]), th, D, S0 + i * 200_000_000, T, "exact",
                            content_hash=("c", i))
    a = t[0]["approach"]
    assert a["arrival_verified"] is False and a["criteria"]["robot_stationary"] is False


# ================================================================ V6: kimlik, raporlama, harita durumu, boyut uyumu
def _two_sep(tr, T, pts, size=(0.6, 0.35)):
    th, D, boxes = render(tr, T, pts, size=size)
    return v2_out(0, th, D, [b for b in boxes if b is not None]), th, D


def test_v6_fragments_merge_but_co_observed_pair_does_not():
    tr = new_tracker()
    T = pose(0, 0, 0)
    a = np.array([5.0, 0.0, 0.2])
    # ayni kazazede: bir karede biraz sola, sonraki karede biraz saga kaymis gozlem (birlikte hic gorulmemis)
    for k, p in enumerate((a + [0, 0.0, 0], a + [0, 0.0, 0])):
        th, D, boxes = render(tr, T, [p])
        tr.update(v2_out(S0 + k, th, D, [boxes[0]]), th, D, S0 + k, T, "exact")
    z = tr.tracks["T0001"]["x"].copy()
    young = tr._new_track(z + np.array([0.3, 0.0, 0.0]), np.eye(3) * 0.05, S0 + 5)
    tr._merge_fragments(S0 + 6)
    assert young["id"] not in tr.tracks and young["id"] in tr.tracks["T0001"]["merged_ids"]
    # yan yana iki kazazede ayni karede ayri gozlem -> birlikte gorulmus, birlesmez
    tr2 = new_tracker()
    o, th, D = _two_sep(tr2, T, [np.array([5.0, 0.45, 0.2]), np.array([5.0, -0.45, 0.2])])
    t2, _, _ = tr2.update(dict(o, sensor_stamps_ns={"rgb": S0, "thermal": S0, "depth": S0}), th, D, S0, T, "exact")
    assert len(t2) == 2 and all(t["identity"]["co_observed_with"] for t in t2)


def test_v6_ambiguous_association_needs_verification_and_not_reportable():
    tr = new_tracker()
    T = pose(0, 0, 0)
    a, b = np.array([5.0, 0.6, 0.2]), np.array([5.0, -0.6, 0.2])

    def st(stamp, pts):
        th, D, boxes = render(tr, T, pts, size=(0.6, 0.35))
        return tr.update(v2_out(stamp, th, D, [x for x in boxes if x is not None]), th, D, stamp, T, "exact")
    st(S0, [a, b])
    targets, un, _ = st(S0 + 300_000_000, [np.array([5.0, 0.0, 0.2])])
    assert all(t["identity"]["status"] == "NEEDS_VERIFICATION" for t in targets)
    assert all(t["report"]["reportable"] is False for t in targets)
    assert all("identity_needs_verification" in t["report"]["not_reportable_reasons"] for t in targets)


def test_v6_report_contract_fields_and_liveness_not_claimed():
    t = _hot_small(new_tracker(), (1.7, 0.35))
    assert t["state"] == "MULTI_OBSERVATION_CONFIRMED" and t["report"]["reportable"] is True
    assert t["report"]["report_key"] == t["target_id"]
    assert t["human_liveness"] == "NOT_VERIFIED" and t["report"]["class"] == "PERSON_CANDIDATE_LIVENESS_NOT_VERIFIED"


def test_v6_map_status_missing_stale_unvalidated_valid():
    trt = TrackedGroundRuntime.__new__(TrackedGroundRuntime)
    trt.cfg = copy.deepcopy(CFG)
    trt.tracker = new_tracker()
    trt.pose_mode = "odometry"
    tr = trt.tracker
    p = np.array([4.0, 0.0, 0.2])
    t, _, _ = step(tr, S0, pose(0, 0, 0), [p], rgb=True)
    assert t[0]["position_map_m"] is None and t[0]["calibration"]["map_status"] == "MISSING"
    q = (0, 0, 0, 1)
    trt.add_transform(S0 + 100_000_000, "map", "rescue_ugv/odom", (1.0, 2.0, 0.0), q)
    trt.add_transform(S0 + 300_000_000, "map", "rescue_ugv/odom", (1.0, 2.0, 0.0), q)
    t, _, _ = step(tr, S0 + 200_000_000, pose(0, 0, 0), [p], rgb=True)
    m = t[0]["position_map_m"]
    assert m["map_status"] == "UNVALIDATED" and m["reliable"] is False          # dogrulanmamis SLAM
    trt.set_map_validation(True, "test")
    t, _, _ = step(tr, S0 + 250_000_000, pose(0, 0, 0), [p], rgb=True)
    assert t[0]["position_map_m"]["map_status"] == "VALID" and t[0]["position_map_m"]["reliable"] is True
    t, _, _ = step(tr, S0 + 700_000_000, pose(0, 0, 0), [p], rgb=True)        # son TF 0.4 s once -> eski
    assert t[0]["position_map_m"] is None or t[0]["position_map_m"]["map_status"] == "STALE"
    assert t[0]["calibration"]["map_status"] in ("STALE", "MISSING")


def test_v6_misassociated_measurements_inflate_covariance():
    tr = new_tracker()
    T = pose(0, 0, 0)
    tid = None
    for k in range(8):
        p = np.array([5.0, 0.35 * (1 if k % 2 else -1), 0.2])            # iki farkli noktadan gelen gozlemler
        targets, _, _ = step(tr, S0 + k * 200_000_000, T, [p], rgb=True)
    t = targets[0]
    assert tr.tracks[t["target_id"]]["assoc_spread_m"] is not None and tr.tracks[t["target_id"]]["assoc_spread_m"] > 0.2
    r_spread = t["position"]["estimated_center"]["odom"]["horizontal_95_radius_m"]
    tr2 = new_tracker()
    for k in range(8):
        targets2, _, _ = step(tr2, S0 + k * 200_000_000, T, [np.array([5.0, 0.0, 0.2])], rgb=True)
    assert r_spread > targets2[0]["position"]["estimated_center"]["odom"]["horizontal_95_radius_m"]


def test_v6_body_consistency_rejects_dog_like_accepts_sitting():
    tr = new_tracker()
    ob = Obs()
    ob.bbox, ob.edge, ob.occl, ob.depth_ok = [100, 100, 150, 140], False, False, True
    ob.geom = {"extent_max_m": 0.88, "top_height_above_ground_m": 0.62, "extent_horizontal_m": 0.88}
    tr.ver.v5_flags(ob)
    assert ob.size_check is False                                       # kopek: ust 0.62 m, 0.88 m
    ob.geom = {"extent_max_m": 0.95, "top_height_above_ground_m": 0.95, "extent_horizontal_m": 0.7}
    tr.ver.v5_flags(ob)
    assert ob.size_check is True                                        # oturan
    ob.geom = {"extent_max_m": 0.9, "top_height_above_ground_m": 0.42, "extent_horizontal_m": 0.9}
    tr.ver.v5_flags(ob)
    assert ob.size_check is True                                        # kivrilmis/kisa gorunen yatan
    ob.geom = {"extent_max_m": 0.34, "top_height_above_ground_m": 0.31, "extent_horizontal_m": 0.4}
    tr.ver.v5_flags(ob)
    assert ob.size_check is False                                       # su kabi


def test_v6_two_body_split_along_ray():
    tr = new_tracker()
    H, W = tr.H, tr.W
    th = np.full((H, W), 29315, np.uint16)
    D = np.full((H, W), 25.0, np.float32)
    # bakis dogrultusunda ust uste gorunen iki yatan govde: genis (e_c ~2 m) ve derin (iki ayri derinlik)
    th[114:125, 120:196] = 30800             # ~2.0-2.5 m genislik: tek govdenin kosegeninden (1.93 m) genis
    D[119:125, 120:196] = 5.0                 # yakin govde (ust ~0.34 m)
    D[114:119, 120:196] = 6.3                 # arkadaki govde (ust ~0.5 m)
    out = v2_out(S0, th, D, [(120, 114, 195, 124)])
    obs = tr.ver.observations(out, th, D)
    assert len([o for o in obs if o.rgb]) == 2


def test_v6_aerial_cache_triggers_and_consumable_flag():
    import aerial_cascade as ac

    class FakeRT:
        def __init__(self, cands):
            self.cands = cands
            self.models = {"aerial": type("M", (), {"name": "fake", "sha256": "x"})()}
            self.calls = 0

        def infer(self, src, s, **kw):
            self.calls += 1
            return {"candidates": [dict(c) for c in self.cands], "sensor_status": {"depth": "ok", "thermal": "ok"}}
    cas = ac.AerialCascadeV6.__new__(ac.AerialCascadeV6)
    cas.cfg = json.loads((ROOT / "aerial_cascade_config.json").read_text(encoding="utf-8"))
    cas.v6, cas.cache, cas.next_id, cas.gate = cas.cfg["v6_cache"], [], 1, 15.0
    cas.stats = {"frames": 0, "verify_runs": 0}
    cas.loc = ac.AerialLocalizer(cas.cfg)
    st = cas.cfg["localization"]["static_tf_map_from_optical"]
    cas.loc.set_static_transform(st["xyz"], st["quat_xyzw"])
    c = {"bbox_xyxy": [300, 300, 320, 330], "confidence": 0.6, "priority": 1, "status": "RGB_THERMAL_MATCHED",
         "rgb_support": True, "thermal_candidate": True, "thermal_support": True, "depth_valid": True, "reasons": [],
         "evidence": {"thermal_centroid_uv": [310, 315], "thermal_bbox_xyxy": [300, 300, 320, 330]}}
    cas.scan, cas.verify = FakeRT([c]), FakeRT([c])
    D = np.full((640, 640), 30.0, np.float32)
    T = np.full((640, 640), 30500, np.uint16)
    r1 = cas.step(1_000_000_000, rgb=None, thermal=T, depth=D)
    assert r1["cascade"]["verify_ran"] and "new_candidate" in r1["cascade"]["trigger_reasons"]
    assert r1["candidates"][0]["cascade"]["consumable"] is True
    r2 = cas.step(2_000_000_000, rgb=None, thermal=T, depth=D)            # ayni aday, onbellekten
    assert not r2["cascade"]["verify_ran"] and r2["candidates"][0]["cascade"]["stage"] == "CACHED_VERIFIED_640"
    r3 = cas.step(13_000_000_000, rgb=None, thermal=T, depth=D)           # ttl doldu
    assert r3["cascade"]["verify_ran"] and "verification_expired" in r3["cascade"]["trigger_reasons"]
    cas.verify = FakeRT([])                                              # 640 reddeder
    cas.cache = []
    r4 = cas.step(20_000_000_000, rgb=None, thermal=T, depth=D)
    assert r4["candidates"][0]["cascade"]["stage"] == "REJECTED_640"
    assert r4["candidates"][0]["cascade"]["consumable"] is False
    r5 = cas.step(21_000_000_000, rgb=None, thermal=T, depth=D)
    assert r5["candidates"][0]["cascade"]["stage"] == "CACHED_REJECTED_640" and not r5["candidates"][0]["cascade"]["consumable"]


def test_v6_ground_depth_uses_thermal_pixels_not_box_background_or_occluder():
    tr = new_tracker()
    H, W = tr.H, tr.W
    th = np.full((H, W), 29315, np.uint16)
    D = np.full((H, W), 12.0, np.float32)            # arka plan 12 m
    c = np.array([4.0, 0.0, 0.2])
    T = pose(0, 0, 0)
    th0, D0, box = _lying_side(tr, T, c)
    m = th0 > 30000
    th[m], D[m] = th0[m], D0[m]
    x0, y0, x1, y1 = box
    D[y0:y1 + 1, x0:(x0 + x1) // 2][~m[y0:y1 + 1, x0:(x0 + x1) // 2]] = 2.5   # onde sicak olmayan ortucu (yarim)
    big = (max(0, x0 - 20), max(0, y0 - 15), min(W - 1, x1 + 20), min(H - 1, y1 + 15))   # arka plani da kapsayan kutu
    obs = tr.ver.observations(v2_out(S0, th, D, [big]), th, D)
    o = [o for o in obs if o.rgb][0]
    cb, _ = tr.loc.base_from_camera(o.center_c, o.cov_center_c)
    assert abs(math.hypot(cb[0], cb[1]) - 4.0) < 0.1      # yalniz sicak piksellerin derinligi


def test_v6_aerial_depth_from_thermal_mask_not_box():
    import aerial_cascade as ac
    cas = ac.AerialCascadeV6.__new__(ac.AerialCascadeV6)
    cas.cfg = json.loads((ROOT / "aerial_cascade_config.json").read_text(encoding="utf-8"))
    cas.loc = ac.AerialLocalizer(cas.cfg)
    st = cas.cfg["localization"]["static_tf_map_from_optical"]
    cas.loc.set_static_transform(st["xyz"], st["quat_xyzw"])
    D = np.full((640, 640), 30.0, np.float32)
    T = np.full((640, 640), 29315, np.uint16)
    D[300:330, 300:320] = 22.0                                  # kutunun cogu: ortucu levha (sicak degil)
    T[310:318, 305:312] = 30600                                 # sicak insan pikselleri
    D[310:318, 305:312] = 29.6
    c = {"bbox_xyxy": [300, 300, 320, 330], "evidence": {"thermal_centroid_uv": [308, 314],
                                                         "thermal_bbox_xyxy": [300, 300, 320, 330]}}
    pm, _ = cas._locate(c, 1, D, T)
    pb, _ = cas._locate(c, 1, D, None)
    assert pm["depth_pixels"] == "thermal_mask_pixels" and abs(pm["range_m"] - 29.6) < 0.2
    assert pb["depth_pixels"] == "box_pixels" and abs(pb["range_m"] - 22.0) < 0.3


# ================================================================ V6.1: tekrarlanan icerikte iz omru (TTL)
def _v61_repeat(n_repeat, move=0.0):
    return _v6_run(1.9, n_unique=2, n_repeat=n_repeat, move_during_repeat=move)


def test_v61_repeat_before_ttl_is_lost_not_expired():
    t, info = _v61_repeat(20)                                    # 4 s tekrar
    assert info.get("content_repeat") == "STATIONARY_REPEAT"
    assert t and t[0]["state"] in ("LOST_TEMPORARY", "MULTI_OBSERVATION_CONFIRMED", "RGB_THERMAL")
    assert t[0]["verification"]["expire_reason"] is None


def test_v61_stationary_repeat_expires_after_ttl():
    ttl = CFG["lifecycle"]["ttl_s"]
    t, info = _v61_repeat(int(ttl / 0.2) + 3)                     # TTL + 0.6 s tekrar
    assert info.get("content_repeat") == "STATIONARY_REPEAT"
    assert t and t[0]["state"] == "EXPIRED"
    assert t[0]["verification"]["expire_reason"] == "ttl_exceeded"
    assert t[0]["approach"]["arrival_verified"] is False
    assert t[0]["approach"]["criteria"]["track_not_expired"] is False


def test_v61_live_track_keeps_v6_arrival_behavior():
    t, _ = _v61_repeat(12)                                        # V6 testiyle ayni: TTL oncesi davranis degismez
    assert t[0]["approach"]["status"] == "ARRIVAL_VERIFIED"
    assert t[0]["approach"]["criteria"]["track_not_expired"] is True


def test_v61_frozen_sensor_repeat_expires_after_ttl():
    ttl = CFG["lifecycle"]["ttl_s"]
    t, info = _v61_repeat(int(ttl / 0.2) + 3, move=0.05)
    assert info.get("content_repeat") == "FROZEN_SENSOR"
    assert t and t[0]["state"] == "EXPIRED"


def test_v61_repeats_are_not_independent_evidence():
    t_short, _ = _v61_repeat(2)
    t_long, _ = _v61_repeat(40)
    n = lambda t: t[0]["observations"]["valid_observation_count"]
    assert n(t_long) == n(t_short)                                # tekrarlar gozlem sayisini artirmaz
    assert t_long[0]["observations"]["age_since_last_seen_s"] > t_short[0]["observations"]["age_since_last_seen_s"]


def test_v61_expired_track_dropped_after_report_window():
    lc = CFG["lifecycle"]
    t, _ = _v61_repeat(int((lc["ttl_s"] + lc["report_expired_for_s"]) / 0.2) + 5)
    assert t == []


def test_v61_runtime_version_and_config_version():
    from victim_tracker import RUNTIME_VERSION
    assert RUNTIME_VERSION.startswith(("ARZU_PERCEPTION_RUNTIME_V6.", "ARZU_PERCEPTION_RUNTIME_V7"))  # V7 testi asagida
    assert CFG.get("config_version", "").startswith(("V6.", "V7"))


# ================================================================ V6.2: duran robotta gecmis bakis acilarini korur
def _hist_tracker():
    import copy
    from victim_tracker import GroundTargetTracker
    return GroundTargetTracker(copy.deepcopy(CFG))


def _h(ns, cam, rgb=True, thermal=True):
    return {"ns": ns, "rgb": rgb, "thermal": thermal, "conf": 0.9, "cam": np.array(cam, float), "z": np.zeros(3), "depth": True}


def test_v62_stationary_frames_keep_approach_viewpoints():
    tt = _hist_tracker()
    mh = CFG["lifecycle"]["max_history"]
    hist = [_h(i, [i * 0.1, 0.0, 0.0]) for i in range(10)]          # yaklasma: 0.9 m taban
    for k in range(200):                                            # durgun, benzersiz kareler
        hist.append(_h(100 + k, [0.9, 0.0, 0.0]))
        tt._trim_hist(hist)
    assert len(hist) == mh
    cams = [h["cam"][0] for h in hist]
    assert min(cams) == 0.0 and max(cams) == 0.9                    # en eski bakis noktasi korundu
    assert hist[-1]["ns"] == 299                                    # en yeni gozlem korundu
    assert [h["ns"] for h in hist] == sorted(h["ns"] for h in hist)


def test_v62_moving_robot_drops_oldest_like_v61():
    tt = _hist_tracker()
    mh = CFG["lifecycle"]["max_history"]
    hist = [_h(i, [i * 0.2, 0.0, 0.0]) for i in range(mh + 5)]
    tt._trim_hist(hist)
    assert [h["ns"] for h in hist] == list(range(5, mh + 5))


def test_v62_weaker_stationary_frame_does_not_replace_rgb_thermal():
    tt = _hist_tracker()
    mh = CFG["lifecycle"]["max_history"]
    hist = [_h(i, [i * 0.2, 0.0, 0.0]) for i in range(mh)]
    hist.append(_h(1000, [(mh - 1) * 0.2, 0.0, 0.0], rgb=False))    # ayni yerde yalniz termal
    tt._trim_hist(hist)
    assert hist[0]["ns"] == 1 and hist[-2]["ns"] == mh - 1          # RGB+termal kayit silinmedi, en eski dustu


# ================================================================ V6.3: bos alan sinirli / cok bakisli govde merkezi
def _v63_loc():
    import copy
    from victim_localizer import VictimLocalizer
    return VictimLocalizer(copy.deepcopy(CFG))


def _v63_floor_depth(loc):
    """Duz zemin derinlik goruntusu (kamera optik z); ufkun ustu NaN."""
    H, W = loc.H, loc.W
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    d = np.stack([(u - loc.cx) / loc.fx, (v - loc.cy) / loc.fy, np.ones_like(u)], -1)
    R, t = loc.T_base_cam[:3, :3], loc.T_base_cam[:3, 3]
    rd = d @ R.T
    gz = CFG["observation"]["base_height_above_ground_m"]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = (-gz - t[2]) / rd[..., 2]
    D = np.where((rd[..., 2] < 0) & (s > 0), s, np.nan).astype(np.float32)
    return D


def _v63_setup():
    loc = _v63_loc()
    fs = CFG["body_model"]["free_space"]
    L = CFG["body_model"]["length_m"]
    c0 = np.array([2.0, 0.0])
    e1 = np.array([0.0, 1.0])                 # govde ekseni bakis isinina dik (yan gorunum)
    perp = np.array([-1.0, 0.0])
    return loc, fs, L, c0, e1, perp


def test_v63_axial_interval_without_bounds_equals_v62_partial_side():
    from victim_localizer import axial_interval
    L, sL = CFG["body_model"]["length_m"], CFG["body_model"]["length_sigma_m"]
    c, s = axial_interval(-0.4, 0.4, None, None, L, sL, 0.16)
    assert abs(c) < 1e-9
    assert abs(s - ((L - 0.8) / (2 * math.sqrt(3)) + sL / 2)) < 1e-9


def test_v63_axial_interval_true_end_anchors_center():
    from victim_localizer import axial_interval
    L, sL = CFG["body_model"]["length_m"], CFG["body_model"]["length_sigma_m"]
    c, s = axial_interval(-0.4, 0.4, None, 0.425, L, sL, 0.16)      # uzak uc hemen gorunen ucun otesinde bos
    assert abs(c - (0.4 - L / 2 + 0.0125)) < 0.02                    # merkez = uc - L/2
    assert s < 0.06
    assert axial_interval(-0.4, 0.4, -0.45, 0.45, L, sL, 0.16) is None   # 0.9 m'lik bosluga 1.76 m govde sigmaz


def test_v63_free_bound_adjacent_on_open_floor():
    loc, fs, L, c0, e1, perp = _v63_setup()
    D = _v63_floor_depth(loc)
    b, why = loc.free_bound(c0, e1, perp, 0.3, +1.0, 0.0, D, L, fs)
    assert why == "free_adjacent" and abs(b - (0.3 + fs["step_m"] / 2)) < 1e-9


def test_v63_free_bound_after_occluder_and_unknown_behind_occluder():
    loc, fs, L, c0, e1, perp = _v63_setup()
    D = _v63_floor_depth(loc)
    R, t = loc.T_base_cam[:3, :3], loc.T_base_cam[:3, 3]
    gz = CFG["observation"]["base_height_above_ground_m"]
    us = []
    for x in np.arange(0.3, 0.71, 0.01):                              # 0.3..0.7 m arasi ortucu (yakin derinlik)
        pc = R.T @ (np.array([c0[0], c0[1] + x, 0.15 - gz]) - t)
        us.append(loc.project(pc)[0])
    u0, u1 = int(np.floor(min(us))) - 1, int(np.ceil(max(us))) + 1
    D2 = D.copy()
    D2[:, u0:u1 + 1] = 1.0
    b, why = loc.free_bound(c0, e1, perp, 0.3, +1.0, 0.0, D2, L, fs)
    assert why == "free_after_occluder" and 0.7 <= b <= 0.8
    D3 = D.copy()
    D3[:, :u1 + 1] = 1.0                                              # ortucu goruntu kenarina kadar: bilgi yok
    b, why = loc.free_bound(c0, e1, perp, 0.3, +1.0, 0.0, D3, L, fs)
    assert b is None and why in ("image_border", "no_free_space_within_body_length")


def _v63_view(c0, e1, a0, a1, lo=None, hi=None):
    return {"c0": np.asarray(c0, float), "e1": np.asarray(e1, float), "a0": a0, "a1": a1, "lo": lo, "hi": hi,
            "cam": np.zeros(2)}


def test_v63_multi_view_combines_bounds_from_different_views():
    tt = _hist_tracker()
    L = CFG["body_model"]["length_m"]
    # gercek govde: merkez 0, [-0.88, 0.88]. Bakis 1: bas ucu gorunur (hi siniri); bakis 2: ayak tarafi siniri.
    v1 = _v63_view([0.3, 0.0], [1.0, 0.0], -0.4, 0.58, lo=None, hi=0.60)     # gorunen [-0.1, 0.88]
    v2 = _v63_view([-0.2, 0.0], [-1.0, 0.0], -0.3, 0.5, lo=None, hi=0.72)   # ters yonlu eksen, ayak tarafi
    rc, re, ca, sig, n, det = tt._mv_solve([v1, v2])
    c = rc + re * ca
    assert n == 2 and abs(c[0]) < 0.06 and abs(c[1]) < 1e-9
    _, _, ca1, sig1, _, _ = tt._mv_solve([v1])
    assert sig <= sig1 + 1e-9


def test_v63_multi_view_ignores_view_with_different_axis_or_offset():
    tt = _hist_tracker()
    v1 = _v63_view([0.0, 0.0], [1.0, 0.0], -0.4, 0.4)
    v_rot = _v63_view([0.0, 0.0], [0.0, 1.0], -0.4, 0.4, lo=-0.41)           # 90 derece: baska nesne/eksen
    v_off = _v63_view([0.0, 1.5], [1.0, 0.0], -0.4, 0.4, hi=0.41)            # 1.5 m yanda
    _, _, _, _, n, _ = tt._mv_solve([v1, v_rot, v_off])
    assert n == 1


def test_v63_inconsistent_views_return_none():
    tt = _hist_tracker()
    v1 = _v63_view([0.0, 0.0], [1.0, 0.0], -0.3, 0.3, lo=-0.35, hi=0.35)     # 0.7 m'lik bosluk: govde sigmaz
    assert tt._mv_solve([v1]) is None


def test_v63_runtime_version_and_new_config_sections():
    from victim_tracker import RUNTIME_VERSION
    assert RUNTIME_VERSION in ("ARZU_PERCEPTION_RUNTIME_V6.3", "ARZU_PERCEPTION_RUNTIME_V7")   # V7 testi asagida
    assert CFG.get("config_version") in ("V6.3", "V7")
    assert CFG["body_model"]["free_space"]["enabled"] and CFG["body_model"]["multi_view"]["enabled"]


# ================================================================ V6.3: kovaryans tabanli eslestirme
def _v63_target(tid, xy, sig, state="MULTI_OBSERVATION_CONFIRMED", reportable=True, observed=True, dup=None):
    C = [[sig[0] ** 2, 0.0, 0.0], [0.0, sig[1] ** 2, 0.0], [0.0, 0.0, 0.01]]
    return {"target_id": tid, "state": state, "observed_this_frame": observed,
            "report": {"reportable": reportable, "report_key": tid}, "identity": {"possible_duplicate_of": dup},
            "position": {"estimated_center": {"odom": {"xyz_m": [xy[0], xy[1], 0.0], "covariance_m2": C}}},
            "position_map_m": {"xyz_m": [xy[0], xy[1], 0.0], "covariance_m2": C, "reliable": True}}


def test_v63_match_uses_covariance_along_body_axis():
    from target_matching import match_point
    t = [_v63_target("T1", [0.0, 0.0], (0.30, 0.05))]                 # eksen x boyunca belirsiz
    m = match_point(t, [0.35, 0.0])                                    # Oklid 0.35, eksen yonunde: kapi ici
    assert m["status"] == "MATCH" and not m["request_reobservation"]
    m = match_point(t, [0.35, 0.0], euclid_limit_m=0.30)               # sabit 0,30 m siniri verilirse uygulanir
    assert m["status"] == "NO_MATCH" and m["euclidean_within_limit"] is False and m["request_reobservation"]
    assert "euclidean_limit_exceeded" in m["reasons"]
    m = match_point(t, [0.25, 0.0], euclid_limit_m=0.30)
    assert m["status"] == "MATCH" and m["euclidean_within_limit"] is True
    m = match_point(t, [0.0, 0.35])                                    # ayni mesafe, eksene dik: kapi disi
    assert m["status"] == "NO_MATCH" and m["request_reobservation"]


def test_v63_match_ambiguous_close_victims_requests_reobservation():
    from target_matching import match_point
    t = [_v63_target("T1", [0.0, 0.0], (0.3, 0.3)), _v63_target("T2", [0.6, 0.0], (0.3, 0.3))]
    m = match_point(t, [0.3, 0.0])
    assert m["status"] == "AMBIGUOUS" and m["request_reobservation"]


def test_v63_match_reasons_and_candidate_filtering():
    from target_matching import match_point
    assert match_point([], [0, 0])["status"] == "NO_CANDIDATE"
    t = [_v63_target("T1", [0.0, 0.0], (0.1, 0.1), reportable=False, observed=False)]
    m = match_point(t, [0.05, 0.0])
    assert m["status"] == "MATCH" and m["request_reobservation"]
    assert set(m["reasons"]) == {"matched_target_not_reportable", "matched_target_not_observed_now"}
    t = [_v63_target("T1", [0.0, 0.0], (0.1, 0.1), state="EXPIRED"),
         _v63_target("T2", [0.0, 0.0], (0.1, 0.1), dup="T9")]
    assert match_point(t, [0.0, 0.0])["status"] == "NO_CANDIDATE"
    t = [_v63_target("T1", [0.0, 0.0], (0.8, 0.8))]
    m = match_point(t, [0.1, 0.0])
    assert m["status"] == "MATCH" and "uncertainty_too_large" in m["reasons"]


def test_v63_match_with_odom_and_map_transform_plus_extra_cov():
    from target_matching import match_point
    t = [_v63_target("T1", [1.0, 0.0], (0.05, 0.05))]
    m = match_point(t, [5.0, 3.0], T_map_odom=(5.0, 2.0, math.pi / 2))  # odom (1,0) -> map (5,3)
    assert m["status"] == "MATCH" and m["euclidean_m"] < 1e-6
    m = match_point(t, [5.25, 3.0], T_map_odom=(5.0, 2.0, math.pi / 2))
    assert m["status"] == "NO_MATCH"
    m = match_point(t, [5.25, 3.0], T_map_odom=(5.0, 2.0, math.pi / 2), extra_cov_xy=np.eye(2) * 0.1 ** 2)
    assert m["status"] == "MATCH"                                       # lokalizasyon belirsizligi eklenince
    assert m["motion_authorized"] is False


# ================================================================ V7: aktif gozlem penceresi (Esra 16.12.2026 madde 2)
def _win_out(stamp, res):
    targets, _, info = res
    return {"stamp_ns": stamp, "targets": targets,
            "tracking": {"duplicate_frame": info["duplicate_frame"], "duplicate_reason": info["duplicate_reason"],
                         "content_repeat": info.get("content_repeat"), "out_of_order_frame": info["out_of_order_frame"]}}


def _v7_approach(tr, p, rgb=True, n=8, dt=0.4):
    """Hedefe dogru yaklasma (farkli bakis noktalari, benzersiz kareler)."""
    s = S0
    for k in range(n):
        T = pose(-2.0 + 0.4 * k, 0.0, 0.0)
        step(tr, s, T, [p], rgb=rgb, content=("c", k))
        s += int(dt * 1e9)
    return s, T


def _v7_window(tr, s0, T, p, n_unique=1, n_repeat=9, rgb=True, dt=0.2, cfg=None, hint=None, extra=()):
    from active_observation import ActiveObservationWindow
    w = ActiveObservationWindow(cfg or CFG["active_observation"])
    w.start(s0, *(hint or (None, None)))
    res, s = None, s0
    for k in range(n_unique + n_repeat):
        s += int(dt * 1e9)
        uniq = k < n_unique
        r = step(tr, s, T, [p, *extra], rgb=rgb, content=("w", s0, k if uniq else n_unique - 1))
        res = w.update(_win_out(s, r))
    return res, w


def test_v7_window_repeated_frames_are_not_independent_and_confirms_from_history():
    tr = new_tracker()
    p = np.array([4.0, 0.3, 0.2])
    s, T = _v7_approach(tr, p)
    res, _ = _v7_window(tr, s, T, p, n_unique=1, n_repeat=9)
    assert res["window_complete"] and res["window"]["independent_frames"] == 1
    assert res["window"]["repeated_frames_total"] == 9
    assert res["evidence_in_window"]["rgb_thermal"] == 1                 # tekrarlar gozlem sayilmadi
    assert res["status"] == "MULTI_OBSERVATION_CONFIRMED" and res["motion_authorized"] is False


def test_v7_window_all_repeats_requires_reobservation():
    tr = new_tracker()
    p = np.array([4.0, 0.3, 0.2])
    s, T = _v7_approach(tr, p)
    from active_observation import ActiveObservationWindow
    w = ActiveObservationWindow(CFG["active_observation"])
    w.start(s)
    res = None
    for k in range(10):                                                  # son yaklasma karesinin icerigi tekrar
        s += int(0.2e9)
        res = w.update(_win_out(s, step(tr, s, T, [p], rgb=True, content=("c", 7))))
    assert res["window"]["independent_frames"] == 0 and res["status"] == "REOBSERVATION_REQUIRED"
    assert "no_independent_frames_in_window" in res["reasons"]


def test_v7_window_no_evidence_and_provisional_status():
    tr = new_tracker()
    from active_observation import ActiveObservationWindow
    w = ActiveObservationWindow(CFG["active_observation"])
    w.start(S0)
    T = pose(0.0, 0.0, 0.0)
    r1 = w.update(_win_out(S0 + int(0.2e9), step(tr, S0 + int(0.2e9), T, [], content=("e", 1))))
    assert not r1["window_complete"] and r1["status"] == "NO_EVIDENCE"
    for k in range(2, 11):
        s = S0 + int(0.2e9 * k)
        res = w.update(_win_out(s, step(tr, s, T, [], content=("e", k))))
    assert res["window_complete"] and res["status"] == "NO_EVIDENCE" and not res["request_reobservation"]


def test_v7_window_thermal_only_candidate():
    tr = new_tracker()
    p = np.array([4.0, 0.3, 0.2])
    s, T = _v7_approach(tr, p, rgb=False)
    res, _ = _v7_window(tr, s, T, p, n_unique=10, n_repeat=0, rgb=False)
    assert res["status"] == "THERMAL_CANDIDATE" and "no_rgb_support" in res["reasons"]


def test_v7_window_first_sighting_without_viewpoint_change_needs_reobservation():
    tr = new_tracker()
    p = np.array([4.0, 0.3, 0.2])
    T = pose(0.0, 0.0, 0.0)
    mid = None
    from active_observation import ActiveObservationWindow
    w = ActiveObservationWindow(CFG["active_observation"])
    w.start(S0)
    for k in range(1, 11):                                               # duran robot, benzersiz (gurultulu) kareler
        s = S0 + int(0.2e9 * k)
        res = w.update(_win_out(s, step(tr, s, T, [p], rgb=True, content=("n", k))))
        if k == 5:
            mid = res
    assert mid["status"] == "RGB_THERMAL_CANDIDATE" and not mid["window_complete"]
    assert res["status"] == "REOBSERVATION_REQUIRED"
    assert "criterion_not_met:viewpoint_change" in res["reasons"] and res["request_reobservation"]


def test_v7_window_hint_ignores_other_target():
    p = np.array([4.0, 0.3, 0.2])
    T = pose(0.0, 0.0, 0.0)
    tr = new_tracker()
    res, _ = _v7_window(tr, S0, T, p, n_unique=10, n_repeat=0, hint=(p[:2] + [0.1, 0.0], np.eye(2) * 0.04))
    assert res["target_id"] is not None and res["hint_match"]["euclidean_m"] < 1.0
    tr = new_tracker()                                                   # ipucu baska yerde: bu hedef sayilmaz
    res, _ = _v7_window(tr, S0, T, p, n_unique=10, n_repeat=0, hint=(np.array([4.0, 3.0]), np.eye(2) * 0.04))
    assert res["status"] == "NO_EVIDENCE" and "no_target_observed_near_hint" in res["reasons"]


# ================================================================ V7: kismi ortulme raporu (madde 3)
def _v7_cm_track(tr, occl=True, vis_len=0.9, lo="occluded", hi="free_adjacent"):
    ob = Obs()
    ob.occl, ob.edge = occl, False
    ob.center_model = {"posture": "lying", "mode": "partial_side", "visible_length_m": vis_len,
                       "sigma_center_h_m": 0.3, "axial_constraint": "none",
                       "extent": {"c0": [2.0, 0.0], "e1": [0.0, 1.0], "a0": -0.45, "a1": 0.45, "lo": None,
                                  "hi": 0.5, "lo_reason": lo, "hi_reason": hi}}
    return {"last_obs": {"ob": ob}, "x": np.array([2.0, 0.0, 0.0]), "views": []}


def test_v7_occlusion_report_visible_ratio_and_alternative_view():
    tr = new_tracker()
    t = _v7_cm_track(tr)
    T_oc = pose(0.0, 0.0, 0.0) @ tr.T_base_cam
    big = np.diag([0.09, 0.09, 0.01])
    ce = tr._center_estimation(t, big, T_oc)
    assert abs(ce["visible_body_ratio"] - 0.9 / CFG["body_model"]["length_m"]) < 1e-3
    assert ce["partial_view"] and ce["alternative_view"]["required"]
    assert ce["alternative_view"]["unknown_body_ends"] == ["near_end"]
    d = ce["alternative_view"]["suggested_view_direction_odom"]
    assert d is not None and abs(math.hypot(*d) - 1.0) < 1e-2
    small = np.diag([0.001, 0.001, 0.001])                                  # merkez belirsizligi kucuk: gerek yok
    assert not tr._center_estimation(t, small, T_oc)["alternative_view"]["required"]
    full = _v7_cm_track(tr, occl=False, vis_len=1.7)                       # tam gorunum: gerek yok
    assert not tr._center_estimation(full, big, T_oc)["alternative_view"]["required"]


def test_v7_visible_ratio_union_of_views():
    tr = new_tracker()
    t = _v7_cm_track(tr, vis_len=0.6)
    t["views"] = [{"c0": np.array([2.0, 0.0]), "e1": np.array([0.0, 1.0]), "a0": -0.9, "a1": -0.2},
                  {"c0": np.array([2.0, 0.0]), "e1": np.array([0.0, 1.0]), "a0": 0.0, "a1": 0.8}]
    r, how = tr._visible_ratio(t, t["last_obs"]["ob"].center_model)
    assert abs(r - 1.5 / CFG["body_model"]["length_m"]) < 1e-3 and how == "lying_axis_union_of_views"


# ================================================================ V7: hava-kara eslestirmesi (madde 4)
def _v7_air(cid, xy, sig=0.4, z=0.3, consumable=True, thermal=True, depth=True):
    C = [[sig ** 2, 0, 0], [0, sig ** 2, 0], [0, 0, 0.1 ** 2]]
    return {"candidate_id": f"a{cid}", "thermal_support": thermal, "depth_valid": depth,
            "cascade": {"consumable": consumable, "cache_id": cid},
            "position_map_m": {"xyz_m": [xy[0], xy[1], z], "covariance_m2": C}}


def _v7_gnd(tid, xy, sig=0.1, ev="MULTI_OBSERVATION_CONFIRMED", idn="STABLE", th=3, depth=True, size="HUMAN_SIZE_VERIFIED",
            aliases=()):
    C = [[sig ** 2, 0, 0], [0, sig ** 2, 0], [0, 0, 0.05 ** 2]]
    return {"target_id": tid, "state": ev, "evidence_level": ev, "identity": {"status": idn},
            "report": {"report_key": tid, "aliases": list(aliases), "reportable": ev == "MULTI_OBSERVATION_CONFIRMED"},
            "thermal": {"thermal_observation_count": th}, "sensors_used": ["rgb", "thermal"] + (["depth"] if depth else []),
            "size_check": {"status": size},
            "position_map_m": {"xyz_m": [xy[0], xy[1], 0.0], "covariance_m2": C}}


def test_v7_air_ground_confirmed_and_checks():
    from aerial_ground_matching import AerialGroundMatcher
    m = AerialGroundMatcher()
    r = m.match([_v7_air(1, (5.2, 1.0))], [_v7_gnd("T1", (5.0, 1.0))], 1)
    x = r["matches"][0]
    assert x["status"] == "REACQUIRED_CONFIRMED" and all(x["checks"].values()) and r["unique_victims"] == 1
    assert r["motion_authorized"] is False
    r = AerialGroundMatcher().match([_v7_air(1, (5.2, 1.0), thermal=False)], [_v7_gnd("T1", (5.0, 1.0))], 1)
    assert r["matches"][0]["status"] == "REACQUIRED_UNCONFIRMED" and not r["matches"][0]["checks"]["thermal_support"]
    r = AerialGroundMatcher().match([_v7_air(1, (5.2, 1.0))], [_v7_gnd("T1", (5.0, 1.0), size="TOO_SMALL_FOR_HUMAN")], 1)
    assert r["matches"][0]["status"] == "REACQUIRED_UNCONFIRMED" and not r["matches"][0]["checks"]["depth_consistency"]
    r = AerialGroundMatcher().match([_v7_air(1, (5.2, 1.0), consumable=False)], [_v7_gnd("T1", (5.0, 1.0))], 1)
    assert r["aerial_candidates_considered"] == 0


def test_v7_air_ground_spatial_limit_ambiguous_and_view():
    from aerial_ground_matching import AerialGroundMatcher
    r = AerialGroundMatcher().match([_v7_air(1, (6.3, 1.0), sig=0.8)], [_v7_gnd("T1", (5.0, 1.0))], 1,
                                    ground_view=lambda xy: True)
    assert r["matches"][0]["status"] == "NOT_REACQUIRED"                   # kapi genis ama 1.0 m siniri disinda
    r = AerialGroundMatcher().match([_v7_air(1, (6.3, 1.0))], [], 1, ground_view=lambda xy: False)
    assert r["matches"][0]["status"] == "NOT_IN_GROUND_VIEW"
    r = AerialGroundMatcher().match([_v7_air(1, (5.4, 1.0))], [_v7_gnd("T1", (5.0, 1.0)), _v7_gnd("T2", (5.8, 1.0))], 1)
    assert r["matches"][0]["status"] == "AMBIGUOUS" and r["matches"][0]["request_reobservation"]


def test_v7_air_ground_identity_conflict_and_no_double_count():
    from aerial_ground_matching import AerialGroundMatcher
    m = AerialGroundMatcher()
    m.match([_v7_air(1, (5.0, 1.0))], [_v7_gnd("T1", (5.0, 1.0))], 1)
    r = m.match([_v7_air(1, (5.0, 1.0))], [_v7_gnd("T7", (5.0, 1.0))], 2)    # ayni hava adayi, baska kara hedefi
    assert r["matches"][0]["status"] == "IDENTITY_CONFLICT"
    m = AerialGroundMatcher()
    m.match([_v7_air(1, (5.0, 1.0))], [_v7_gnd("T1", (5.0, 1.0))], 1)
    r = m.match([_v7_air(9, (5.1, 1.0))], [_v7_gnd("T3", (5.0, 1.05), aliases=["T1"])], 2)  # yeni onbellek id, birlesen iz
    assert r["matches"][0]["status"] == "REACQUIRED_CONFIRMED" and r["matches"][0]["duplicate_of_existing_victim"]
    assert r["unique_victims"] == 1
    r = m.match([], [_v7_gnd("T1", (5.0, 1.0))], 3)                          # yalniz karada gorulen ayni kisi
    assert r["unique_victims"] == 1 and r["ground_only_reportable"][0]["duplicate_of_existing_victim"]
    r = m.match([_v7_air(2, (12.0, 1.0))], [], 4)                             # baska kisi
    assert r["unique_victims"] == 2


def test_v7_runtime_version_and_config_sections():
    from victim_tracker import RUNTIME_VERSION
    assert RUNTIME_VERSION == "ARZU_PERCEPTION_RUNTIME_V7" and CFG.get("config_version") == "V7"
    assert CFG["active_observation"]["window_s"] == 2.0 and CFG["occlusion_report"]["enabled"]
    assert CFG["confirmation"]["min_observations"] == 3 and RCFG["ground"]["rgb"]["conf"] == 0.5   # esikler ayni
