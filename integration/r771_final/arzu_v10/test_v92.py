"""V9.2 hedef bellegi testleri (Esra 17.12.2026)."""
from types import SimpleNamespace

import numpy as np

from test_perception import new_tracker, S0


def ob(mode="full_length", posture="lying", edge=False, occl=False, kind="rgb_thermal", depth=True):
    return SimpleNamespace(depth_ok=depth, edge=edge, occl=occl, kind=kind,
                           center_model={"mode": mode, "posture": posture})


def track(t, x, sig):
    tr = t._new_track(np.array([x[0], x[1], 0.2]), np.eye(3) * sig ** 2, S0)
    return tr


R_REL = np.eye(3) * 0.08 ** 2
R_END = np.eye(3) * 0.12 ** 2
CAM = np.array([0.0, 0.0, 0.3])


def test_reliable_definition():
    t = new_tracker()
    assert t._geom_reliable(ob())
    assert t._geom_reliable(ob(posture="lying_side"))
    for o in (ob(mode="end_on"), ob(mode="partial_side"), ob(edge=True), ob(occl=True), ob(kind="merged_x"),
              ob(depth=False), ob(posture="upright_or_sitting")):
        assert not t._geom_reliable(o)


def test_unreliable_cannot_drag_reliable_memory():
    """Canli V001: yan bakista 'end_on' siniflanan dar gorunum (merkez 1.2 m hatali, sigma 0.12) bellegi tasimamali."""
    t = new_tracker()
    tr = track(t, (5.0, 0.0), 0.08)
    tr["mem_anchor"] = {"ns": S0, "cam_xy": [0, 0]}
    for k in range(5):
        assert t._memory_update(tr, ob(mode="end_on"), np.array([6.2, 0.0, 0.2]), R_END, S0 + k, CAM) == "held"
    assert abs(tr["x"][0] - 5.0) < 1e-9
    assert tr["mem_stats"]["held"] == 5


def test_consistent_unreliable_still_fuses():
    t = new_tracker()
    tr = track(t, (5.0, 0.0), 0.08)
    tr["mem_anchor"] = {"ns": S0, "cam_xy": [0, 0]}
    assert t._memory_update(tr, ob(mode="partial_side"), np.array([5.05, 0.0, 0.2]), R_END, S0, CAM) == "fused"
    assert 5.0 < tr["x"][0] < 5.05


def test_reliable_current_view_reanchors_wrong_memory():
    t = new_tracker()
    tr = track(t, (5.9, 0.0), 0.05)                 # yanlis bellek (guvenilmez gozlemlerden, capasiz)
    for k in range(20):
        t._memory_update(tr, ob(mode="end_on"), np.array([5.9, 0.0, 0.2]), R_END, S0 + k, CAM)
    assert tr.get("mem_anchor") is None
    a = t._memory_update(tr, ob(), np.array([5.0, 0.1, 0.2]), R_REL, S0 + 100, CAM)
    assert a == "reanchored"
    assert np.allclose(tr["x"][:2], [5.0, 0.1]) and np.allclose(tr["P"], R_REL)
    assert tr["mem_anchor"]["ns"] == S0 + 100


def test_without_anchor_unreliable_behaves_as_before():
    t = new_tracker()
    tr = track(t, (5.0, 0.0), 0.08)
    x0, P0 = tr["x"].copy(), tr["P"].copy()
    t._memory_update(tr, ob(mode="end_on"), np.array([6.2, 0.0, 0.2]), R_END, S0, CAM)
    S = P0 + R_END
    K = P0 @ np.linalg.inv(S)
    assert np.allclose(tr["x"], x0 + K @ (np.array([6.2, 0.0, 0.2]) - x0))


def test_disabled_is_plain_kalman():
    t = new_tracker()
    t.cfg["target_memory"]["enabled"] = False
    tr = track(t, (5.0, 0.0), 0.08)
    tr["mem_anchor"] = {"ns": S0, "cam_xy": [0, 0]}
    assert t._memory_update(tr, ob(mode="end_on"), np.array([6.2, 0.0, 0.2]), R_END, S0, CAM) == "fused"
    assert tr["x"][0] > 5.0


def test_sitting_unchanged():
    """Oturan kazazede (upright_or_sitting) hicbir zaman capa/yeniden kurma almaz: davranis onceki gibi."""
    t = new_tracker()
    tr = track(t, (5.0, 0.0), 0.08)
    a = t._memory_update(tr, ob(mode=None, posture="upright_or_sitting"), np.array([6.0, 0.0, 0.2]), R_REL, S0, CAM)
    assert a == "fused" and tr.get("mem_anchor") is None


def test_center_estimation_reports_memory():
    t = new_tracker()
    tr = track(t, (5.0, 0.0), 0.08)
    o = ob()
    t._memory_update(tr, o, np.array([5.0, 0.0, 0.2]), R_REL, S0, CAM)
    tr["last_obs"] = {"ob": o, "surface_o": None}
    ce = t._center_estimation(tr)
    assert ce["target_memory"]["anchored_by_reliable_geometry"] is True
    assert ce["target_memory"]["last_update"] == "fused"
