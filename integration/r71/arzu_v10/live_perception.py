#!/usr/bin/env python3
"""V8 Live Perception & Target Manager (Esra 16.12.2026).

Surekli calisan algilama dongusu: modeller BIR KEZ yuklenir, her yeni kare icin yeniden baslatma yoktur.
Hava ve kara robotunun RGB + termal + derinlik kareleri `process_ground` / `process_aerial` ile verilir (ROS2 dugumu:
live_node.py; cevrimdisi/yeniden oynatma: ayni cagrilar). Her cikarim bir V8 JSON zarfi doner (vla_interface.py).

  lp = LivePerception(world_map=wm)                       # modeller yuklenir (bir kez)
  lp.add_transform(...)  / lp.add_odometry(...)           # kara: odom + map->odom (SLAM) TF
  lp.add_aerial_transform(...)                            # hava: dunya <- optik TF
  env = lp.process_ground(stamp_ns, rgb, thermal, depth, sensor_stamps_ns, now_ns)
  env = lp.process_aerial(...)
  env = lp.tick(now_ns)                                   # kare gelmese de durumlari yaslandirir (sensor kaybi)

Hareket komutu uretmez; motion_authorized her zaman false.
"""
import math
import time
from pathlib import Path

import numpy as np

import observation_advisor as adv
import vla_interface as vi
from aerial_cascade import AerialCascadeV6
from live_stream import StreamGuard
from map_frame import WorldMapTransform
from target_manager import TargetManager
from victim_tracker import TrackedGroundRuntime
from aerial_ground_matching import ground_view_checker
import web_panel
from aerial_survey import AerialSurvey
from arrival_verifier import ArrivalVerifier
from map_frame import WorldMapConsistency
from r18_task import R18TaskBuilder

HERE = Path(__file__).resolve().parent
VERSION = "10.0.0"


class LivePerception:
    def __init__(self, world_map=None, tracking_config=None, aerial_config=None, guard_cfg=None, manager_cfg=None,
                 pose_mode="odometry", use_aerial=True):
        t0 = time.perf_counter()
        self.world_map = world_map or WorldMapTransform()
        self.ground = TrackedGroundRuntime(str(tracking_config or HERE / "tracking_config.json"), pose_mode=pose_mode)
        self.aerial = AerialCascadeV6(str(aerial_config or HERE / "aerial_cascade_config.json")) if use_aerial else None
        self.guards = {"ground": StreamGuard("ground", guard_cfg), "aerial": StreamGuard("aerial", guard_cfg)}
        self.mgr = TargetManager(manager_cfg, world_map=self.world_map)
        self.load_ms = (time.perf_counter() - t0) * 1000
        self._model_ids = self._ids()
        self.stats = {"ground_frames": 0, "aerial_frames": 0, "ticks": 0, "errors": 0}
        self.lat = {"ground": [], "aerial": [], "tick": []}
        self.last_ground_out = None
        self.T_map_odom_xyyaw = None
        # --- V9
        self.survey = None
        self.consistency = WorldMapConsistency(world_map=self.world_map)
        self.verifier = ArrivalVerifier(self.mgr, consistency=self.consistency)
        self.task_builder = None
        self.panel_capture = True

    # ---------------------------------------------------------------- V9: hava taramasi, R18, varis, panel
    def start_survey(self, area_world_xyxy, altitude_m, side_overlap=0.5, along_step_m=2.0):
        """Tum enkaz alani hava taramasi (aerial_survey.py). Kamera ic parametreleri hava kaskadi ayarindan."""
        fx, _, cx, cy = self.aerial.cfg["localization"]["intrinsics_fx_fy_cx_cy"]
        W, H = int(round(2 * cx + 1)), int(round(2 * cy + 1))
        self.survey = AerialSurvey(area_world_xyxy, altitude_m, fx, W, H, side_overlap=side_overlap,
                                   along_step_m=along_step_m,
                                   min_independent=self.mgr.c["min_independent"],
                                   min_rgb_thermal=self.mgr.c["min_rgb_thermal_in_window"])
        return self.survey

    def finish_survey(self, stamp_ns):
        if self.survey is None:
            raise RuntimeError("start_survey cagrilmadi")
        return self.survey.finalize(self.mgr, stamp_ns)

    def r18_tasks(self, session_id, stamp_ns, **kw):
        """Hava taramasindan Sahra R18 gorevleri: (tasks, candidates)."""
        if self.task_builder is None or self.task_builder.session_id != session_id:
            self.task_builder = R18TaskBuilder(session_id, **kw)
        return self.task_builder.build_all(self.mgr, stamp_ns)

    def auto_r18(self, session_id, stamp_ns, area_world_xyxy=None, altitude_m=15.0, **kw):
        """V9.1: hareketli hava kamerasi akarken bagimsiz gozlemlerden OTOMATIK R18 gorevi (survey 'finish' beklemez).
        Gorev kriterleri V9 ile ayni (AERIAL_CONFIRMED = >= min_independent bagimsiz hava gozlemi, >= 1 RGB+termal;
        dogrulanmis World->Map; R18 belirsizlik siniri). Her kazazede icin gorev BIR KEZ uretilir; gorev gittikten
        sonra o kazazedenin hedef konumu (v.survey) dondurulur, varis dogrulamasi gonderilen konumla yapilir.
        Donus: (yeni_gorevler, tum_adaylar)."""
        if self.survey is None:
            self.start_survey(area_world_xyxy or [-50.0, -50.0, 50.0, 50.0], altitude_m)
        if not hasattr(self.survey, "records") or self.survey.records is None:
            self.survey.records = {}
        sent = self.__dict__.setdefault("_auto_sent", {})
        for v in self.mgr.victims:
            if v.id in sent:
                continue
            rec = self.survey._record(v, self.mgr.world_map)
            if rec is None:
                continue
            v.survey = rec
            v.pos["aerial"] = (np.array(rec["map_xy"], float), np.array(rec["covariance_m2"], float),
                               int(rec["last_seen_ns"]))
            self.survey.records[v.id] = rec
        if getattr(self.survey, "finalized_ns", None) is None:
            self.survey.finalized_ns = None
        tasks, cands = self.r18_tasks(session_id, stamp_ns, **kw)
        new = []
        for c in cands:
            if c["sendable"] and c["victim_id"] not in sent:
                sent[c["victim_id"]] = c["task"]
                new.append(c["task"])
        return new, cands

    def verify_arrival(self, target_id, stamp_ns):
        return self.verifier.verify(target_id, stamp_ns)

    def world_map_check(self):
        return {"transform": self.world_map.info(), "runtime_consistency": self.consistency.summary()}

    def export_panel(self, out_dir, envelope=None, tasks=None, title="RESCUE V9"):
        env = envelope or self.tick(int(max([v.last_seen_ns or 0 for v in self.mgr.victims] + [0])))
        return web_panel.PanelExporter(out_dir).export(self.mgr, env, None if self.survey is None else self.survey.report(),
                                                       self.verifier.log, tasks, title=title)

    def _capture(self, source, stamp_ns, rgb, thermal, depth):
        if not self.panel_capture:
            return
        for v in self.mgr.victims:
            try:
                web_panel.capture(v, source, stamp_ns, rgb, thermal, depth)
            except Exception:                       # panel algilamayi durdurmaz
                self.stats["errors"] += 1

    def _ids(self):
        ids = [id(m) for m in self.ground.rt.models.values()]
        if self.aerial is not None:
            ids += [id(m) for m in self.aerial.scan.models.values()] + [id(m) for m in self.aerial.verify.models.values()]
        return tuple(ids)

    def models_unchanged(self):
        """Modeller yeniden yuklenmediyse True (surekli dongu kaniti)."""
        return self._ids() == self._model_ids

    # ---------------------------------------------------------------- TF / durum girdileri
    def add_odometry(self, *a, **k):
        return self.ground.add_odometry(*a, **k)

    def add_transform(self, *a, **k):
        return self.ground.add_transform(*a, **k)

    def set_map_validation(self, *a, **k):
        return self.ground.set_map_validation(*a, **k)

    def add_aerial_transform(self, stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw):
        return self.aerial.add_transform(stamp_ns, frame_id, child_frame_id, xyz, quat_xyzw)

    def mark_reported(self, victim_id, stamp_ns):
        return self.mgr.mark_reported(victim_id, stamp_ns)

    # ---------------------------------------------------------------- yardimcilar
    def _ground_view(self, stamp_ns):
        tk = self.ground.tracker
        try:
            T, _ = tk._map_lookup(int(stamp_ns))
        except Exception:
            T = None
        if T is None:
            return None
        xyyaw = (float(T[0, 3]), float(T[1, 3]), math.atan2(T[1, 0], T[0, 0]))
        self.T_map_odom_xyyaw = xyyaw
        return ground_view_checker(self.ground, xyyaw, stamp_ns)

    def _health(self, now_ns):
        return {k: g.health(now_ns) for k, g in self.guards.items()}

    def _envelope(self, source, stamp_ns, now_ns, frame_flags, lat_ms, warnings=()):
        gv = self._ground_view(stamp_ns)
        snap = self.mgr.snapshot(stamp_ns, ground_view=gv, advisor=adv.advise)
        return vi.build_envelope(self.mgr, snap, stamp_ns, source, frame_flags, self._health(now_ns), self.world_map,
                                 latency_ms=lat_ms, warnings=warnings)

    # ---------------------------------------------------------------- dongu girisleri
    def process_ground(self, stamp_ns, rgb, thermal, depth, sensor_stamps_ns, now_ns=None):
        t0 = time.perf_counter()
        now_ns = int(stamp_ns) if now_ns is None else int(now_ns)
        g = self.guards["ground"].check(stamp_ns, sensor_stamps_ns, {"rgb": rgb, "thermal": thermal, "depth": depth},
                                        now_ns)
        warns = []
        if g["process"]:
            try:
                out = self.ground.step(int(stamp_ns), rgb=rgb, thermal=thermal, depth=depth,
                                       sensor_stamps_ns=sensor_stamps_ns)
                self.last_ground_out = out
                self.mgr.update_ground(out, g, stamp_ns)
                self._capture("ground", int(stamp_ns), rgb, thermal, depth)
            except Exception as e:                     # dongu hata ile durmaz; hata zarfta gorunur
                self.stats["errors"] += 1
                warns.append(f"GROUND_STEP_ERROR:{type(e).__name__}:{e}"[:200])
        self.stats["ground_frames"] += 1
        ms = (time.perf_counter() - t0) * 1000
        env = self._envelope("ground", stamp_ns, now_ns, g, None, warns)
        env["latency_ms"] = {"process": round((time.perf_counter() - t0) * 1000, 2), "perception": round(ms, 2)}
        self.lat["ground"].append(env["latency_ms"]["process"])
        return env

    def process_aerial(self, stamp_ns, rgb, thermal, depth, sensor_stamps_ns, now_ns=None):
        t0 = time.perf_counter()
        now_ns = int(stamp_ns) if now_ns is None else int(now_ns)
        g = self.guards["aerial"].check(stamp_ns, sensor_stamps_ns, {"rgb": rgb, "thermal": thermal, "depth": depth},
                                        now_ns)
        warns = []
        if not self.world_map.available:
            warns.append("WORLD_MAP_TRANSFORM_UNAVAILABLE")
        if g["process"] and self.aerial is not None:
            try:
                out = self.aerial.step(int(stamp_ns), rgb=rgb, thermal=thermal, depth=depth,
                                       sensor_stamps_ns=sensor_stamps_ns)
                gts = (self.last_ground_out or {}).get("targets") or []
                warns += self.mgr.update_aerial(out, g, gts, stamp_ns)
                self._capture("aerial", int(stamp_ns), rgb, thermal, depth)
                if self.survey is not None:              # kapsama: kameranin bu karedeki dunya konumu (TF)
                    try:
                        T, _ = self.aerial.loc.lookup(int(stamp_ns))
                    except Exception:
                        T = None
                    if T is not None:
                        self.survey.add_frame(int(stamp_ns), (float(T[0, 3]), float(T[1, 3])), float(T[2, 3]),
                                              processed=bool(g["process"]))
            except Exception as e:
                self.stats["errors"] += 1
                warns.append(f"AERIAL_STEP_ERROR:{type(e).__name__}:{e}"[:200])
        self.stats["aerial_frames"] += 1
        warns = sorted(set(warns))
        env = self._envelope("aerial", stamp_ns, now_ns, g, None, warns)
        env["latency_ms"] = {"process": round((time.perf_counter() - t0) * 1000, 2)}
        self.lat["aerial"].append(env["latency_ms"]["process"])
        return env

    def tick(self, now_ns):
        """Kare gelmese de durum/yaslanma/sensor kaybi uretir (sabit hizli zamanlayici)."""
        t0 = time.perf_counter()
        self.stats["ticks"] += 1
        env = self._envelope("tick", int(now_ns), int(now_ns), {"flags": [], "status": "NO_FRAME"}, None)
        env["latency_ms"] = {"process": round((time.perf_counter() - t0) * 1000, 2)}
        self.lat["tick"].append(env["latency_ms"]["process"])
        return env

    def perf(self):
        def q(a):
            if not a:
                return None
            a = sorted(a)
            return {"n": len(a), "mean_ms": round(float(np.mean(a)), 2), "median_ms": round(a[len(a) // 2], 2),
                    "p95_ms": round(a[min(len(a) - 1, int(0.95 * len(a)))], 2), "max_ms": round(a[-1], 2)}
        return {"model_load_ms": round(self.load_ms, 1), "models_unchanged": self.models_unchanged(),
                "ground": q(self.lat["ground"]), "aerial": q(self.lat["aerial"]), "tick": q(self.lat["tick"]),
                "stats": dict(self.stats)}
