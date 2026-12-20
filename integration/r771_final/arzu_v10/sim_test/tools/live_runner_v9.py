#!/usr/bin/env python3
"""V9 CANLI uctan uca simulasyon testi (Esra V9 madde 7): uc kazazede.

Gazebo calisirken (gz sim -s -r <dunya>):
  1. HAVA TARAMASI: hava sensor duzenegi (RGB+termal+derinlik, 15 m, asagi bakis) tum enkaz alaninda serit rotasiyla
     gezer (rota aerial_survey.plan_waypoints). Kara robotu baslangicta bekler (kara kareleri yine islenir).
  2. Tarama sonu: kalici kimlik + map konumu + belirsizlik (finish_survey), Sahra R18 gorevleri (r18_tasks).
  3. KARA: her R18 gorevi icin gozlem noktasi ve rota (route_v9: R18'in sadelestirilmis benzetimi, dunya yukseklik
     haritasi), LOOK-AT noktasinda bakis, gozlem noktasinda 4 s bekleme; bekleme sonunda varis dogrulamasi
     (verify_arrival). SAME_VICTIM_VERIFIED ise gorev yoneticisi benzetimi mark_reported cagirir.
  4. Web paneli (export_panel), World->Map denetimi, tum JSON zarflari.
Kara duzenegi rotada simulasyon saatine gore poza tasinir (V7/V8 kayit yontemi; fiziksel tekerlek surusu ve Nav2
degil). Odometri gurultulu benzetimdir (traj.simulate_odometry). Kazazede GT konumlari YALNIZ gt_*.json'a yazilir;
algilama, gorev uretimi ve rota secimi girdisi degildir (rota secimi algilanan konumlari kullanir).

  python3 live_runner_v9.py --world D2 --exp E2E [--reg-offset 0.35 0.0 1.5] [--out reports/live_v9]
Deneyler:
  E2E        dunyanin uc kazazedesi + sicak dikkat dagitici, tum alan taramasi, uc gorev
  E2E_KAYIK  E2E + kasitli hatali World->Map kaydi (--reg-offset dx dy dyaw_deg; kayit 'dogrulanmis' der)
  ID_YAKIN   kimlik incelemesi: iki kazazede yan yana (--pair-gap m), tek gorev
"""
import argparse
import gzip
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("RESCUE_WORKSPACE", str(Path.home() / "rescue_ugv"))
import traj  # noqa: E402
from live_runner_v8 import AERIAL_ALT, CHASSIS_Z, PARK, Live, Scene  # noqa: E402
from rig3 import RIG, rpy_to_quat, set_pose  # noqa: E402
from route_v9 import Grid, choose_viewpoint  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

import vla_interface as vi  # noqa: E402
from live_perception import LivePerception  # noqa: E402

AREA = (-14.0, -14.0, 14.0, 14.0)
STARTS = {"D2": (6.0, 13.0, math.pi), "W1": (-13.0, -12.0, 0.0)}
LOOK_WAIT_S = 1.0
POSE_PERIOD_S = 0.08
LOC_PERIOD_S = 1.0
# Gozlem noktasinda kucuk bakis degisikligi (Sahra'ya onerilen SMALL_VIEW_CHANGE, OBSERVATION_ADVISOR_BAKIS_HAREKETI.md):
# +-6 derece donusler, her pozda 1.0 s bekleme. Duragan kareler bagimsiz sayilmaz (0.05 m / 2 derece esigi degismedi);
# bu yuzden varis dogrulamasi icin bakis acisi bu esigi asacak kadar degistirilir. Her pozda 1 s beklenir: Gazebo
# yukunde kara karesi ~2 Hz islenir ve pozu degistirilen duzenegin ilk kareleri sensorler arasi DESYNC olabilir.
# 2 s pencerede en az iki farkli bakis bulunur. Toplam ~6 s.
OBS_PATTERN = [("wait", 1.0), ("turn", 6.0), ("wait", 1.0), ("turn", -12.0), ("wait", 1.0), ("turn", 12.0),
               ("wait", 1.0), ("turn", -6.0), ("wait", 1.0)]


def _gt_world_victims(sc):
    out = []
    for w in sc["world_victims"]:
        out.append({"id": w["id"], "model": w.get("model"), "center": list(w["center"][:2]), "source": "world_sdf"})
    return out


class E2E(Live):
    def setup_scene(self, sim, exp, pair_gap=None):
        """Kazazedeleri yerlestirir; GT listesi (yalniz degerlendirme) doner."""
        wk = self.wk
        lay = sim.layout
        gts = []
        pool = sim.pool
        if exp.startswith("E2E"):
            if wk == "W1":                       # iki V7 kazazedesi (on gorus) + dunyanin kazazedesi = 3
                for v in lay["victims"]:
                    h = v["views"]["on"]["victim"]
                    pool.put_human(h["kind"], 0, h["x"], h["y"], h["yaw"], h["pose"])
                    g = sim.victim_gt({"id": v["id"], "kind": h["kind"], "x": h["x"], "y": h["y"], "yaw": h["yaw"],
                                       "pose": h["pose"], "view": "on"})
                    gts.append({"id": v["id"], "center": [float(g["center"][0]), float(g["center"][1])],
                                "source": "placed", "kind": h["kind"], "pose": h["pose"]})
            gts += _gt_world_victims(self.sc)    # D2: dunyanin 3 kazazedesi; W1: victim_dummy_01
            if sim.dis:                          # sicak dikkat dagitici (insan degil)
                pool.put_like(sim.dis["kind"], sim.dis["x"], sim.dis["y"], sim.dis["yaw"])
        elif exp == "ID_YAKIN":
            v0 = lay["victims"][0]
            h = v0["views"]["on"]["victim"]
            u = np.array(v0["approach_unit"], float)
            perp = np.array([-u[1], u[0]])
            pool.put_human(h["kind"], 0, h["x"], h["y"], h["yaw"], h["pose"])
            g0 = sim.victim_gt({"id": "PAIR_A", "kind": h["kind"], "x": h["x"], "y": h["y"], "yaw": h["yaw"],
                                "pose": h["pose"], "view": "on"})
            h1 = lay["victims"][1]["views"]["on"]["victim"]
            # aralik GOVDE MERKEZLERI arasinda olculur: B'nin merkezi = A merkezi + perp * aralik
            c0 = np.array(g0["center"][:2], float)
            gb = sim.victim_gt({"id": "B0", "kind": h1["kind"], "x": 0.0, "y": 0.0, "yaw": h["yaw"],
                                "pose": h1["pose"], "view": "on"})
            cb_off = np.array(gb["center"][:2], float)
            x1, y1 = (c0 + perp * float(pair_gap) - cb_off).tolist()
            pool.put_human(h1["kind"], 0, x1, y1, h["yaw"], h1["pose"])
            g1 = sim.victim_gt({"id": "PAIR_B", "kind": h1["kind"], "x": x1, "y": y1, "yaw": h["yaw"],
                                "pose": h1["pose"], "view": "on"})
            gts = [{"id": "PAIR_A", "center": [float(g0["center"][0]), float(g0["center"][1])], "source": "placed"},
                   {"id": "PAIR_B", "center": [float(g1["center"][0]), float(g1["center"][1])], "source": "placed"}]
        for i in range(2):
            pool._put(sim.walls[i], *PARK)
        pool._put(sim.big, *PARK)
        return gts

    # ------------------------------------------------------------------ yardimcilar
    def _odom(self, lp, ox, oy, oth, map_odom=(0.0, 0.0, 0.0)):
        st = int(self.rig.clock_s * 1e9)
        lp.add_odometry(st, "rescue_ugv/odom", "rescue_ugv/chassis", (float(ox), float(oy), 0.0),
                        rpy_to_quat(0.0, 0.0, float(oth)))
        mx, my, mth = map_odom
        lp.add_transform(st, "map", "rescue_ugv/odom", (float(mx), float(my), 0.0), rpy_to_quat(0.0, 0.0, float(mth)))

    @staticmethod
    def _slam_correction(true_map_pose, odo_pose, rng, sig_xy=0.05, sig_yaw_deg=0.5):
        """Benzetilmis SLAM yerellestirmesi (slam_toolbox map->odom duzeltmesi gibi): tahmini map pozu = gercek map
        pozu + gurultu (sigma 5 cm, 0.5 derece); map_T_odom = map_T_base_tahmin * inv(odom_T_base).
        Algilama yalniz bu TF'i gorur (gercek sistemde SLAM'in yayinladigi TF)."""
        x, y, th = true_map_pose
        x += rng.normal(0, sig_xy)
        y += rng.normal(0, sig_xy)
        th += math.radians(rng.normal(0, sig_yaw_deg))
        ox, oy, oth = odo_pose
        mth = th - oth
        c, s = math.cos(mth), math.sin(mth)
        return x - (c * ox - s * oy), y - (s * ox + c * oy), mth

    def _place_ground(self, x, y, th):
        # Poz degismediyse Gazebo'ya tekrar gonderilmez: her set_pose bir gz servis cagrisi (ayri surec) ve gereksiz
        # cagri yuku kara sensorlerinin DESYNC olmasina yol aciyordu (ilk D2 kosularinda karelerin %34'u).
        key = (round(x, 3), round(y, 3), round(th, 4))
        if key == getattr(self, "_last_ground_pose", None):
            return
        self._last_ground_pose = key
        cx = x + self.cam_off[0] * math.cos(th) - self.cam_off[1] * math.sin(th)
        cy = y + self.cam_off[0] * math.sin(th) + self.cam_off[1] * math.cos(th)
        set_pose(self.sc["world"], RIG, cx, cy, CHASSIS_Z + self.cam_off[2], 0.0, 0.0, th)

    def _ground_step(self, lp, last, log, tau, phase):
        pr = self.pair(last["g"])
        if pr is None:
            return None
        st_rgb, msgs, _ok = pr
        last["g"] = st_rgb
        rgb, th, dep = self._frame(msgs)
        stamps = {k: int(self.rig.stamp(m) * 1e9) for k, m in msgs.items()}
        env = lp.process_ground(stamps["rgb"], rgb, th, dep, stamps, now_ns=int(self.rig.clock_s * 1e9))
        self._log(env, log, tau, phase)
        return env

    @staticmethod
    def _log(env, log, tau, phase):
        env["tau_s"] = round(tau, 2)
        env["phase"] = phase
        log.write(vi.to_json(env) + "\n")

    # ------------------------------------------------------------------ deney
    def run_e2e(self, exp, gts, lp, reg_offset=(0.0, 0.0, 0.0), max_tasks=3, session="v9demo"):
        rig, world = self.rig, self.sc["world"]
        sx, sy, syaw = STARTS[self.wk]
        dx, dy, dyaw = reg_offset
        lp.world_map.set_from_registration({
            "world_from_map": {"xy_m": [sx + dx, sy + dy], "yaw_deg": math.degrees(syaw) + dyaw},
            "registration_validated": True, "p90_nn_error_m": 0.05, "ground_truth_used": False,
            "source": "sim_start_pose" + ("" if reg_offset == (0.0, 0.0, 0.0) else "_PERTURBED_TEST")})
        lp.set_map_validation(True, "canli: map = odom baslangic pozu")
        out = self.out
        log = gzip.open(out / f"{exp}.jsonl.gz", "wt")
        rig._drain(0.2)
        t0 = rig.clock_s
        t_wall0 = time.time()
        last = {"g": None}
        # ---------------- 1) HAVA TARAMASI
        survey = lp.start_survey(self.area, AERIAL_ALT, side_overlap=0.5, along_step_m=2.0)
        wps = survey.plan_waypoints()
        self._place_ground(sx, sy, syaw)
        n_a = n_g = 0
        last_odo = -1e9
        for (ax, ay, az) in wps:
            set_pose(world, self.ar.RIG, float(ax), float(ay), float(az), 0.0, math.pi / 2, 0.0)
            t_set = rig.clock_s
            got = False
            end = time.monotonic() + 20
            while time.monotonic() < end:
                rig.rclpy.spin_once(rig.node, timeout_sec=0.01)
                tau = rig.clock_s - t0
                if rig.clock_s - last_odo >= POSE_PERIOD_S:
                    self._odom(lp, 0.0, 0.0, 0.0)
                    last_odo = rig.clock_s
                if self._ground_step(lp, last, log, tau, "survey") is not None:
                    n_g += 1
                if len(self.last_a) == 3:
                    sts = {k: rig.stamp(m) for k, m in self.last_a.items()}
                    if min(sts.values()) >= t_set + 0.25 and max(sts.values()) - min(sts.values()) <= 0.05:
                        rgb, th, dep = self._frame(self.last_a)
                        st = int(sts["rgb"] * 1e9)
                        for dt in (-10**8, 10**8):
                            lp.add_aerial_transform(st + dt, "map", "aerial_recon/sensor_link/aerial_rgb_optical",
                                                    (float(ax), float(ay), float(az)), self.ar.Q_DOWN)
                        env = lp.process_aerial(st, rgb, th, dep, {k: int(v * 1e9) for k, v in sts.items()},
                                                now_ns=int(rig.clock_s * 1e9))
                        self._log(env, log, tau, "survey")
                        n_a += 1
                        got = True
                        break
            if not got:
                print("UYARI: hava karesi gelmedi", ax, ay, flush=True)
        set_pose(world, self.ar.RIG, *PARK)
        t_survey_end = rig.clock_s
        srep = lp.finish_survey(int(t_survey_end * 1e9))
        tasks, cands = lp.r18_tasks(session, int(t_survey_end * 1e9))
        (out / f"{exp}_survey.json").write_text(json.dumps(srep, indent=1))
        (out / f"{exp}_r18_candidates.json").write_text(json.dumps(cands, indent=1))
        (out / f"{exp}_r18_tasks.json").write_text(json.dumps(tasks, indent=1))
        print("TARAMA", exp, "kare", n_a, "kapsama", srep["coverage"]["covered_fraction"], "kazazede",
              [(r["victim_id"], r["status"], r["map_xy"]) for r in srep["victims"]], "gorev", len(tasks), flush=True)
        # ---------------- 2) KARA: gorevler (R18 benzetimi)
        grid = Grid(np.load(ROOT / f"sim_test/maps/{self.wk}_height.npy"))
        wm = lp.world_map
        # rota dunya cercevesinde: algilanan map konumu -> dunya (gorevdeki donusumle; GT degil)
        targets_world = {t["target_id"]: tuple(wm.map_to_world(t["target_xy_map"])) for t in tasks}
        others = [tuple(wm.map_to_world(r["map_xy"])) for r in srep["victims"]]
        cmds, plan, cur = [], [], (sx, sy)
        todo = list(tasks)
        while todo and len(plan) < max_tasks:
            todo.sort(key=lambda t: math.hypot(targets_world[t["target_id"]][0] - cur[0],
                                               targets_world[t["target_id"]][1] - cur[1]))
            t = todo.pop(0)
            tw = targets_world[t["target_id"]]
            vp = choose_viewpoint(grid, cur, tw, [o for o in others if math.hypot(o[0] - tw[0], o[1] - tw[1]) > 0.5],
                                  obs_range=t["observation_range"])
            if vp is None:
                plan.append({"task": t, "viewpoint": None, "result": "NO_VIEWPOINT"})
                continue
            for x, y in vp["waypoints"][1:]:
                cmds.append(("goto", x, y))
            cmds += [("face", tw[0], tw[1]), ("wait", LOOK_WAIT_S), ("goto", *vp["observe_xy"]),
                     ("face", tw[0], tw[1])]
            i_obs = len(cmds)
            cmds += OBS_PATTERN * self.obs_repeat     # --obs-repeat: ek bakis turlari (Supervisor ek gozlem istegi benzetimi)
            plan.append({"task": t, "viewpoint": vp, "cmd_index_obs": i_obs, "cmd_index_end": len(cmds)})
            cur = tuple(vp["observe_xy"])
            if getattr(self, "alt_view", False):       # V9.1: ALTERNATIVE_VIEW onerisi benzetimi (yalniz ilk bakis dogrulamazsa sayilir)
                vp2 = choose_viewpoint(grid, cur, tw, [o for o in others if math.hypot(o[0] - tw[0], o[1] - tw[1]) > 0.5],
                                       obs_range=t["observation_range"], avoid_ray_deg=vp["ray_deg"])
                if vp2 is not None:
                    for x, y in vp2["waypoints"][1:]:
                        cmds.append(("goto", x, y))
                    cmds += [("face", tw[0], tw[1]), ("wait", LOOK_WAIT_S), ("goto", *vp2["observe_xy"]),
                             ("face", tw[0], tw[1])]
                    i2 = len(cmds)
                    cmds += OBS_PATTERN * self.obs_repeat
                    plan.append({"task": t, "viewpoint": vp2, "cmd_index_obs": i2, "cmd_index_end": len(cmds),
                                 "alternative_view_of_ray_deg": vp["ray_deg"]})
                    cur = tuple(vp2["observe_xy"])
        tr = traj.generate((sx, sy, syaw), [tuple(c) for c in cmds]) if cmds else None
        # her gorevin dogrulama aninin (gozlem bekleme sonu) sim zamani: komutlari parca parca uretip sureyi bul
        if tr is not None:
            for p in plan:
                if p.get("viewpoint") is None:
                    continue
                p["t_verify"] = float(traj.generate((sx, sy, syaw), [tuple(c) for c in cmds[:p["cmd_index_end"]]])[-1, 0])
                p["t_obs_start"] = float(traj.generate((sx, sy, syaw), [tuple(c) for c in cmds[:p["cmd_index_obs"]]])[-1, 0])
            lim = traj.check_limits(tr)
            if not lim["ok"]:
                raise SystemExit(f"kinematic limits violated {lim}")
            odo, odo_info = traj.simulate_odometry(tr, seed=zlib.crc32(exp.encode()))
            odo = np.array(odo)
            dur = max([float(tr[-1, 0])] + [p["t_verify"] for p in plan if p.get("t_verify") is not None]) + 1.0
        else:
            dur, odo_info = 0.0, None
        rng_loc = np.random.default_rng(zlib.crc32(exp.encode()) + 7)
        map_odom, last_loc = (0.0, 0.0, 0.0), -1e9
        loc_info = {"mode": self.loc, "update_period_s": LOC_PERIOD_S, "sigma_xy_m": 0.05, "sigma_yaw_deg": 0.5,
                    "note": "slam: benzetilmis SLAM map->odom duzeltmesi (gercek poz + gurultu); odom: map=odom, "
                            "yalniz tekerlek odometrisi (kayma birikir)"}
        tg0 = rig.clock_s
        last_pose_t = -1e9
        pending = [p for p in plan if p.get("t_verify") is not None]
        verifs = []
        verified_ids = set()
        while tr is not None:
            rig.rclpy.spin_once(rig.node, timeout_sec=0.01)
            tau_g = rig.clock_s - tg0
            if tau_g > dur and not pending:      # bekleyen gorev sonucu yazilmadan cikilmaz (sim saati kare basina
                break                            # 1 s'den fazla ilerleyebilir)
            if rig.clock_s - last_pose_t >= POSE_PERIOD_S:
                x, y, th = traj.pose_at(tr, min(tau_g, float(tr[-1, 0])))
                self._place_ground(x, y, th)
                last_pose_t = rig.clock_s
                k = min(int(np.searchsorted(odo[:, 0], min(tau_g, odo[-1, 0]))), len(odo) - 1)
                if self.loc == "slam" and tau_g - last_loc >= LOC_PERIOD_S:
                    c0, s0 = math.cos(-syaw), math.sin(-syaw)
                    mxy = (c0 * (x - sx) - s0 * (y - sy), s0 * (x - sx) + c0 * (y - sy))
                    map_odom = self._slam_correction((mxy[0], mxy[1], th - syaw), tuple(odo[k, 1:4]), rng_loc)
                    last_loc = tau_g
                self._odom(lp, odo[k, 1], odo[k, 2], odo[k, 3], map_odom)
            env = self._ground_step(lp, last, log, rig.clock_s - t0, "ground")
            if env is not None:
                n_g += 1
                # Gozlem suresi boyunca her kara karesinde dogrulama sorgusu (Supervisor'in OBSERVING sirasinda sormasi
                # gibi). Ilk SAME_VICTIM_VERIFIED karar kaydidir: o anda gorev yoneticisi benzetimi mark_reported cagirir.
                for p in pending:
                    if p.get("alternative_view_of_ray_deg") is not None and p["task"]["target_id"] in verified_ids:
                        continue            # ilk bakista dogrulandi: ikinci bakis gerekmez
                    if p["t_obs_start"] <= tau_g <= p["t_verify"]:
                        r = lp.verify_arrival(p["task"]["target_id"], env["stamp_ns"])
                        p.setdefault("samples", []).append({"tau": round(tau_g - p["t_obs_start"], 2),
                                                            "status": r["status"]})
                        if r["status"] == "SAME_VICTIM_VERIFIED" and p.get("first_verified") is None:
                            p["first_verified"] = round(tau_g - p["t_obs_start"], 2)
                            p["verified_result"] = r
                            lp.mark_reported(r.get("victim_id") or p["task"]["target_id"], env["stamp_ns"])
                            verified_ids.add(p["task"]["target_id"])
            for p in list(pending):
                if tau_g >= p["t_verify"]:
                    if p.get("alternative_view_of_ray_deg") is not None and p["task"]["target_id"] in verified_ids \
                            and p.get("first_verified") is None:
                        p["result"] = {"status": "SKIPPED_ALREADY_VERIFIED", "target_id": p["task"]["target_id"]}
                        pending.remove(p)
                        print("DOGRULAMA", p["task"]["target_id"], "ikinci_bakis_gerekmedi", flush=True)
                        continue
                    stamp = int((last["g"] or rig.clock_s) * 1e9)
                    r = lp.verify_arrival(p["task"]["target_id"], stamp)
                    p["end_of_stay"] = {"status": r["status"], "reasons": r.get("reasons")}
                    p["result"] = p.get("verified_result") or r
                    n_s = len(p.get("samples", []))
                    p["verified_sample_fraction"] = None if not n_s else round(
                        sum(s["status"] == "SAME_VICTIM_VERIFIED" for s in p["samples"]) / n_s, 3)
                    verifs.append(p["result"])
                    pending.remove(p)
                    if p.get("alternative_view_of_ray_deg") is not None:
                        print("IKINCI_BAKIS", p["viewpoint"]["ray_deg"], "ilk_bakis", p["alternative_view_of_ray_deg"], flush=True)
                    print("DOGRULAMA", p["task"]["target_id"], p["result"]["status"], "ilk", p.get("first_verified"),
                          "son", r["status"], "oran", p["verified_sample_fraction"], flush=True)
        log.close()
        t_end = rig.clock_s
        env = lp.tick(int(t_end * 1e9))
        panel = lp.export_panel(out / f"{exp}_panel", env, tasks, title=f"RESCUE V9 · {self.wk} {exp}")
        wmc = lp.world_map_check()
        (out / f"{exp}_plan.json").write_text(json.dumps(
            [{k: v for k, v in p.items() if k != "task"} | {"task_id": p["task"]["task_id"],
                                                            "target_id": p["task"]["target_id"]} for p in plan],
            indent=1, default=str))
        (out / f"{exp}_world_map_check.json").write_text(json.dumps(wmc, indent=1))
        (out / f"{exp}_final_envelope.json").write_text(vi.to_json(env, indent=1))
        gt = {"WARNING": "YALNIZ degerlendirme; algilamaya, gorev uretimine ve rotaya girdi degildir.", "exp": exp,
              "world": self.wk, "victims": gts, "true_world_from_map": {"xy_m": [sx, sy], "yaw_rad": syaw},
              "registration_offset_applied": list(reg_offset), "area": list(self.area), "obs_repeat": self.obs_repeat, "aerial_alt_m": AERIAL_ALT,
              "survey_waypoints": len(wps), "frames": {"ground": n_g, "aerial": n_a},
              "sim_s": round(t_end - t0, 2), "wall_s": round(time.time() - t_wall0, 1),
              "odometry_noise": odo_info, "localization": loc_info, "perf": lp.perf(), "events": lp.mgr.events,
              "reported_log": lp.mgr.reported_log,
              "traj_gt": [] if tr is None else [[round(float(r[0]), 2), round(float(r[1]), 3), round(float(r[2]), 3),
                                                 round(float(r[3]), 3)] for r in tr[::50]]}
        (out / f"gt_{exp}.json").write_text(json.dumps(gt, indent=1, default=str))
        print("DONE", exp, "g", n_g, "a", n_a, "sim_s", gt["sim_s"], "wall_s", gt["wall_s"], flush=True)
        return gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="D2")
    ap.add_argument("--exp", default="E2E")
    ap.add_argument("--reg-offset", nargs=3, type=float, default=[0.0, 0.0, 0.0])
    ap.add_argument("--pair-gap", type=float, default=0.9)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--loc", choices=["slam", "odom"], default="slam")
    ap.add_argument("--area", nargs=4, type=float, default=list(AREA))
    ap.add_argument("--obs-repeat", type=int, default=1)
    ap.add_argument("--alt-view", action="store_true", help="V9.1: dogrulanmazsa >= 90 derece farkli yonden ikinci bakis")
    ap.add_argument("--out", default=str(ROOT / "reports/live_v9"))
    a = ap.parse_args()
    sim = Scene(a.world)
    tag = a.tag or a.exp
    live = E2E(a.world, Path(a.out) / a.world)
    live.loc = a.loc
    live.area = tuple(a.area)
    live.obs_repeat = max(1, a.obs_repeat)
    live.alt_view = bool(a.alt_view)
    try:
        gts = live.setup_scene(sim, a.exp, a.pair_gap)
        time.sleep(1.5)
        lp = LivePerception()
        live.run_e2e(tag, gts, lp, reg_offset=tuple(a.reg_offset), max_tasks=99)
    finally:
        live.close()


if __name__ == "__main__":
    main()
