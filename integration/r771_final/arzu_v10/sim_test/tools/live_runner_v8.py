#!/usr/bin/env python3
"""V8 CANLI deneyler: Gazebo calisirken (gz sim -s -r <dunya>) LivePerception'i ROS2 akisindan besler.

Sensor duzenegi (kara: RGB+termal+derinlik, hava: RGB+termal+derinlik) Gazebo'da SUREKLI yayin yapar; robot rotada simulasyon
saatine gore hareket eder (duzenek her ~0.1 s sim'de poza tasinir; fiziksel tekerlek surusu degil, V7 kayit yontemiyle ayni).
Algilama dongusu gelen her RGB kareyi son termal/derinlikle birlestirir; modeller bir kez yuklenir.
Kazazede GT konumlari YALNIZ degerlendirme dosyasina (gt_*.json) yazilir; algilamaya girdi degildir.

  python3 live_runner_v8.py --world W1 --exp E1_takip [--out reports/live]
Deneyler: E1_takip E2_duvar E3_ortulme E4_kayip E5_tekrar E6_yakin E7_sensor E8_uc_kazazede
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

ROOT = Path(__file__).resolve().parents[2]            # perception_runtime_v8
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("RESCUE_WORKSPACE", str(Path.home() / "rescue_ugv"))
import traj  # noqa: E402
from rig3 import RIG, Rig, create, robot_camera_offset, rpy_to_quat, set_pose, to_array  # noqa: E402
from scenarios import SCENARIOS  # noqa: E402

import vla_interface as vi  # noqa: E402
from live_perception import LivePerception  # noqa: E402
from map_frame import WorldMapTransform  # noqa: E402

CHASSIS_Z = 0.21
PARK = (60.0, 60.0, -5.0)
AERIAL_ALT = 15.0
EXTRA_KIND, EXTRA_POSE = "carlos_toz", "yuzustu"      # E8 ucuncu kazazede (V7 W2 yerlesiminden)
POSE_PERIOD_S = 0.08          # sim s: ground rig pozu guncelleme
AERIAL_PERIOD_S = 1.0         # sim s: hava isleme periyodu (123 ms/kare; hava hizli hareket etmez)


def unit(a):
    a = np.asarray(a, float)
    return a / max(np.linalg.norm(a), 1e-9)


def approach_cmds(c, u, d_from, d_to, extra=()):
    """Hedefe (merkez c) u yonunden (robot -> hedef birim vektor) d_from -> d_to m surekli yaklasma."""
    c, u = np.asarray(c, float), unit(u)
    p0, p1 = c - u * d_from, c - u * d_to
    start = (float(p0[0]), float(p0[1]), math.atan2(u[1], u[0]))
    cmds = [("face", float(c[0]), float(c[1])), ("goto", float(p1[0]), float(p1[1])), ("face", float(c[0]), float(c[1]))]
    return start, cmds + list(extra)


def build_experiment(exp, layout, view="on"):
    """-> dict(humans=[(vic_idx, x, y, yaw, kind, pose)], wall=None|dict, start, cmds, drops=[...], aerial_xy, gt_ids)"""
    v0, v1 = layout["victims"][0], layout["victims"][1]
    h0 = v0["views"][view]["victim"]
    h1 = v1["views"][view]["victim"]
    c0 = np.array(v0["views"][view]["center_gt"][:2])
    c1 = np.array(v1["views"][view]["center_gt"][:2])
    u = unit(v0["approach_unit"])
    perp = np.array([-u[1], u[0]])
    humans = [(0, h0["x"], h0["y"], h0["yaw"], h0["kind"], h0["pose"]), (1, h1["x"], h1["y"], h1["yaw"], h1["kind"], h1["pose"])]
    ex = {"humans": humans, "wall": None, "drops": [], "report": False, "walls_layout": view != "on"}
    mid = (c0 + c1) / 2
    ex["aerial_xy"] = (float(mid[0]), float(mid[1]))
    if exp == "E1_takip":
        ex["start"], ex["cmds"] = approach_cmds(c0, u, 8.6, 1.8, [("wait", 2.0)])
    elif exp == "E2_duvar":
        # kazazede ile robot arasina buyuk dikey levha; robot once duvara yaklasir, sonra yandan dolanir
        wall_c = c0 - u * 3.2
        ex["wall"] = {"x": float(wall_c[0]), "y": float(wall_c[1]), "z": 0.8, "yaw": math.atan2(perp[1], perp[0]),
                      "size": [3.4, 1.6, 0.15]}
        p5 = c0 - u * 6.0
        p_side = c0 - u * 5.5 + perp * 3.2
        p_front = c0 - u * 2.4 + perp * 2.6
        start = (float((c0 - u * 8.6)[0]), float((c0 - u * 8.6)[1]), math.atan2(u[1], u[0]))
        ex["start"] = start
        ex["cmds"] = [("face", float(c0[0]), float(c0[1])), ("goto", float(p5[0]), float(p5[1])), ("wait", 3.0),
                      ("goto", float(p_side[0]), float(p_side[1])), ("face", float(c0[0]), float(c0[1])),
                      ("goto", float(p_front[0]), float(p_front[1])), ("face", float(c0[0]), float(c0[1])), ("wait", 3.0)]
    elif exp == "E3_ortulme":
        ex["start"], ex["cmds"] = approach_cmds(c0, u, 8.6, 2.0, [("wait", 2.0)])
        ex["walls_layout"] = True
    elif exp == "E4_kayip":
        p_mid = c0 - u * 3.8
        start = (float((c0 - u * 8.6)[0]), float((c0 - u * 8.6)[1]), math.atan2(u[1], u[0]))
        ex["start"] = start
        ex["cmds"] = [("face", float(c0[0]), float(c0[1])), ("goto", float(p_mid[0]), float(p_mid[1])),
                      ("face", float(c0[0]), float(c0[1])), ("wait", 3.0),
                      ("turn", 180.0), ("wait", 11.0), ("face", float(c0[0]), float(c0[1])), ("wait", 5.0)]
    elif exp == "E5_tekrar":
        p_near = c0 - u * 2.6
        p_far = c0 - u * 8.0
        start = (float((c0 - u * 7.0)[0]), float((c0 - u * 7.0)[1]), math.atan2(u[1], u[0]))
        ex["start"] = start
        ex["cmds"] = [("face", float(c0[0]), float(c0[1])), ("goto", float(p_near[0]), float(p_near[1])),
                      ("face", float(c0[0]), float(c0[1])), ("wait", 8.0),
                      ("turn", 180.0), ("goto", float(p_far[0]), float(p_far[1])), ("wait", 10.0),
                      ("face", float(c0[0]), float(c0[1])), ("goto", float(p_near[0]), float(p_near[1])),
                      ("face", float(c0[0]), float(c0[1])), ("wait", 4.0)]
        ex["report"] = True
    elif exp == "E6_yakin":
        # ikinci kazazede ilkinin 1.3 m yanina tasinir (iki ayri kisi, ayri kimlik beklenir)
        c1n = c0 + perp * 1.3
        h1n = (1, float(c1n[0]), float(c1n[1]), h1["yaw"], h1["kind"], h1["pose"])
        ex["humans"] = [humans[0], h1n]
        mid2 = (c0 + c1n) / 2
        ex["aerial_xy"] = (float(mid2[0]), float(mid2[1]))
        ex["start"], ex["cmds"] = approach_cmds(mid2, u, 8.6, 2.6, [("wait", 3.0)])
        ex["moved_second"] = [float(c1n[0]), float(c1n[1])]
    elif exp == "E8_uc_kazazede":
        # uc kazazede ayni gorevde: yatan (c0), oturan (c0 + 1.6 m), yuzustu yatan (c0 - 1.6 m)
        c1n, c2n = c0 + perp * 1.6, c0 - perp * 1.6
        h1n = (1, float(c1n[0]), float(c1n[1]), h1["yaw"], h1["kind"], h1["pose"])
        h2n = (2, float(c2n[0]), float(c2n[1]), h0["yaw"], EXTRA_KIND, EXTRA_POSE)
        ex["humans"] = [humans[0], h1n, h2n]
        ex["aerial_xy"] = (float(c0[0]), float(c0[1]))
        ex["start"], ex["cmds"] = approach_cmds(c0, u, 8.6, 2.6, [("wait", 4.0)])
    elif exp == "E7_sensor":
        ex["start"], ex["cmds"] = approach_cmds(c0, u, 8.6, 2.4, [("wait", 6.0)])
        ex["drops"] = [(8.0, 11.0, "thermal"), (13.0, 16.0, "depth"), (18.0, 22.0, "all")]
    else:
        raise SystemExit("bilinmeyen deney " + exp)
    return ex


class Scene:
    def __init__(self, world_key, extra_kind=None):
        import scene as scn
        from scene_geom import victim_gt
        self.sc = SCENARIOS[world_key]
        os.environ["RESCUE_WORLD_NAME"] = self.sc["world"]
        scn.WORLD = self.sc["world"]
        self.scn, self.victim_gt = scn, victim_gt
        self.layout = json.loads((ROOT / "sim_test/plans/V7_layout.json").read_text())[world_key]
        vics = self.layout["victims"]
        dis = self.layout["distractor"]
        counts = {v["kind"]: 1 for v in vics}
        if extra_kind:
            counts[extra_kind] = 1
        self.pool = scn.Scene(counts, n_occ=0, n_block=0, n_shade=0, n_decoy=0,
                              like_kinds=[dis["kind"]] if dis else [])
        have = scn.existing_models().split()
        self.walls = []
        for i in range(2):
            n = f"x_v7wall_{i}"
            if n not in have:
                ok, msg = scn._create(scn.occluder_sdf(n, 1.2, 0.6, 0.12), *PARK)
                if not ok:
                    raise SystemExit("WALL_SPAWN_FAILED " + msg)
            self.walls.append(n)
        self.big = "x_v8wall"
        if self.big not in have:
            ok, msg = scn._create(scn.occluder_sdf(self.big, 3.4, 1.6, 0.15), *PARK)
            if not ok:
                raise SystemExit("BIGWALL_SPAWN_FAILED " + msg)
        self.dis = dis

    def place(self, ex, view):
        """Kazazedeleri, levhalari ve dikkat dagiticiyi deney yerlesimine tasir; GT (yalniz degerlendirme) doner."""
        pool, layout = self.pool, self.layout
        gts = []
        for i, (idx, x, y, yaw, kind, pose) in enumerate(ex["humans"]):
            pool.put_human(kind, 0, x, y, yaw, pose)
            g = self.victim_gt({"id": layout["victims"][idx]["id"] if idx < 2 else "EXTRA_3", "kind": kind, "x": x, "y": y, "yaw": yaw, "pose": pose, "view": view})
            g["id"] = layout["victims"][idx]["id"] if idx < 2 else "EXTRA_3"
            gts.append(g)
        # katmanli levhalar: ortulme gorusu (E3) icin layout'taki duvarlar, aksi halde park
        for i in range(2):
            w = layout["victims"][i]["views"][view]["wall"] if ex.get("walls_layout") else None
            if w is not None:
                pool._put(self.walls[i], w["x"], w["y"], w["z"], roll=w["tilt"], yaw=w["yaw"])
            else:
                pool._put(self.walls[i], *PARK)
        if ex.get("wall"):
            w = ex["wall"]
            pool._put(self.big, w["x"], w["y"], w["z"], yaw=w["yaw"])
        else:
            pool._put(self.big, *PARK)
        if self.dis:
            pool.put_like(self.dis["kind"], self.dis["x"], self.dis["y"], self.dis["yaw"])
        return gts


class Live:
    """Gazebo akisi: kara duzenegi (Rig) + hava duzenegi; algilama dongusu bu sinifin run() icinde."""

    def __init__(self, world_key, out_dir):
        self.wk = world_key
        self.sc = SCENARIOS[world_key]
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.rig = Rig(self.sc["world"], ROOT / "sim_test/logs")
        import aerial_record as ar
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        import subprocess
        self.ar = ar
        self.last_a = {}
        for k, t in ar.TOPICS.items():
            self.rig.node.create_subscription(Image, t, lambda m, key=k: self.last_a.__setitem__(key, m),
                                              qos_profile_sensor_data)
        tl = subprocess.run(["gz", "topic", "-l"], capture_output=True, text=True, timeout=15).stdout
        if ar.TOPICS["rgb"] not in tl:
            ok, msg = create(self.sc["world"], ar.aerial_sdf(), 0.0, 0.0, AERIAL_ALT, 0.0, math.pi / 2, 0.0)
            if not ok:
                raise SystemExit("AERIAL_RIG_SPAWN_FAILED " + msg)
        args = [f"{t}@sensor_msgs/msg/Image[gz.msgs.Image" for t in ar.TOPICS.values()]
        self.br = subprocess.Popen(["ros2", "run", "ros_gz_bridge", "parameter_bridge", *args, "--ros-args", "-r",
                                    "__node:=bridge_v8_aerial"],
                                   stdout=open(ROOT / "sim_test/logs/bridge_v8_aerial.log", "w"),
                                   stderr=subprocess.STDOUT)
        end = time.monotonic() + 60
        while time.monotonic() < end and len(self.last_a) < 3:
            self.rig.rclpy.spin_once(self.rig.node, timeout_sec=0.1)
        if len(self.last_a) < 3:
            raise SystemExit("AERIAL_NO_FRAMES")
        self.cam_off = robot_camera_offset()
        import collections
        from rig3 import TOPICS as GT
        self.buf = {k: collections.deque(maxlen=10) for k in GT}
        for k, t in GT.items():
            self.rig.node.create_subscription(Image, t, lambda m, key=k: self.buf[key].append(m),
                                              qos_profile_sensor_data)

    def pair(self, last_stamp, max_skew=0.05):
        """Yaklasik zaman eslestirme: en yeni RGB icin termal/derinlik mesajlari en yakin damgayla secilir.
        Donus: (damga_s, {rgb,thermal,depth}, esli_mi) ya da None. Esleme yoksa ve 0.3 s gectiyse eslesmemis haliyle
        verilir (eszamanlilik bozuk -> StreamGuard DESYNC isaretler)."""
        st = self.rig.stamp
        for m in reversed(self.buf["rgb"]):
            s = st(m)
            if last_stamp is not None and s <= last_stamp:
                return None
            part, ok = {}, True
            for k in ("thermal", "depth"):
                b = min(self.buf[k], key=lambda x: abs(st(x) - s), default=None)
                part[k] = b
                ok &= b is not None and abs(st(b) - s) <= max_skew
            newest = max([st(self.buf[k][-1]) for k in ("thermal", "depth") if self.buf[k]] or [0.0])
            if ok or (newest - s) > 0.3:
                return s, {"rgb": m, **{k: v for k, v in part.items() if v is not None}}, ok
        return None

    def close(self):
        set_pose(self.sc["world"], self.ar.RIG, *PARK)
        self.br.terminate()
        self.rig.close()

    @staticmethod
    def _frame(last):
        enc = last["rgb"].encoding
        rgb = to_array(last["rgb"], np.uint8, 3)
        if enc.lower().startswith("bgr"):
            rgb = rgb[:, :, ::-1].copy()
        return rgb, to_array(last["thermal"], np.uint16), to_array(last["depth"], np.float32)

    def run(self, exp, ex, gts, lp, seed=0):
        rig, world = self.rig, self.sc["world"]
        tr = traj.generate(ex["start"], [tuple(c) for c in ex["cmds"]])
        lim = traj.check_limits(tr)
        if not lim["ok"]:
            raise SystemExit(f"kinematic limits violated {lim}")
        odo, _ = traj.simulate_odometry(tr, seed=seed or zlib.crc32(exp.encode()))
        odo = np.array(odo)
        dur = float(tr[-1, 0]) + 1.0
        sx, sy, syaw = ex["start"]
        wm = WorldMapTransform()
        wm.set_from_registration({"world_from_map": {"xy_m": [sx, sy], "yaw_deg": math.degrees(syaw)},
                                  "registration_validated": True, "source": "sim_start_pose",
                                  "p90_nn_error_m": 0.05})
        lp.world_map.__dict__.update(wm.__dict__)
        lp.set_map_validation(True, "canli: map = odom baslangic pozu")
        ax, ay = ex["aerial_xy"]
        log = gzip.open(self.out / f"{exp}.jsonl.gz", "wt")
        envs_meta = []
        rig._drain(0.2)
        t0 = rig.clock_s
        last_pose_t = -1e9
        last_rgb = {"g": None}
        last_aer_t = -1e9
        last_a_stamp = None
        frozen = {}                     # sensor kaybi: dondurulmus son mesajlar
        reported = set()
        n_g = n_a = n_tick = 0
        t_wall0 = time.time()
        last_tick = -1.0
        all_drop_prev = False
        while True:
            rig.rclpy.spin_once(rig.node, timeout_sec=0.01)
            ts = rig.clock_s
            if ts is None:
                continue
            tau = ts - t0
            if tau > dur:
                break
            now_ns = int(ts * 1e9)
            if ts - last_pose_t >= POSE_PERIOD_S:
                x, y, th = traj.pose_at(tr, min(tau, float(tr[-1, 0])))
                cx = x + self.cam_off[0] * math.cos(th) - self.cam_off[1] * math.sin(th)
                cy = y + self.cam_off[0] * math.sin(th) + self.cam_off[1] * math.cos(th)
                set_pose(world, RIG, cx, cy, CHASSIS_Z + self.cam_off[2], 0.0, 0.0, th)
                last_pose_t = rig.clock_s
                k = int(np.searchsorted(odo[:, 0], min(tau, odo[-1, 0])))
                k = min(k, len(odo) - 1)
                ox, oy, oth = odo[k, 1], odo[k, 2], odo[k, 3]
                st_odom = int(rig.clock_s * 1e9)
                lp.add_odometry(st_odom, "rescue_ugv/odom", "rescue_ugv/chassis", (float(ox), float(oy), 0.0),
                                rpy_to_quat(0.0, 0.0, float(oth)))
                lp.add_transform(st_odom, "map", "rescue_ugv/odom", (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
            # --- sensor kaybi pencereleri (deney betigi tanimlar)
            drop = None
            for a0, a1, what in ex["drops"]:
                if a0 <= tau < a1:
                    drop = what
            # --- kara: yeni RGB karesi
            pr = self.pair(last_rgb["g"])
            if pr is not None:
                st_rgb, msgs0, _ok = pr
                if True:
                    last_rgb["g"] = st_rgb
                    if drop == "all":
                        all_drop_prev = True
                    else:
                        msgs = dict(msgs0)
                        for s in ("thermal", "depth"):
                            if drop == s:
                                msgs[s] = frozen.setdefault(s, msgs[s])        # donmus sensor: eski mesaj (eski damga)
                            else:
                                frozen.pop(s, None)
                        rgb, th, dep = self._frame(msgs)
                        stamps = {k: int(rig.stamp(m) * 1e9) for k, m in msgs.items()}
                        arrays = {"thermal": th, "depth": dep}
                        if drop == "depth":
                            arrays["depth"] = None                          # derinlik yok
                            stamps.pop("depth", None)
                        env = lp.process_ground(stamps["rgb"], rgb, arrays["thermal"], arrays["depth"], stamps,
                                                now_ns=int(rig.clock_s * 1e9))
                        self._handle(env, exp, ex, lp, reported, log, tau, drop)
                        n_g += 1
                        all_drop_prev = False
            # --- hava: periyodik (hava duzenegi kucuk dairesel gezinti yapar -> bagimsiz kareler)
            if ts - last_aer_t >= AERIAL_PERIOD_S:
                ph = tau * 0.4
                px, py = ax + 0.4 * math.cos(ph), ay + 0.4 * math.sin(ph)
                set_pose(world, self.ar.RIG, float(px), float(py), AERIAL_ALT, 0.0, math.pi / 2, 0.0)
                t_set = rig.clock_s
                last_aer_t = rig.clock_s
                self._aer_pending = (px, py, t_set)
            if getattr(self, "_aer_pending", None) is not None and len(self.last_a) == 3:
                px, py, t_set = self._aer_pending
                sts = {k: rig.stamp(m) for k, m in self.last_a.items()}
                if min(sts.values()) >= t_set + 0.25 and max(sts.values()) - min(sts.values()) <= 0.05 and \
                        sts["rgb"] != last_a_stamp:
                    last_a_stamp = sts["rgb"]
                    self._aer_pending = None
                    rgb, th, dep = self._frame(self.last_a)
                    st = int(sts["rgb"] * 1e9)
                    lp.add_aerial_transform(st - 10**8, "map", "aerial_recon/sensor_link/aerial_rgb_optical",
                                            (float(px), float(py), AERIAL_ALT), self.ar.Q_DOWN)
                    lp.add_aerial_transform(st + 10**8, "map", "aerial_recon/sensor_link/aerial_rgb_optical",
                                            (float(px), float(py), AERIAL_ALT), self.ar.Q_DOWN)
                    env = lp.process_aerial(st, rgb, th, dep, {k: int(v * 1e9) for k, v in sts.items()},
                                            now_ns=int(rig.clock_s * 1e9))
                    self._handle(env, exp, ex, lp, reported, log, tau, None)
                    n_a += 1
            # --- tum akis durdu / kare yok: zamanlayici (durum yaslandirma)
            if (drop == "all" or (ts - last_tick) >= 1.0) and (ts - last_tick) >= 0.5:
                env = lp.tick(int(rig.clock_s * 1e9))
                last_tick = ts
                if drop == "all":
                    self._handle(env, exp, ex, lp, reported, log, tau, drop)
                    n_tick += 1
        log.close()
        wall = time.time() - t_wall0
        gt = {"WARNING": "YALNIZ degerlendirme; algilamaya girdi degildir.", "exp": exp, "world": self.wk,
              "victims": gts, "world_from_map": {"xy_m": [sx, sy], "yaw_rad": syaw}, "start": list(ex["start"]),
              "cmds": [list(c) for c in ex["cmds"]], "drops": ex["drops"], "wall": ex.get("wall"),
              "duration_s": dur, "wall_s": round(wall, 1), "frames": {"ground": n_g, "aerial": n_a, "ticks": n_tick},
              "reported_log": lp.mgr.reported_log, "perf": lp.perf(), "events": lp.mgr.events,
              "traj_gt": [[round(float(r[0]), 2), round(float(r[1]), 3), round(float(r[2]), 3),
                           round(float(r[3]), 3)] for r in tr[::50]]}
        (self.out / f"gt_{exp}.json").write_text(json.dumps(gt, indent=1))
        print("DONE", exp, "g", n_g, "a", n_a, "tick", n_tick, "wall_s", round(wall, 1), flush=True)
        return gt

    def _handle(self, env, exp, ex, lp, reported, log, tau, drop):
        env["tau_s"] = round(tau, 2)
        env["drop"] = drop
        log.write(vi.to_json(env) + "\n")
        if ex.get("report") and env["source"] == "ground":
            for t in env["targets"]:           # gorev yoneticisi benzetimi: guncel dogrulama varsa raporla
                if t["current_confirmation"]["confirmed"] and t["target_id"] not in reported \
                        and t["map_xy"] is not None:
                    lp.mark_reported(t["target_id"], env["stamp_ns"])
                    reported.add(t["target_id"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="W1")
    ap.add_argument("--exp", required=True, nargs="+")
    ap.add_argument("--view", default="on")
    ap.add_argument("--out", default=str(ROOT / "reports/live"))
    a = ap.parse_args()
    sim = Scene(a.world, EXTRA_KIND if "E8_uc_kazazede" in a.exp else None)
    live = Live(a.world, Path(a.out) / a.world)
    try:
        for exp in a.exp:
            view = "ortulu" if exp == "E3_ortulme" else a.view
            ex = build_experiment(exp, sim.layout, view)
            gts = sim.place(ex, view)
            time.sleep(1.5)
            lp = LivePerception()            # modeller bu deney icin bir kez yuklenir; deney boyunca yeniden baslatma yok
            live.run(exp, ex, gts, lp)
    finally:
        live.close()


if __name__ == "__main__":
    main()
