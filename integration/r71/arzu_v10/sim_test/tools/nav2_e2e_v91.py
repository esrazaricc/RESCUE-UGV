#!/usr/bin/env python3
"""V9.1 canli Nav2 uctan uca test surucusu (Supervisor/R18 benzetimi; poza tasima YOK, robot Nav2 ile surulur).

Akis: hareketli hava taramasi (aerial_sweep_tf.py) -> algilama dugumu otomatik R18 gorevi yayinlar
(/rescue/perception/r18_candidates, auto=true) -> her gorev icin gozlem noktasi (hedeften observation_range uzakta,
haritada serbest) -> Nav2 NavigateToPose -> varista /rescue/perception/verify_request -> arrival_verification.
Dogrulanmaz ve reobserve_hint=ALTERNATIVE_VIEW gelirse >= 90 derece farkli yonden ikinci gozlem noktasi denenir.
GT (SDF kazazede pozlari) YALNIZ sonda degerlendirme icin okunur. Sonuc: --out/NAV2_E2E.json
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


class Driver(Node):
    def __init__(self):
        super().__init__("v91_nav2_e2e", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.tasks, self.cands_msgs, self.ver = {}, [], []
        self.rec_env = False
        self.amcl, self.grid = None, None
        self.create_subscription(String, "/rescue/perception/r18_candidates", self._cands, 10)
        self.create_subscription(String, "/rescue/perception/arrival_verification", self._ver, 10)
        self.create_subscription(PoseWithCovarianceStamped, "/amcl_pose", lambda m: setattr(self, "amcl", m), 10)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, "/map", lambda m: setattr(self, "grid", m), q)
        self.costmap = None
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda m: setattr(self, "costmap", m), q)
        self.envs = []                     # algilama zarflari (kara gozlem tanisi icin; yalniz kayit)
        self.create_subscription(String, "/rescue/perception_v9", self._env, 10)
        self.pub_req = self.create_publisher(String, "/rescue/perception/verify_request", 10)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self)
        self.pose_xy = None

    def _cands(self, m):
        d = json.loads(m.data)
        self.cands_msgs.append({"t": self.now_s(), "auto": d.get("auto"), "n_tasks": len(d.get("tasks", []))})
        for t in d.get("tasks", []):
            self.tasks.setdefault(t["target_id"], dict(t, received_sim_s=self.now_s()))

    def _env(self, m):
        if not self.rec_env:
            return
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        if d.get("source") != "ground":
            return
        self.envs.append({"stamp_ns": d.get("stamp_ns"), "targets": [
            {"id": t["target_id"], "map_xy": t.get("map_xy"),
             "ground": t["sensor_support"]["ground"], "seen_now": t["sensor_support"]["ground"]["last_ns"] == d.get("stamp_ns"),
             "rgb_thermal_obs": t["current_confirmation"]["rgb_thermal_observations"],
             "independent_obs": t["current_confirmation"]["independent_observations"],
             "visible_body_ratio": t.get("visible_body_ratio"), "detection_confidence": t.get("detection_confidence"),
             "reasons": t.get("recommendation_reasons")} for t in d.get("targets", [])]})

    def _ver(self, m):
        self.ver.append(json.loads(m.data))

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def spin_for(self, s):
        end = time.monotonic() + s
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.05)

    def robot_xy(self):
        """Robotun map konumu: TF map -> rescue_ugv/chassis (AMCL map->odom + odometri). /amcl_pose yalniz
        hareketle guncellenir; duran robotta TF kullanilir."""
        try:
            t = self.tfb.lookup_transform("map", "rescue_ugv/chassis", rclpy.time.Time())
            self.pose_xy = (float(t.transform.translation.x), float(t.transform.translation.y))
        except TransformException:
            if self.amcl is not None:
                p = self.amcl.pose.pose.position
                self.pose_xy = (float(p.x), float(p.y))
        return self.pose_xy

    # ------------------------------------------------------------------ harita: serbest gozlem noktasi
    def free(self, x, y, clear_m):
        g = self.grid
        if g is None:
            return True
        res, ox, oy = g.info.resolution, g.info.origin.position.x, g.info.origin.position.y
        W, H = g.info.width, g.info.height
        r = int(math.ceil(clear_m / res))
        cx, cy = int((x - ox) / res), int((y - oy) / res)
        a = np.asarray(g.data, np.int16).reshape(H, W)
        if not (r <= cx < W - r and r <= cy < H - r):
            return False
        win = a[cy - r:cy + r + 1, cx - r:cx + r + 1]
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        m = (xx ** 2 + yy ** 2) <= r * r
        return bool(np.all((win[m] >= 0) & (win[m] < 50)))

    def cost_ok(self, x, y):
        """Nav2 global costmap'te nokta yazili (inscribed, 99) ya da olumcul (100) degil ve bilinmiyor degil:
        robot ayak izi Nav2'nin kendi modeline gore o noktada carpismaz. Costmap yoksa True (harita kontrolu kalir)."""
        g = self.costmap
        if g is None:
            return True
        res, ox, oy = g.info.resolution, g.info.origin.position.x, g.info.origin.position.y
        cx, cy = int((x - ox) / res), int((y - oy) / res)
        if not (0 <= cx < g.info.width and 0 <= cy < g.info.height):
            return False
        v = g.data[cy * g.info.width + cx]
        return 0 <= v < 99

    def viewpoint(self, txy, rng, avoid=None, clear_m=0.65, min_sep_deg=90):
        """avoid: onceki bakis yon(ler)i (derece); yeni yon hepsinden >= min_sep_deg farkli olmali."""
        rx, ry = self.robot_xy()
        avoid = [] if avoid is None else (avoid if isinstance(avoid, list) else [avoid])
        base = math.degrees(math.atan2(ry - txy[1], rx - txy[0]))       # once robota bakan taraf
        for k in range(0, 360, 15):
            for sgn in (1, -1):
                ang = base + sgn * k
                if any(abs((ang - a + 180) % 360 - 180) < min_sep_deg for a in avoid):
                    continue
                x, y = txy[0] + rng * math.cos(math.radians(ang)), txy[1] + rng * math.sin(math.radians(ang))
                if self.free(x, y, clear_m) and self.cost_ok(x, y):
                    return x, y, math.atan2(txy[1] - y, txy[0] - x), ang
        return None

    def goto(self, x, y, yaw, timeout_s=240.0):
        if not self.nav.wait_for_server(timeout_sec=20):
            return "NO_NAV2_SERVER", None
        g = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.pose = ps
        f = self.nav.send_goal_async(g)
        t0 = time.monotonic()
        while not f.done() and time.monotonic() - t0 < 20:
            rclpy.spin_once(self, timeout_sec=0.05)
        h = f.result()
        if h is None or not h.accepted:
            return "GOAL_REJECTED", None
        r = h.get_result_async()
        t0, s0 = time.monotonic(), self.now_s()
        while not r.done():
            rclpy.spin_once(self, timeout_sec=0.05)
            if time.monotonic() - t0 > timeout_s:
                h.cancel_goal_async()
                self.spin_for(2)
                return "TIMEOUT", self.now_s() - s0
        st = r.result().status
        return {GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED", GoalStatus.STATUS_ABORTED: "ABORTED",
                GoalStatus.STATUS_CANCELED: "CANCELED"}.get(st, str(st)), self.now_s() - s0

    def verify(self, tid, dwell_s=12.0, every_s=1.0):
        self.envs = []
        self.rec_env = True
        res, t0 = [], time.monotonic()
        while time.monotonic() - t0 < dwell_s:
            n0 = len(self.ver)
            self.pub_req.publish(String(data=json.dumps({"target_id": tid})))
            self.spin_for(every_s)
            res += [v for v in self.ver[n0:] if v.get("target_id") == tid]
            if res and res[-1]["status"] == "SAME_VICTIM_VERIFIED":
                break
        self.rec_env = False
        return res

    def ground_summary(self, txy, radius=1.5):
        """Gozlem suresince hedefin 1.5 m cevresinde kara gozlemi (tani; karar degil)."""
        near = [t for e in self.envs for t in e["targets"] if t["seen_now"] and t["map_xy"]
                and math.dist(t["map_xy"], txy) <= radius]
        return {"ground_frames": len(self.envs), "frames_with_ground_target_near": len(near),
                "ids_near": sorted({t["id"] for t in near}),
                "rgb_seen": any(t["ground"].get("rgb") for t in near),
                "thermal_seen": any(t["ground"].get("thermal") for t in near),
                "max_rgb_thermal_obs": max([t["rgb_thermal_obs"] for t in near] or [0]),
                "max_detection_confidence": max([t["detection_confidence"] or 0 for t in near] or [0]),
                "visible_body_ratio_max": max([t["visible_body_ratio"] or 0 for t in near] or [0]),
                "reasons": sorted({r for t in near for r in (t["reasons"] or [])})}


def gt_robot(world="rescue_disaster_30x30_v4"):
    """Gazebo gercek robot pozu (x, y, yaw). Yalniz degerlendirme kaydi; hicbir karar bunu okumaz."""
    import subprocess
    try:
        out = subprocess.run(["gz", "topic", "-e", "-t", f"/world/{world}/pose/info", "-n", "1"], timeout=8,
                             capture_output=True, text=True).stdout
    except Exception:
        return None
    for blk in re.split(r"(?m)^pose \{", out):
        if 'name: "rescue_ugv"' not in blk:
            continue
        pos = dict(re.findall(r"([xyz]): ([-+.0-9eE]+)", re.search(r"position \{([^}]*)\}", blk).group(1)))
        q = dict(re.findall(r"([xyzw]): ([-+.0-9eE]+)", re.search(r"orientation \{([^}]*)\}", blk).group(1)))
        qx, qy, qz, qw = (float(q.get(k, 0.0)) for k in "xyzw")
        yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        return [float(pos.get("x", 0)), float(pos.get("y", 0)), yaw]
    return None


def gt_victims(sdf):
    s = Path(sdf).read_text()
    out = {}
    for m in re.finditer(r'<model name="(victim_\d+)">.*?<pose>([^<]+)</pose>', s, re.S):
        v = list(map(float, m.group(2).split()))
        out[m.group(1)] = v[:2]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sdf", required=True, help="yalniz sondaki degerlendirme icin (GT)")
    ap.add_argument("--wait-tasks-s", type=float, default=240.0, help="otomatik gorev bekleme (duvar saati)")
    ap.add_argument("--expect", type=int, default=3)
    ap.add_argument("--sweep-done-file", default="")
    ap.add_argument("--views", type=int, default=2, help="dogrulanmayan hedef icin en fazla gozlem noktasi")
    ap.add_argument("--all-views-first", action="store_true",
                    help="robotun ilk ziyaret ettigi hedefte dogrulansa da --views kadar noktanin hepsini dene")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    d = Driver()
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.wait_tasks_s:
        d.spin_for(1.0)
        swept = bool(a.sweep_done_file) and Path(a.sweep_done_file).exists() and "SWEEP_DONE" in Path(a.sweep_done_file).read_text()
        if len(d.tasks) >= a.expect or (swept and time.monotonic() - t0 > 20 and d.robot_xy() is not None and
                                        time.monotonic() - Path(a.sweep_done_file).stat().st_mtime > 10):
            break
    print("OTOMATIK_GOREVLER", sorted(d.tasks), flush=True)
    visits = []
    todo = sorted(d.tasks.values(), key=lambda t: math.dist(t["target_xy_map"], d.robot_xy()) if d.robot_xy() else 0)
    while todo:
        if d.robot_xy() is not None:
            todo.sort(key=lambda t: math.dist(t["target_xy_map"], d.robot_xy()))
        t = todo.pop(0)
        tid, txy, rng = t["target_id"], t["target_xy_map"], float(t["observation_range"])
        row = {"task": t, "attempts": []}
        avoid = []
        all_views = a.all_views_first and not visits
        for attempt in range(a.views):
            vp = d.viewpoint(txy, rng, avoid=avoid, min_sep_deg=60 if a.views > 2 else 90)
            if vp is None:
                row["attempts"].append({"result": "NO_FREE_VIEWPOINT"})
                break
            nav, dur = d.goto(vp[0], vp[1], vp[2])
            ax, ay = d.robot_xy()
            rec = {"viewpoint_xy": [round(vp[0], 2), round(vp[1], 2)], "ray_deg": round(vp[3], 1), "nav2": nav,
                   "nav_sim_s": None if dur is None else round(dur, 1),
                   "amcl_xy_at_end": [round(ax, 2), round(ay, 2)],
                   "dist_to_target_m": round(math.dist((ax, ay), txy), 2)}
            vs = d.verify(tid) if nav == "SUCCEEDED" else []
            rec["ground_observation"] = d.ground_summary(txy) if nav == "SUCCEEDED" else None
            amcl_yaw = None
            try:
                tt = d.tfb.lookup_transform("map", "rescue_ugv/chassis", rclpy.time.Time())
                qz, qw = tt.transform.rotation.z, tt.transform.rotation.w
                amcl_yaw = math.atan2(2 * qw * qz, 1 - 2 * qz * qz)
            except TransformException:
                pass
            rec["eval_robot_truth_xyyaw"] = gt_robot()
            rec["amcl_yaw_rad"] = amcl_yaw
            rec["verification"] = None if not vs else {k: vs[-1].get(k) for k in (
                "status", "reasons", "same_victim", "ground_xy_map", "reobserve_hint", "multi_person_evidence")}
            rec["verified_any"] = any(v["status"] == "SAME_VICTIM_VERIFIED" for v in vs)
            row["attempts"].append(rec)
            print("ZIYARET", tid, attempt + 1, nav, rec["verification"] and rec["verification"]["status"], flush=True)
            if rec["verified_any"] and not all_views:
                break
            avoid.append(vp[3])
        row["verified"] = any(x.get("verified_any") for x in row["attempts"])
        visits.append(row)
    # ---- degerlendirme (GT yalniz burada)
    gt = gt_victims(a.sdf)
    for r in visits:
        txy = r["task"]["target_xy_map"]
        near = min(gt.items(), key=lambda kv: math.dist(kv[1], txy))
        r["eval_nearest_gt"] = {"id": near[0], "aerial_error_m": round(math.dist(near[1], txy), 3)}
        gxy = None
        for x in r["attempts"]:
            if x.get("verified_any") and x["verification"]:
                gxy = x["verification"].get("ground_xy_map")
        if gxy:
            r["eval_nearest_gt"]["ground_error_m"] = round(math.dist(near[1], gxy), 3)
    summ = {"auto_tasks": len(d.tasks), "cands_msgs": d.cands_msgs, "visits": visits,
            "verified": sum(r["verified"] for r in visits),
            "verified_distinct_gt": len({r["eval_nearest_gt"]["id"] for r in visits if r["verified"]}),
            "nav2_succeeded": sum(1 for r in visits for x in r["attempts"] if x.get("nav2") == "SUCCEEDED"),
            "nav2_attempts": sum(1 for r in visits for x in r["attempts"] if "nav2" in x),
            "gt_victims": gt, "motion_commands_by_perception": 0}
    (out / "NAV2_E2E.json").write_text(json.dumps(summ, indent=1))
    print("NAV2_E2E_OZET", json.dumps({k: summ[k] for k in ("auto_tasks", "verified", "verified_distinct_gt",
                                                             "nav2_succeeded", "nav2_attempts")}), flush=True)
    d.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
