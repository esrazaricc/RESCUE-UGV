#!/usr/bin/env python3
"""V10 TEST BAGDASTIRICISI: Sahra'nin R18 yurutucusu YERINE gecen, AYNI konu sozlesmesini uygulayan Nav2 surucusu.

NEDEN: Sahra'nin R18 yurutucusu (r18_bridge.py / r18_live.py) kendi makinesindeki Supervisor (supervisor_nav.py 662
satir), R17 LOOK-AT, snapd ve gozlemci dosyalarina bagli; bunlar bu makinede yok. Gorev yoneticisi Sahra'nin
sistemine YALNIZ asagidaki konular uzerinden baglanir; canli Gazebo testinde bu dugum o konularin karsisinda durur.
Sahra'nin koprusu calistirildiginda bu dugum BASLATILMAZ (rescue_vla_baslat.sh --nav sahra); gorev yoneticisi degismez.

  in : /rescue/r18/task    std_msgs/String  Sahra ARAYUZ_R18 bolum 1 (task_id, target_id, target_xy_map,
                                            target_uncertainty, observation_range 2.08-2.27, deadline, map_stamp, session_id)
       /rescue/r18/cancel  std_msgs/String  {"task_id": ...}  (V10 ek onerisi; Sahra koprusunde henuz yok)
  out: /rescue/r18/status  std_msgs/String  Sahra ARAYUZ_R18 bolum 2 alanlari; durumlar READY, NAVIGATING, ARRIVED,
                                            BLOCKED, STOPPED, FAILED, REJECTED (bu bagdastirici TARGET_CONFIRMED VERMEZ:
                                            o Sahra'nin Supervisor dogrulamasidir; dogrulamayi algilama yapar)

Hareket: yalniz Nav2 NavigateToPose (hiz zinciri Nav2 -> Watchdog koprusu -> safety_watchdog_v2, degismedi). Bu dugum
hiz yayinlamaz, STOP kilidine / Watchdog'a dokunmaz. Gozlem noktasi: hedeften observation_range uzakta, haritada
clearance_m bos ve Nav2 global costmap'te < 99; ayni (session, hedef) icin onceki bakis yonlerinden >= min_sep_deg farkli
(V9.1 alternatif gozlem noktasi yaklasimi). Kazazede konumu yalniz gorevden gelir.
"""
import json
import math
import threading
import time

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

EXECUTOR = "ARZU_R18_NAV2_TEST_ADAPTER (Sahra R18 yurutucusu degil)"


def validate_task(t):
    """Sahra ARAYUZ_R18 bolum 1 kurallari."""
    if not isinstance(t, dict):
        return "INVALID_JSON"
    for k in ("task_id", "target_id", "target_xy_map", "session_id"):
        if t.get(k) in (None, ""):
            return f"MISSING_{k.upper()}"
    xy = t["target_xy_map"]
    if not (isinstance(xy, (list, tuple)) and len(xy) == 2 and all(isinstance(v, (int, float)) for v in xy)):
        return "INVALID_TARGET_XY_MAP"
    s = t.get("target_uncertainty", 0.10)
    if not (isinstance(s, (int, float)) and 0 < s <= 1.0):
        return "INVALID_TARGET_UNCERTAINTY"
    r = t.get("observation_range", 2.175)
    if not (isinstance(r, (int, float)) and 2.08 <= r <= 2.27):
        return "OBSERVATION_RANGE_OUTSIDE_2.08_2.27"
    if t.get("deadline") is not None and time.time() > float(t["deadline"]):
        return "DEADLINE_EXCEEDED"
    return None


class Adapter(Node):
    def __init__(self):
        super().__init__("r18_nav2_test_adapter", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.cb = ReentrantCallbackGroup()
        for k, v in {"clearance_m": 0.65, "min_sep_deg": 60.0, "nav_timeout_s": 300.0}.items():
            self.declare_parameter(k, v)
        self.clear = float(self.get_parameter("clearance_m").value)
        self.sep = float(self.get_parameter("min_sep_deg").value)
        self.nav_timeout = float(self.get_parameter("nav_timeout_s").value)
        self.pub = self.create_publisher(String, "/rescue/r18/status", 10)
        self.create_subscription(String, "/rescue/r18/task", self._task, 10, callback_group=self.cb)
        self.create_subscription(String, "/rescue/r18/cancel", self._cancel, 10, callback_group=self.cb)
        q = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid = self.costmap = None
        self.create_subscription(OccupancyGrid, "/map", lambda m: setattr(self, "grid", m), q, callback_group=self.cb)
        self.create_subscription(OccupancyGrid, "/global_costmap/costmap", lambda m: setattr(self, "costmap", m), q,
                                 callback_group=self.cb)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose", callback_group=self.cb)
        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self, spin_thread=True)
        self.lock = threading.Lock()
        self.busy, self.used_ids, self.rays, self.goal_handle, self.cancel_req = None, set(), {}, None, set()
        self.get_logger().info("R18_TEST_ADAPTER_READY")

    # ------------------------------------------------------------------ yardimcilar
    def pose(self):
        try:
            t = self.tfb.lookup_transform("map", "rescue_ugv/chassis", rclpy.time.Time())
            q = t.transform.rotation
            return [round(t.transform.translation.x, 3), round(t.transform.translation.y, 3),
                    round(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), 4)]
        except TransformException:
            return None

    def status(self, task, st, reason=None, next_action=None, nav=None, metrics=None):
        d = {"status": st, "task_id": task.get("task_id"), "target_id": task.get("target_id"),
             "session_id": task.get("session_id"), "robot_pose": self.pose(), "navigation_result": nav,
             "target_confirmed": False, "observation_evidence": None, "failed_guards": [],
             "motion_authorized": False, "next_action": next_action, "reason": reason, "metrics": metrics or {},
             "time_s": round(self.get_clock().now().nanoseconds * 1e-9, 3), "executor": EXECUTOR}
        self.pub.publish(String(data=json.dumps(d)))
        self.get_logger().info(f"R18_STATUS {st} {task.get('task_id')} {reason or ''}")
        return d

    def free(self, x, y):
        g = self.grid
        if g is None:
            return False
        res, ox, oy = g.info.resolution, g.info.origin.position.x, g.info.origin.position.y
        W, H = g.info.width, g.info.height
        r = int(math.ceil(self.clear / res))
        cx, cy = int((x - ox) / res), int((y - oy) / res)
        if not (r <= cx < W - r and r <= cy < H - r):
            return False
        a = np.asarray(g.data, np.int16).reshape(H, W)
        win = a[cy - r:cy + r + 1, cx - r:cx + r + 1]
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        m = (xx ** 2 + yy ** 2) <= r * r
        return bool(np.all((win[m] >= 0) & (win[m] < 50)))

    def cost_ok(self, x, y):
        g = self.costmap
        if g is None:
            return False
        res, ox, oy = g.info.resolution, g.info.origin.position.x, g.info.origin.position.y
        cx, cy = int((x - ox) / res), int((y - oy) / res)
        if not (0 <= cx < g.info.width and 0 <= cy < g.info.height):
            return False
        return 0 <= g.data[cy * g.info.width + cx] < 99

    def viewpoint(self, txy, rng, avoid):
        p = self.pose()
        base = 0.0 if p is None else math.degrees(math.atan2(p[1] - txy[1], p[0] - txy[0]))
        for k in range(0, 360, 15):
            for sgn in (1, -1):
                ang = base + sgn * k
                if any(abs((ang - a + 180) % 360 - 180) < self.sep for a in avoid):
                    continue
                x, y = txy[0] + rng * math.cos(math.radians(ang)), txy[1] + rng * math.sin(math.radians(ang))
                if self.free(x, y) and self.cost_ok(x, y):
                    return x, y, math.atan2(txy[1] - y, txy[0] - x), ang
        return None

    @staticmethod
    def wait(fut, timeout):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                return False
            time.sleep(0.05)
        return True

    # ------------------------------------------------------------------ gorev
    def _task(self, m):
        try:
            task = json.loads(m.data)
        except ValueError:
            return self.status({}, "REJECTED", "INVALID_JSON")
        why = validate_task(task)
        with self.lock:
            if why is None and task["task_id"] in self.used_ids:
                why = "TASK_ID_ALREADY_USED"
            if why is None and self.busy:
                why = f"BUSY_WITH_{self.busy}"
            if why:
                return self.status(task if isinstance(task, dict) else {}, "REJECTED", why)
            self.busy = task["task_id"]
            self.used_ids.add(task["task_id"])
        threading.Thread(target=self._run, args=(task,), daemon=True).start()

    def _cancel(self, m):
        try:
            d = json.loads(m.data)
        except ValueError:
            return
        with self.lock:
            if self.busy and d.get("task_id") in (self.busy, "*", None):
                self.cancel_req.add(self.busy)
                if self.goal_handle is not None:
                    self.goal_handle.cancel_goal_async()

    def _run(self, task):
        try:
            self._execute(task)
        except Exception as e:
            self.status(task, "FAILED", f"{type(e).__name__}: {e}"[:300], "OPERATOR_REVIEW")
        finally:
            with self.lock:
                self.busy, self.goal_handle = None, None

    def _execute(self, task):
        tid, txy = task["task_id"], [float(v) for v in task["target_xy_map"]]
        rng = float(task.get("observation_range", 2.175))
        self.status(task, "READY")
        for _ in range(100):
            if self.grid is not None and self.costmap is not None and self.pose() is not None:
                break
            time.sleep(0.1)
        else:
            return self.status(task, "BLOCKED", "STACK_NOT_READY", "HOLD_REPORT_TO_TASK_MANAGER")
        key = (task["session_id"], task["target_id"])
        vp = self.viewpoint(txy, rng, self.rays.get(key, []))
        if vp is None:
            return self.status(task, "BLOCKED", "NO_SAFE_VIEWPOINT", "HOLD_REPORT_TO_TASK_MANAGER")
        x, y, yaw, ray = vp
        nav = {"viewpoint_xy": [round(x, 3), round(y, 3)], "ray_deg": round(ray % 360, 1), "status": None}
        if not self.nav.wait_for_server(timeout_sec=20):
            return self.status(task, "BLOCKED", "NAV2_SERVER_MISSING", "HOLD_REPORT_TO_TASK_MANAGER", nav)
        g = NavigateToPose.Goal()
        ps = PoseStamped()
        ps.header.frame_id = "map"
        ps.header.stamp = self.get_clock().now().to_msg()
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        g.pose = ps
        p0 = self.pose()
        f = self.nav.send_goal_async(g)
        if not self.wait(f, 20) or f.result() is None or not f.result().accepted:
            return self.status(task, "BLOCKED", "NAV2_GOAL_REJECTED", "HOLD_REPORT_TO_TASK_MANAGER", nav)
        with self.lock:
            self.goal_handle = f.result()
        self.status(task, "NAVIGATING", nav=nav)
        r = self.goal_handle.get_result_async()
        s0 = self.get_clock().now().nanoseconds * 1e-9
        if not self.wait(r, self.nav_timeout):
            self.goal_handle.cancel_goal_async()
            time.sleep(2)
            nav["status"] = "TIMEOUT"
            return self.status(task, "STOPPED", "NAV2_TIMEOUT_CANCELLED", "OPERATOR_REVIEW", nav)
        st = r.result().status
        nav["status"] = {GoalStatus.STATUS_SUCCEEDED: "SUCCEEDED", GoalStatus.STATUS_ABORTED: "ABORTED",
                         GoalStatus.STATUS_CANCELED: "CANCELED"}.get(st, str(st))
        nav["travel_s"] = round(self.get_clock().now().nanoseconds * 1e-9 - s0, 2)
        p1 = self.pose()
        met = {}
        if p1 is not None:
            met["arrival_error_m"] = round(math.dist(p1[:2], (x, y)), 3)
            met["dist_to_target_m"] = round(math.dist(p1[:2], txy), 3)
            if p0 is not None:
                met["straight_line_progress_m"] = round(math.dist(p0[:2], p1[:2]), 3)
        if tid in self.cancel_req or nav["status"] == "CANCELED":
            return self.status(task, "STOPPED", "CANCEL", "OPERATOR_REVIEW", nav, met)
        if nav["status"] != "SUCCEEDED":
            return self.status(task, "STOPPED", f"NAV2_{nav['status']}", "OPERATOR_REVIEW", nav, met)
        self.rays.setdefault(key, []).append(ray)           # ulasilan bakis yonu: ayni hedefe sonraki gorev baska yon
        self.status(task, "ARRIVED", "AT_OBSERVE_GOAL_TEST_ADAPTER_HAS_NO_SUPERVISOR_CONFIRMATION",
                    "PERCEPTION_ARRIVAL_VERIFICATION", nav, met)


def main():
    rclpy.init()
    n = Adapter()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(n)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    n.destroy_node()


if __name__ == "__main__":
    main()
