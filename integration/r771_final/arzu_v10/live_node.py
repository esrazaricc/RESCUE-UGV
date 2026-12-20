#!/usr/bin/env python3
"""V9 ROS2 canli dugumu (V8 dugumu + V9 entegrasyon konulari; V9_ENTEGRASYON_ARAYUZU.md).

V9 konulari (hepsi std_msgs/String JSON; hareket komutu YOK, motion_authorized=false):
  girdi  survey_cmd_topic      (/rescue/perception/survey_cmd)   {"cmd":"start","area_world_xyxy":[x0,y0,x1,y1],
                                                                  "altitude_m":15} | {"cmd":"finish","session_id":"s1"}
  cikti  survey_topic          (/rescue/perception/aerial_survey) tarama raporu (finish sonrasi)
  cikti  r18_candidates_topic  (/rescue/perception/r18_candidates) {"tasks":[R18 gorevleri], "candidates":[...]}
         Gorevler Sahra'nin /rescue/r18/task girdisiyle ayni bicimdedir; R18'e GONDERMEK gorev yoneticisinin
         (Esra) kararidir, bu dugum gondermez.
  girdi  r18_status_topic      (/rescue/r18/status)               R18 durum mesaji; OBSERVING / ARRIVED /
                                                                  TARGET_CONFIRMED geldiginde target_id dogrulanir
  girdi  verify_request_topic  (/rescue/perception/verify_request) {"target_id":"V001"}
  cikti  verification_topic    (/rescue/perception/arrival_verification) arrival_verifier sonucu
  panel_dir parametresi doluysa her panel_period_s saniyede web paneli klasoru yazilir.

V8 aciklamasi:
V8 ROS2 canli dugumu: Gazebo (ya da gercek robot) hava + kara RGB / termal / derinlik akisini surekli isler.

  source /opt/ros/jazzy/setup.bash
  python3 live_node.py --ros-args -p registration_json:=/yol/registration.json \\
      -p ground_rgb:=/v3_sensor_rig/rgb -p ground_thermal:=/v3_sensor_rig/thermal -p ground_depth:=/v3_sensor_rig/depth \\
      -p aerial_rgb:=/aerial_recon/rgb ...                        (bkz. parametreler)
Her islenen kare icin `output_topic` (std_msgs/String) uzerine V8 JSON zarfi yayinlanir (V8_JSON_ARAYUZ.md).
Kare gelmese de `tick_hz` ile durum yaslandirilir (sensor kaybi gorunur). Hareket komutu YAYINLANMAZ; motion_authorized=false.
Modeller dugum acilirken bir kez yuklenir.
TF: kara icin odom->base `odom_topic` (nav_msgs/Odometry) ve map->odom (tf2); hava icin world->aerial optik cercevesi (tf2).
World->Map: `registration_json` (Esra'nin kalibrasyon modulu cikti bicimi) calisma zamaninda okunur; her `registration_reload_s`
saniyede yeniden okunur (dosya degisirse guncellenir).
"""
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
import rclpy.duration
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

import vla_interface as vi
from live_perception import LivePerception
from map_frame import WorldMapTransform

PARAMS = {
    "ground_rgb": "/v3_sensor_rig/rgb", "ground_thermal": "/v3_sensor_rig/thermal", "ground_depth": "/v3_sensor_rig/depth",
    "aerial_rgb": "/aerial_recon/rgb", "aerial_thermal": "/aerial_recon/thermal", "aerial_depth": "/aerial_recon/depth",
    "odom_topic": "/odom", "odom_frame": "rescue_ugv/odom", "base_frame": "rescue_ugv/chassis", "map_frame": "map",
    "aerial_world_frame": "world", "aerial_optical_frame": "aerial_recon/sensor_link/aerial_rgb_optical",
    "registration_json": "", "registration_reload_s": 5.0, "output_topic": "/rescue/perception_v9",
    "tick_hz": 2.0, "aerial_period_s": 1.0, "max_skew_s": 0.05, "use_aerial": True, "map_validated": False,
    # --- V9
    "survey_cmd_topic": "/rescue/perception/survey_cmd", "survey_topic": "/rescue/perception/aerial_survey",
    "r18_candidates_topic": "/rescue/perception/r18_candidates", "r18_status_topic": "/rescue/r18/status",
    "verify_request_topic": "/rescue/perception/verify_request",
    "verification_topic": "/rescue/perception/arrival_verification",
    "require_validated_world_map": True, "observation_range": 2.175, "panel_dir": "", "panel_period_s": 2.0,
    # --- V9.1
    "auto_r18": True, "auto_r18_period_s": 2.0, "auto_session_id": "auto", "auto_area_world_xyxy": "",
    "auto_altitude_m": 15.0, "r18_task_topic": "", "aerial_tf_timeout_s": 0.2, "panel_port": 0,
    # --- V10 (VLA arayuzu): kazazede listesi konusu ve gorev yoneticisinden raporlama
    "victims_topic": "/rescue/perception/victims", "report_topic": "/rescue/perception/mark_reported",
}


def img_array(m, kind):
    if kind == "rgb":
        a = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
        return a[:, :, ::-1].copy() if m.encoding.lower().startswith("bgr") else a.copy()
    if kind == "thermal":                       # 16UC1 santikelvin
        return np.frombuffer(bytes(m.data), np.dtype("<u2" if not m.is_bigendian else ">u2")).reshape(m.height, -1)[:, :m.width].astype(np.uint16)
    dt = {"32FC1": "<f4", "16UC1": "<u2"}.get(m.encoding, "<f4")
    a = np.frombuffer(bytes(m.data), np.dtype(dt)).reshape(m.height, -1)[:, :m.width].astype(np.float32)
    return a * 0.001 if m.encoding == "16UC1" else a    # 16UC1 milimetre -> metre


class V9Node(Node):
    def __init__(self):
        super().__init__("perception_v9")
        for k, v in PARAMS.items():
            self.declare_parameter(k, v)
        P = {k: self.get_parameter(k).value for k in PARAMS}
        self.P = P
        self.wm = WorldMapTransform()
        self.lp = LivePerception(world_map=self.wm, use_aerial=bool(P["use_aerial"]))
        self.lp.set_map_validation(bool(P["map_validated"]), "parameter map_validated")
        self.pub = self.create_publisher(String, P["output_topic"], 10)
        self.tfb = Buffer()
        self.tfl = TransformListener(self.tfb, self, spin_thread=True)   # V9.1: kare zamanli TF beklemesi icin
        self.buf = {s: {k: deque(maxlen=10) for k in ("rgb", "thermal", "depth")} for s in ("ground", "aerial")}
        self.last = {"ground": None, "aerial": None}
        self.last_aerial_proc = -1e9
        self._reg_mtime = None
        for s in ("ground", "aerial"):
            if s == "aerial" and not P["use_aerial"]:
                continue
            for k in ("rgb", "thermal", "depth"):
                self.create_subscription(Image, P[f"{s}_{k}"], lambda m, s=s, k=k: self._img(s, k, m), qos_profile_sensor_data)
        self.create_subscription(Odometry, P["odom_topic"], self._odom, 20)
        self.create_timer(1.0 / P["tick_hz"], self._tick)
        self.create_timer(P["registration_reload_s"], self._load_registration)
        self._load_registration()
        # --- V9 konulari
        self.pub_survey = self.create_publisher(String, P["survey_topic"], 10)
        self.pub_cands = self.create_publisher(String, P["r18_candidates_topic"], 10)
        self.pub_ver = self.create_publisher(String, P["verification_topic"], 10)
        self.create_subscription(String, P["survey_cmd_topic"], self._survey_cmd, 10)
        self.create_subscription(String, P["r18_status_topic"], self._r18_status, 10)
        self.create_subscription(String, P["verify_request_topic"], self._verify_req, 10)
        self.last_env = None
        if P["panel_dir"]:
            self.create_timer(float(P["panel_period_s"]), self._panel)
            if int(P["panel_port"]) > 0:
                import web_panel
                self._srv, url = web_panel.serve(P["panel_dir"], int(P["panel_port"]))
                self.get_logger().info(f"CANLI PANEL {url}")
        # --- V9.1 otomatik R18 (survey finish beklemeden)
        self.stats_v91 = {"aerial_tf_missing": 0, "auto_tasks": 0}
        self.pub_task = self.create_publisher(String, P["r18_task_topic"], 10) if P["r18_task_topic"] else None
        if P["auto_r18"]:
            self.create_timer(float(P["auto_r18_period_s"]), self._auto_r18)
        # --- V10: kazazede listesi (panel result.json ile ayni icerik) ve REPORT karari
        self.pub_victims = self.create_publisher(String, P["victims_topic"], 10) if P["victims_topic"] else None
        if P["report_topic"]:
            self.create_subscription(String, P["report_topic"], self._report, 10)
        self.get_logger().info(f"V9 canli dugum hazir; model yukleme {self.lp.load_ms:.0f} ms (bir kez)")

    # ---------------------------------------------------------------- V9
    def _json(self, m):
        try:
            d = json.loads(m.data)
            return d if isinstance(d, dict) else None
        except (ValueError, TypeError):
            return None

    def _survey_cmd(self, m):
        d = self._json(m)
        if d is None:
            return
        now = self.get_clock().now().nanoseconds
        try:
            if d.get("cmd") == "start":
                s = self.lp.start_survey(d["area_world_xyxy"], float(d.get("altitude_m", 15.0)),
                                         side_overlap=float(d.get("side_overlap", 0.5)))
                self.pub_survey.publish(String(data=json.dumps({"status": "SURVEY_STARTED",
                                                                "suggested_waypoints_world": s.plan_waypoints(),
                                                                "coverage": s.coverage(), "motion_authorized": False})))
            elif d.get("cmd") == "finish":
                rep = self.lp.finish_survey(now)
                self.pub_survey.publish(String(data=json.dumps(rep, allow_nan=False)))
                tasks, cands = self.lp.r18_tasks(str(d.get("session_id", "perception")), now,
                                                 observation_range=float(self.P["observation_range"]),
                                                 require_validated_world_map=bool(self.P["require_validated_world_map"]))
                self.pub_cands.publish(String(data=json.dumps({"tasks": tasks, "candidates": cands,
                                                               "motion_authorized": False}, allow_nan=False)))
        except Exception as e:
            self.get_logger().warn(f"survey_cmd hatasi: {type(e).__name__}: {e}")

    def _auto_r18(self):
        """V9.1: hareketli hava kamerasinin bagimsiz gozlemlerinden otomatik R18 gorevi. Yeni gorev varsa
        r18_candidates_topic'e ({"auto": true}) ve r18_task_topic doluysa her gorev tek tek yayinlanir."""
        try:
            area = json.loads(self.P["auto_area_world_xyxy"]) if self.P["auto_area_world_xyxy"] else None
            now = self.get_clock().now().nanoseconds
            new, cands = self.lp.auto_r18(str(self.P["auto_session_id"]), now, area_world_xyxy=area,
                                          altitude_m=float(self.P["auto_altitude_m"]),
                                          observation_range=float(self.P["observation_range"]),
                                          require_validated_world_map=bool(self.P["require_validated_world_map"]))
            if not new:
                return
            self.stats_v91["auto_tasks"] += len(new)
            self.pub_cands.publish(String(data=json.dumps({"tasks": new, "candidates": cands, "auto": True,
                                                           "motion_authorized": False}, allow_nan=False)))
            if self.pub_task is not None:
                for t in new:
                    self.pub_task.publish(String(data=json.dumps(t, allow_nan=False)))
            self.get_logger().info(f"otomatik R18 gorevi: {[c['victim_id'] for c in cands if c['task'] in new]}")
        except Exception as e:
            self.get_logger().warn(f"auto_r18 hatasi: {type(e).__name__}: {e}")

    def _verify(self, target_id):
        r = self.lp.verify_arrival(str(target_id), self.get_clock().now().nanoseconds)
        self.pub_ver.publish(String(data=json.dumps(r, allow_nan=False, default=float)))

    def _r18_status(self, m):
        d = self._json(m)
        if d and d.get("target_id") and d.get("status") in ("OBSERVING", "ARRIVED", "TARGET_CONFIRMED"):
            self._verify(d["target_id"])

    def _verify_req(self, m):
        d = self._json(m)
        if d and d.get("target_id"):
            self._verify(d["target_id"])

    def _panel(self):
        try:
            res = self.lp.export_panel(self.P["panel_dir"], self.last_env)
        except Exception as e:
            self.get_logger().warn(f"panel yazilamadi: {e}")
            return
        if self.pub_victims is not None and res is not None:      # V10: ayni icerik konu olarak
            self.pub_victims.publish(String(data=json.dumps(res, allow_nan=False, default=float)))

    def _report(self, m):
        """V10: gorev yoneticisi REPORT kararini uyguladiginda kazazede raporlandi isaretlenir (kimlik korunur)."""
        d = self._json(m)
        if d and d.get("target_id"):
            ok = self.lp.mark_reported(str(d["target_id"]), self.get_clock().now().nanoseconds)
            self.get_logger().info(f"RAPORLANDI {d['target_id']} {ok}")

    @staticmethod
    def _ns(stamp):
        return int(stamp.sec) * 10**9 + int(stamp.nanosec)

    def _load_registration(self):
        f = self.P["registration_json"]
        if not f or not Path(f).exists():
            return
        mt = Path(f).stat().st_mtime
        if mt != self._reg_mtime:
            try:
                self.wm.set_from_registration(f, stamp_ns=self.get_clock().now().nanoseconds)
                self._reg_mtime = mt
                self.get_logger().info(f"World->Map yuklendi: {self.wm.info()}")
            except Exception as e:                  # bozuk dosya: eski donusum korunur
                self.get_logger().warn(f"registration okunamadi: {e}")

    def _odom(self, m):
        st = self._ns(m.header.stamp)
        p, q = m.pose.pose.position, m.pose.pose.orientation
        self.lp.add_odometry(st, self.P["odom_frame"], self.P["base_frame"], (p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
        try:
            t = self.tfb.lookup_transform(self.P["map_frame"], self.P["odom_frame"], Time())
            tr, r = t.transform.translation, t.transform.rotation
            self.lp.add_transform(st, self.P["map_frame"], self.P["odom_frame"], (tr.x, tr.y, tr.z), (r.x, r.y, r.z, r.w))
        except TransformException:
            pass

    def _img(self, src, kind, m):
        self.buf[src][kind].append(m)
        self._try(src)

    def _try(self, src):
        """Her goruntu geldiginde: en yeni islenmemis RGB icin termal/derinlik partnerleri <= max_skew_s ise isle;
        0.3 s icinde partner yoksa eslesmemis haliyle ver (StreamGuard DESYNC/MISSING isaretler)."""
        st = lambda x: self._ns(x.header.stamp) * 1e-9  # noqa: E731
        for m in reversed(self.buf[src]["rgb"]):
            s = st(m)
            if self.last[src] is not None and s <= self.last[src]:
                return
            part, ok = {}, True
            for k in ("thermal", "depth"):
                b = min(self.buf[src][k], key=lambda x: abs(st(x) - s), default=None)
                part[k] = b
                ok &= b is not None and abs(st(b) - s) <= self.P["max_skew_s"]
            newest = max([st(self.buf[src][k][-1]) for k in ("thermal", "depth") if self.buf[src][k]] or [0.0])
            if ok or (newest - s) > 0.3:
                self.last[src] = s
                self._process(src, m, part)
                return

    def _process(self, src, m, part):
        now = self.get_clock().now().nanoseconds
        arrays = {k: None if part[k] is None else img_array(part[k], k) for k in ("thermal", "depth")}
        stamps = {"rgb": self._ns(m.header.stamp)}
        for k in ("thermal", "depth"):
            if part[k] is not None:
                stamps[k] = self._ns(part[k].header.stamp)
        rgb = img_array(m, "rgb")
        if src == "ground":
            env = self.lp.process_ground(stamps["rgb"], rgb, arrays["thermal"], arrays["depth"], stamps, now_ns=now)
        else:
            if (now - self.last_aerial_proc) * 1e-9 < self.P["aerial_period_s"]:
                return
            self.last_aerial_proc = now
            # V9.1: hareketli hava kamerasi -> TF KARENIN zaman damgasinda aranir (en son TF degil). Bulunamazsa
            # kare islenmez (eski pozla yanlis konum uretmemek icin); sayac stats_v91["aerial_tf_missing"].
            try:
                t = self.tfb.lookup_transform(self.P["aerial_world_frame"], self.P["aerial_optical_frame"],
                                              Time(nanoseconds=stamps["rgb"]),
                                              timeout=rclpy.duration.Duration(seconds=float(self.P["aerial_tf_timeout_s"])))
                tr, r = t.transform.translation, t.transform.rotation
                for dt in (-10**6, 10**6):
                    self.lp.add_aerial_transform(stamps["rgb"] + dt, "map", "aerial_recon/sensor_link/aerial_rgb_optical",
                                                 (tr.x, tr.y, tr.z), (r.x, r.y, r.z, r.w))
            except TransformException:
                self.stats_v91["aerial_tf_missing"] += 1
                return
            env = self.lp.process_aerial(stamps["rgb"], rgb, arrays["thermal"], arrays["depth"], stamps, now_ns=now)
        self._emit(env)

    def _tick(self):
        self._emit(self.lp.tick(self.get_clock().now().nanoseconds))

    def _emit(self, env):
        self.last_env = env
        self.pub.publish(String(data=vi.to_json(env)))


def main():
    rclpy.init()
    node = V9Node()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
