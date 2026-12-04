import json
import math
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.signals import SignalHandlerOptions
from rclpy.time import Time
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from approach_geometry import bearing_from_bbox, corridor_clearance, get_box_height, normalize_angle, target_point

ROOT = Path(__file__).resolve().parents[1]
CHECK = ROOT / 'rescue_nav2_jazzy_integration/scripts/rescue_nav2_watchdog_bridge.py'
DETECTOR = ROOT / 'rescue_final_integration/victim_detector_live.py'
REQUEST = '/rescue_ugv/cmd_vel_request'
MODEL_CMD = '/model/rescue_ugv/cmd_vel'
CONF_MIN = 0.20
MAX_STEPS = 10
MAX_STEP_M = 0.55
MAX_DISTANCE_M = 5.5
FRONT_BUFFER_M = 1.20
SIZE_NEAR_PX = 55


def sim_s(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def terminate(proc, label):
    if proc is None or proc.poll() is not None:
        return
    for sig, secs in ((signal.SIGINT, 4), (signal.SIGTERM, 3), (signal.SIGKILL, 1)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=secs)
            break
        except subprocess.TimeoutExpired:
            pass
    print('KAPANDI:', label, 'kod=', proc.poll(), flush=True)


class Approach(Node):
    def __init__(self):
        super().__init__('rescue_visual_approach', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.nav = ActionClient(self, NavigateToPose, '/navigate_to_pose')
        self.scan = None
        self.odom = None
        self.clock = None
        self.last_seen = {}
        self.sim_previous = {}
        self.fault = None
        self.candidate = None
        self.last_candidate = 0.0
        self.detection_count = 0
        self.negative_frames = []
        self.abort = False
        self.goal_handle = None
        self.total_m = 0.0
        self.past_xy = None
        self.events = []
        self.create_subscription(LaserScan, '/rescue_ugv/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Image, '/rescue_ugv/camera', self.on_camera, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/model/rescue_ugv/odometry', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.create_subscription(String, '/rescue_ugv/victim_detection', self.on_detection, 10)

    def record(self, key, stamp):
        now = time.monotonic()
        seconds = sim_s(stamp)
        prev = self.sim_previous.get(key)
        if prev is not None and seconds < prev - 0.5:
            self.fault = f'SIM_ZAMANI_GERI_SICRADI:{key}'
        self.sim_previous[key] = seconds
        self.last_seen[key] = now

    def on_camera(self, msg):
        if msg.width != 320 or msg.height != 240:
            self.fault = 'KAMERA_BOYUTU_SDF_ILE_UYUSMUYOR'
        self.record('camera', msg.header.stamp)

    def on_scan(self, msg):
        self.scan = msg
        self.record('scan', msg.header.stamp)

    def on_odom(self, msg):
        self.odom = msg
        self.record('odom', msg.header.stamp)
        xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        if self.past_xy is not None:
            step = math.dist(xy, self.past_xy)
            if step > 0.5:
                self.fault = 'ODOM_KONUM_SICRAMASI'
            else:
                self.total_m += step
        self.past_xy = xy

    def on_clock(self, msg):
        self.clock = msg
        self.record('clock', msg.clock)

    def on_detection(self, msg):
        self.last_seen['detector'] = time.monotonic()
        try:
            p = json.loads(msg.data)

            now = time.monotonic()

            stamp = float(p.get('camera_stamp_sim_s', -1))
            image_age = float(p.get('image_age_wall_s', 999))

            timestamp = datetime.fromisoformat(
                p['timestamp'].replace('Z', '+00:00')
            )

            age = abs(
                (datetime.now(timezone.utc)-timestamp).total_seconds()
            )

            negative = (
                self.clock is not None
                and math.isfinite(stamp)
                and stamp > 0
                and 0 <= image_age <= 2.0
                and age <= 3.0
                and abs(sim_s(self.clock.clock)-stamp) <= 2.0
                and p.get('detected') is False
                and p.get('raw_frame_hit') is False
                and p.get('bbox') is None
                and int(p.get('consecutive_frames', -1)) == 0
            )

            if negative:
                if self.negative_frames and stamp < self.negative_frames[-1][0]:
                    self.negative_frames.clear()

                if not self.negative_frames or stamp > self.negative_frames[-1][0]:
                    self.negative_frames.append((stamp, now))

                self.negative_frames = [
                    item for item in self.negative_frames
                    if now-item[1] <= 3.0
                ][-128:]
            else:
                self.negative_frames.clear()
            if p.get('detected') is not True or int(p.get('consecutive_frames', 0)) < 3:
                return
            if not CONF_MIN <= float(p.get('confidence', 0)) <= 1.0:
                return
            bbox = p['bbox']
            bearing_from_bbox(bbox)
            if not (0 <= bbox[1] < bbox[3] <= 240):
                return
            timestamp = datetime.fromisoformat(p['timestamp'].replace('Z', '+00:00'))
            age = abs((datetime.now(timezone.utc) - timestamp).total_seconds())
            if age > 3:
                return
            if self.clock is not None and 'camera_stamp_sim_s' in p:
                if abs(sim_s(self.clock.clock) - float(p['camera_stamp_sim_s'])) > 2:
                    return
            self.candidate = p
            self.last_candidate = time.monotonic()
            self.detection_count += 1
        except (KeyError, TypeError, ValueError, OverflowError):
            return

    def tick(self, seconds=0.1):
        rclpy.spin_once(self, timeout_sec=seconds)
        if self.abort:
            raise RuntimeError('OPERATOR_DURDURDU')
        if self.fault is not None:
            raise RuntimeError(self.fault)

    def wait(self, condition, timeout, label):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            self.tick()
            if condition():
                print('HAZIR:', label, flush=True)
                return True
        raise RuntimeError('BEKLEME_ZAMAN_ASIMI:' + label)

    def fresh(self, require_person=True):
        now = time.monotonic()
        for key in ('clock', 'scan', 'odom', 'camera', 'detector'):
            if now - self.last_seen.get(key, -1e8) > 2.0:
                raise RuntimeError('SENSOR_VEYA_YOLO_VERISI_ESKI:' + key)
        if require_person and now - self.last_candidate > 3.0:
            raise RuntimeError('GORSEL_HEDEF_KAYBOLDU')

    def graph_safe(self):
        def names(topic):
            return [x.node_name for x in self.get_publishers_info_by_topic(topic)]
        def subs(topic):
            return [x.node_name for x in self.get_subscriptions_info_by_topic(topic)]
        return (
            names('/cmd_vel') == ['collision_monitor']
            and names(REQUEST) == ['rescue_nav2_watchdog_bridge']
            and subs(REQUEST) == ['rescue_safety_watchdog_v2']
            and names(MODEL_CMD) == ['rescue_safety_watchdog_v2']
            and subs(MODEL_CMD) == ['ros_gz_bridge']
            and len(names('/clock')) == 1
            and len(names('/rescue_ugv/scan')) == 1
            and len(names('/model/rescue_ugv/odometry')) == 1
        )

    def pose(self):
        tf = self.buffer.lookup_transform('map', 'rescue_ugv/chassis', Time())
        if self.clock is not None and abs(sim_s(tf.header.stamp) - sim_s(self.clock.clock)) > 1.5:
            raise RuntimeError('TF_ESKI')
        p = tf.transform.translation
        q = tf.transform.rotation
        if not all(math.isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w)):
            raise RuntimeError('TF_GECERSIZ')
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
        return p.x, p.y, yaw

    def go_to(self, x, y, yaw, label, timeout=70):
        self.fresh()
        if not self.graph_safe():
            raise RuntimeError('WATCHDOG_ZINCIRI_HAZIR_DEGIL')
        target = PoseStamped()
        target.header.frame_id = 'map'
        target.header.stamp = self.get_clock().now().to_msg()
        target.pose.position.x = float(x)
        target.pose.position.y = float(y)
        target.pose.orientation.z = math.sin(yaw/2)
        target.pose.orientation.w = math.cos(yaw/2)
        req = NavigateToPose.Goal()
        req.pose = target
        print('NAV2_GORSEL_HEDEF:', label, 'x=', round(x, 3), 'y=', round(y, 3), 'yaw=', round(yaw, 3), flush=True)
        started = time.monotonic()
        future = self.nav.send_goal_async(req)
        self.wait(lambda: future.done(), 10, 'NAV2_HEDEF_KABUL')
        self.goal_handle = future.result()
        if self.goal_handle is None or not self.goal_handle.accepted:
            self.goal_handle = None
            raise RuntimeError('NAV2_HEDEF_RED')
        result = self.goal_handle.get_result_async()
        checked = 0
        try:
            while not result.done():
                self.tick(0.12)
                self.fresh()
                now = time.monotonic()
                if now - started > timeout:
                    raise RuntimeError('NAV2_HEDEF_ZAMAN_ASIMI')
                if now - checked > 1.0:
                    checked = now
                    if not self.graph_safe():
                        raise RuntimeError('WATCHDOG_ZINCIRI_KOPTU')
        except Exception:
            self.cancel_active()
            raise
        status = result.result().status
        self.goal_handle = None
        self.events.append({'type': label, 'nav2_status': status, 'x': round(x, 3), 'y': round(y, 3), 'yaw': round(yaw, 3)})
        print('NAV2_SONUC:', label, status, '4=BASARILI', flush=True)
        if status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError(f'NAV2_HEDEF_BASARISIZ:{status}')
        self.wait_still(6)

    def cancel_active(self):
        if self.goal_handle is None:
            return
        try:
            future = self.goal_handle.cancel_goal_async()
            end = time.monotonic()+4
            while time.monotonic()<end and not future.done():
                rclpy.spin_once(self, timeout_sec=0.1)
            print('NAV2_YAKLASMA_IPTAL:', 'YANIT_GELDI' if future.done() else 'YANIT_YOK', flush=True)
        except Exception as exc:
            print('NAV2_IPTAL_HATASI:', type(exc).__name__, flush=True)
        self.goal_handle = None

    def wait_still(self, timeout):
        end = time.monotonic()+timeout
        since = None
        while time.monotonic()<end:
            rclpy.spin_once(self, timeout_sec=0.1)
            if self.odom is None or time.monotonic()-self.last_seen.get('odom', -1e8)>1.5:
                since = None
                continue
            tw=self.odom.twist.twist
            still=abs(tw.linear.x)<0.03 and abs(tw.angular.z)<0.05
            if still:
                since=since or time.monotonic()
                if time.monotonic()-since>1.2:
                    return True
            else:
                since=None
        raise RuntimeError('ROBOT_DURUS_DOGRULANAMADI')

    def approach(self):
        self.wait(lambda: self.odom is not None and self.scan is not None and self.clock is not None and 'camera' in self.last_seen, 15, 'SENSORLER')
        self.wait(lambda: self.detection_count >= 2 and time.monotonic()-self.last_candidate < 1.5, 45, 'INSAN_ADAYI_YENIDEN_GORULDU')
        self.wait(lambda: self.graph_safe(), 14, 'WATCHDOG_KOMUT_KOPRUSU')
        self.wait(lambda: self.nav.server_is_ready(), 12, 'NAV2_ACTION')
        self.wait(lambda: self.buffer.can_transform('map','rescue_ugv/chassis', Time()), 12, 'TF_MAP_CHASSIS')
        self.wait_still(6)
        print('GORSEL_YAKLASMA_BASLADI: RGB bbox + LiDAR + Nav2; kesin insan mesafesi bilinmiyor', flush=True)
        traveled_start = self.total_m
        for step_index in range(MAX_STEPS):
            self.fresh()
            if not self.graph_safe():
                raise RuntimeError('WATCHDOG_ZINCIRI_HAZIR_DEGIL')
            box = self.candidate['bbox']
            bearing = bearing_from_bbox(box)
            height = get_box_height(box)
            px = (box[0]+box[2])/2
            x, y, yaw = self.pose()
            clear = corridor_clearance(self.scan, bearing)
            if clear is None:
                raise RuntimeError('LIDAR_GORUS_KORIDORU_EKSIK')
            print('ADIM:', step_index+1, '| bbox_yukseklik_px:', round(height, 1), '| gorus_aci_deg:', round(math.degrees(bearing), 1), '| lidar_koridoru_m:', round(clear, 2), flush=True)
            self.events.append({'step':step_index+1,'bbox':box,'conf':self.candidate['confidence'],'bearing_deg':round(math.degrees(bearing),2),'lidar_corridor_m':round(clear,2),'robot_pose_map':[round(x,3),round(y,3),round(yaw,3)]})
            if height>=SIZE_NEAR_PX and abs(bearing)<0.17:
                return 'YAKIN_GORSEL_GOZLEM', 'Goruntu kutusu buyudu, hedef ortada; kesin mesafe olculmedi'
            if float(box[3])>=190 and abs(bearing)<0.20:
                return 'GORSEL_YAKINLIK_ONLEM_DURUSU', 'Goruntu altina yaklasan aday; carpisma riskine karsi duruldu'
            if abs(bearing)>0.20:
                target_yaw=normalize_angle(yaw+max(-0.48,min(0.48,bearing)))
                self.go_to(x,y,target_yaw,'GORUS_YONUNE_DON',timeout=55)
                self.wait(lambda: time.monotonic()-self.last_candidate<1.4, 5, 'DONUS_SONRASI_INSAN_GORUNUR')
                continue
            if clear < FRONT_BUFFER_M+0.28:
                return 'ENGEL_ONUNDE_GUVENLI_DURUS', 'LiDAR gorus hattinda engel var; hedef insan oldugu kesin degil'
            distance_left = MAX_DISTANCE_M-(self.total_m-traveled_start)
            step=min(MAX_STEP_M, clear-FRONT_BUFFER_M, distance_left)
            if step<0.28:
                return 'YAKLASMA_UST_SINIR', 'Guvenlik veya toplam ilerleme limiti'
            gx,gy,gyaw=target_point(x,y,yaw,bearing,step)
            self.go_to(gx,gy,gyaw,'KISA_GUVENLI_YAKLAS',timeout=75)
            self.wait(lambda: time.monotonic()-self.last_candidate<1.4, 4, 'ILERI_HAREKET_SONRASI_INSAN_GORUNUR')
        return 'ADIM_LIMITINDE_DURUS', 'Insan adayi goruldu, ancak kesin yakinlik dogrulanamadi'


def initial_check(node):
    for index in range(6):
        proc=subprocess.Popen([sys.executable, str(CHECK),'--mode','check'],cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        while proc.poll() is None:
            node.tick(0.1)
        data,_=proc.communicate()
        if 'Sonuc: BAGLANTI_UYGUN' in data and proc.returncode==0:
            print('GUVENLIK_ON_KONTROLU: HAZIR',flush=True)
            return
        print('DDS_ON_KONTROL_DENEMESI:',index+1, data.strip().splitlines()[-1:] if data else [],flush=True)
        end=time.monotonic()+1.0
        while time.monotonic()<end:
            node.tick()
    raise RuntimeError('GUVENLIK_ON_KONTROLU_GECMEDI')


def main():
    run_dir=ROOT/'runs/rescue_vla_nav2/visual_approach'/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run_dir.mkdir(parents=True,exist_ok=True)
    detector=None
    bridge=None
    detector_log=None
    bridge_log=None
    outcome='BASLAMADI'
    explanation=''
    code=3
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node=Approach()
    signal.signal(signal.SIGINT,lambda *_: setattr(node,'abort',True))
    signal.signal(signal.SIGTERM,lambda *_: setattr(node,'abort',True))
    try:
        if not CHECK.exists() or not DETECTOR.exists():
            raise RuntimeError('ANA_PROJE_YA_DA_ARZU_YOLO_DOSYASI_EKSIK')
        initial_check(node)
        env=dict(os.environ)
        env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
        detector_log=open(run_dir/'detector.log','w',encoding='utf-8')
        detector=subprocess.Popen([sys.executable,'-u',str(DETECTOR),'--conf',str(CONF_MIN)],cwd=ROOT,stdout=detector_log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        print('ARZU_YOLO_YAKLASMA_PID:',detector.pid,flush=True)
        node.wait(lambda: node.detection_count>=2 or detector.poll() is not None,45,'YOLO_YENIDEN_DOGRULAMA')
        if detector.poll() is not None:
            raise RuntimeError('YOLO_ERKEN_KAPANDI')
        bridge_log=open(run_dir/'watchdog_bridge.log','w',encoding='utf-8')
        bridge=subprocess.Popen([sys.executable,'-u',str(CHECK),'--mode','bridge','--execute-sim'],cwd=ROOT,stdout=bridge_log,stderr=subprocess.STDOUT,start_new_session=True)
        print('NAV2_WATCHDOG_YAKLASMA_PID:',bridge.pid,flush=True)
        node.wait(lambda: node.graph_safe() or bridge.poll() is not None,18,'NAV2_WATCHDOG_YAKLASMA')
        if bridge.poll() is not None:
            raise RuntimeError('NAV2_KOMUT_KOPRUSU_KAPANDI')
        outcome,explanation=node.approach()
        code=0 if outcome in ('YAKIN_GORSEL_GOZLEM','GORSEL_YAKINLIK_ONLEM_DURUSU') else 4
    except Exception as exc:
        outcome='GUVENLI_DURUS'
        explanation=str(exc)
        print('YAKLASMA_ENGELLENDI:',type(exc).__name__,explanation,flush=True)
    finally:
        node.cancel_active()
        stopped=False
        try:
            stopped=node.wait_still(12)
        except Exception as exc:
            explanation+=' | DURUS_DOGRULANAMADI:'+str(exc)
        now = time.monotonic()

        recent = [
            item for item in node.negative_frames
            if 0 <= now-item[1] <= 3.0
        ]

        deferred = False

        if (
            explanation == 'BEKLEME_ZAMAN_ASIMI:YOLO_YENIDEN_DOGRULAMA'
            and outcome == 'GUVENLI_DURUS'
            and stopped
            and not node.abort
            and node.fault is None
            and node.total_m <= 0.05
            and node.detection_count == 0
            and bridge is None
            and detector is not None
            and detector.poll() is None
            and len(recent) >= 5
            and now-recent[-1][1] <= 1.2
        ):
            try:
                node.fresh(require_person=False)
                deferred = True
            except RuntimeError:
                deferred = False

        print('GUNCEL_NEGATIF_KARE:', len(recent), flush=True)
        print('KESFE_DONUS_IZNI:', deferred, flush=True)

        if bridge is not None:
            terminate(bridge,'NAV2_WATCHDOG_KOPRUSU')
        if detector is not None:
            terminate(detector,'ARZU_YOLO')
        if detector_log is not None:
            detector_log.close()
        if bridge_log is not None:
            bridge_log.close()
        report={
            'schema':'rescue_visual_safe_approach_v1',
            'created_utc':datetime.now(timezone.utc).isoformat(),
            'outcome':outcome,'reason':explanation,
            'candidate_policy':'CANDIDATE_DEFER_V1',
            'candidate_deferred':deferred,
            'recent_negative_frames':len(recent),
            'accepted_detection_count':node.detection_count,
            'visual_candidate_revalidated':node.detection_count>=2,
            'approach_distance_odometry_m':round(node.total_m,3),
            'odometry_stopped_verified':stopped,
            'world_location_verified':False,
            'victim_distance_measured':False,
            'world_ground_truth_used_for_navigation':False,
            'safety_chain':'Nav2->CollisionMonitor->WatchdogBridge->SafetyWatchdog->Gazebo',
            'last_candidate':node.candidate,'last_odom_sim_s':node.sim_previous.get('odom'),
            'events':node.events,'detector_log':str(run_dir/'detector.log'),
            'bridge_log':str(run_dir/'watchdog_bridge.log'),
        }
        path=run_dir/'approach_report.json'
        path.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print('GORSEL_YAKLASMA_SONUCU:',outcome,flush=True)
        print('MESAFE_YALNIZCA_ODOMETRI:',round(node.total_m,3),'m | DURUS:',stopped,flush=True)
        print('RAPOR:',path,flush=True)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if not stopped:
            code=5
    return code


if __name__=='__main__':
    sys.exit(main())
