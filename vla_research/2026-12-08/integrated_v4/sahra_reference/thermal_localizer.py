import math
import time
import json
import argparse
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import deque

import cv2
import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.time import Time
from rclpy.parameter import Parameter
from rclpy.clock import ClockType
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from thermal_fusion import decode, stamp
from thermal_detector import thermal_candidates


def rotation_matrix(r,p,y):
    cr,sr = math.cos(r),math.sin(r)
    cp,sp = math.cos(p),math.sin(p)
    cy,sy = math.cos(y),math.sin(y)

    return np.array([
        [cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr],
        [sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr],
        [-sp, cp*sr, cp*cr]
    ])


def camera_geometry(world_file):
    world = ET.parse(world_file).getroot().find("world")
    robot = world.find("model[@name='rescue_ugv']")
    link = robot.find("link[@name='chassis']")

    sensors = {
        sensor.findtext("topic"): sensor
        for sensor in link.findall("sensor")
    }

    geometry = []

    for name in ("camera", "thermal", "depth"):
        sensor = sensors["/rescue_ugv/" + name]
        camera = sensor.find("camera")

        pose_element = sensor.find("pose")

        if pose_element is not None and pose_element.attrib:
            raise ValueError("Ozel kamera pose formati")

        pose = [
            float(v) for v in
            sensor.findtext("pose", "0 0 0 0 0 0").split()
        ]

        if len(pose) != 6:
            raise ValueError("Kamera pose hatasi")

        hfov = float(camera.findtext("horizontal_fov"))
        w = int(camera.findtext("image/width"))
        h = int(camera.findtext("image/height"))

        distortion = [
            float(camera.findtext("distortion/" + key, "0"))
            for key in ("k1", "k2", "k3", "p1", "p2")
        ]

        print("KAMERA:", name)
        print("DISTORTION:", distortion)

        if any(abs(v) > 1e-8 for v in distortion):
            raise ValueError(
                "Sifir olmayan lens distortion: " + name
            )

        intrinsics = camera.find("lens/intrinsics")

        if intrinsics is not None:
            fx = float(intrinsics.findtext("fx"))
            fy = float(intrinsics.findtext("fy"))
            cx = float(intrinsics.findtext("cx"))
            cy = float(intrinsics.findtext("cy"))
            skew = float(intrinsics.findtext("s", "0"))

            if abs(skew) > 1e-8:
                raise ValueError("Kamera skew desteklenmiyor")

            source = "SDF_INTRINSICS"

        else:
            fx = w / (2 * math.tan(hfov / 2))
            fy = fx
            cx = (w - 1) / 2
            cy = (h - 1) / 2
            source = "FOV"

        if not all(
            math.isfinite(v)
            for v in (fx, fy, cx, cy, *pose)
        ) or fx <= 0 or fy <= 0:
            raise ValueError("KALIBRASYON_GECERSIZ")

        projection = camera.find("lens/projection")

        if projection is not None:
            for key, expected in (
                ("p_fx", fx), ("p_fy", fy),
                ("p_cx", cx), ("p_cy", cy),
                ("p_tx", 0), ("p_ty", 0)
            ):
                value = float(
                    projection.findtext(key, str(expected))
                )
                if abs(value - expected) > 1e-6:
                    raise ValueError(
                        "Ozel projection matrisi: " + name
                    )

        print("KALIBRASYON_KAYNAGI:", source)
        print("FX FY CX CY:", fx, fy, cx, cy)
        print("POSE:", pose)
        print("BOYUT:", w, h)

        geometry.append(
            (pose, hfov, w, h, fx, fy, cx, cy)
        )

    if not geometry[0] == geometry[1] == geometry[2]:
        raise ValueError("KAMERALAR_ESLESMIYOR")

    pose, hfov, w, h, fx, fy, cx, cy = geometry[0]

    print("UC_KAMERA_KALIBRASYONU: ESLESTI")

    return {
        "w": w,
        "h": h,
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy,
        "translation": np.array(pose[:3]),
        "rotation": rotation_matrix(*pose[3:])
    }


def transform_point(point, transform):
    q = transform.rotation
    t = transform.translation

    v = np.array([q.x,q.y,q.z])
    norm = math.sqrt(np.dot(v,v)+q.w*q.w)

    if not math.isfinite(norm) or norm<1e-9:
        raise ValueError("TF_ROTATION_INVALID")

    v = v/norm
    qw = q.w/norm

    result = (
        point
        + 2*qw*np.cross(v,point)
        + 2*np.cross(v,np.cross(v,point))
    )

    return result+np.array([t.x,t.y,t.z])


class ThermalLocalizer(Node):

    def __init__(self,geometry):
        super().__init__(
            "rescue_thermal_localizer",
            parameter_overrides=[
                Parameter(
                    "use_sim_time",
                    Parameter.Type.BOOL,
                    True
                )
            ]
        )

        self.g = geometry
        self.thermal = deque(maxlen=30)
        self.depth = deque(maxlen=30)

        self.last_stamp = -1
        self.last_log = 0

        self.tf = Buffer()
        self.listener = TransformListener(self.tf,self)

        self.pub = self.create_publisher(
            String,
            "/rescue_ugv/thermal_locations",
            10
        )

        self.sub1 = self.create_subscription(
            Image,
            "/rescue_ugv/thermal",
            lambda m:self.store(self.thermal,m),
            qos_profile_sensor_data
        )

        self.sub2 = self.create_subscription(
            Image,
            "/rescue_ugv/depth",
            lambda m:self.store(self.depth,m),
            qos_profile_sensor_data
        )

        self.recent_detections = deque(maxlen=30)
        self.detection_sub = self.create_subscription(
            String, "/rescue_ugv/victim_detection", self.on_detection, 10
        )
        self.scans = deque(maxlen=20)
        self.scan_sub = self.create_subscription(
            LaserScan, "/rescue_ugv/scan", self.on_scan, qos_profile_sensor_data
        )
        self.timer = self.create_timer(0.1,self.process)

        self.output = Path(
            "test_sonuclari/thermal_locations.jsonl"
        )

        self.output.parent.mkdir(
            parents=True,exist_ok=True
        )

        print("THERMAL_LOCALIZER: HAZIR",flush=True)

    def on_scan(self, msg):
        self.scans.append((stamp(msg), time.monotonic(), msg))

    def lidar_evidence(self, ts, bbox, depth_m, planar_m):
        now = time.monotonic()
        scans = [
            (abs(scan_stamp - ts), scan)
            for scan_stamp, received, scan in self.scans
            if abs(scan_stamp - ts) <= 0.05 and now - received <= 1.0
        ]
        if not scans:
            return {"status": "NO_SYNCHRONIZED_SCAN"}

        skew, scan = min(scans, key=lambda item: item[0])
        try:
            tf = self.tf.lookup_transform(
                "rescue_ugv/chassis", scan.header.frame_id,
                Time.from_msg(scan.header.stamp, clock_type=ClockType.ROS_TIME),
            )
        except Exception:
            return {"status": "SCAN_TF_UNAVAILABLE"}

        x1, y1, x2, y2 = bbox
        inside = []
        for i, distance in enumerate(scan.ranges):
            if not math.isfinite(distance) or not scan.range_min <= distance <= scan.range_max:
                continue
            angle = scan.angle_min + i * scan.angle_increment
            point = np.array([distance * math.cos(angle), distance * math.sin(angle), 0.0])
            chassis_point = transform_point(point, tf.transform)
            forward, left, up = self.g["rotation"].T @ (
                chassis_point - self.g["translation"]
            )
            if forward <= 0:
                continue
            u = self.g["cx"] - self.g["fx"] * left / forward
            v = self.g["cy"] - self.g["fy"] * up / forward
            if x1 <= u < x2 and y1 <= v < y2:
                inside.append((i, forward, math.hypot(chassis_point[0], chassis_point[1])))

        if not inside:
            return {"status": "NO_LIDAR_POINTS_IN_BOX", "sync_ms": round(skew * 1000, 2)}

        near = [
            item for item in inside
            if abs(item[1] - depth_m) <= 0.25
            and abs(item[2] - planar_m) <= 0.25
        ]
        pair = any(b[0] == a[0] + 1 for a, b in zip(near, near[1:]))
        evidence = {
            "status": "CONSISTENT" if pair else "INSUFFICIENT_LIDAR_SUPPORT",
            "sync_ms": round(skew * 1000, 2),
            "points_in_box": len(inside),
            "matching_points": len(near),
        }
        if pair:
            evidence["robot_planar_distance_m"] = round(
                float(np.median([item[2] for item in near])), 3
            )
        return evidence

    def on_detection(self, msg):
        try:
            data = json.loads(msg.data)
            fusion = data["thermal_fusion"]
            stamp = float(fusion["stamp_sim_s"])
            if (
                data.get("detected") is True
                and data.get("rgb_confirmed") is True
                and fusion.get("thermal_ok") is True
                and math.isfinite(stamp)
            ):
                self.recent_detections.append((stamp, fusion["candidates"]))
        except (KeyError, TypeError, ValueError, AttributeError):
            return

    def store(self,buffer,msg):
        buffer.append((stamp(msg),time.monotonic(),msg))

    def process(self):

        now = time.monotonic()

        for ts,received,tm in reversed(self.thermal):

            if ts<=self.last_stamp or now-received>1:
                continue

            matches = [
                d for d in self.depth
                if abs(d[0]-ts)<=0.02
                and now-d[1]<=1
            ]

            if not matches:
                continue

            ds,_,dm = min(
                matches,key=lambda d:abs(d[0]-ts)
            )

            detection_ready = any(
                abs(thermal_stamp - ts) <= 0.0001
                for thermal_stamp, _ in self.recent_detections
            )
            if not detection_ready and now - received < 0.6:
                continue

            self.last_stamp = ts

            try:
                self.localize(tm,dm,ts,ds)
            except Exception as exc:
                print(
                    "LOCALIZER_ERROR:",str(exc),
                    flush=True
                )

            return

    def localize(self,tm,dm,ts,ds):

        if tm.encoding.lower() not in ("mono16","16uc1"):
            return

        if dm.encoding.upper()!="32FC1":
            return

        thermal = decode(tm,"u2")
        depth = decode(dm,"f4")

        expected = (self.g["h"],self.g["w"])

        if thermal.shape!=expected or depth.shape!=expected:
            return

        _,mask,_ = thermal_candidates(thermal)

        n,labels,stats,centers = (
            cv2.connectedComponentsWithStats(mask)
        )

        locations = []

        for i in range(1,n):

            x,y,w,h,area = map(int,stats[i])

            if area<12:
                continue

            valid = (
                (labels==i)
                & np.isfinite(depth)
                & (depth>0.1)
                & (depth<30)
            )

            rows,cols = np.where(valid)

            u = x + (w - 1) / 2
            v = y + (h - 1) / 2
            ray = self.g["rotation"] @ np.array([
                1.0,
                -(u - self.g["cx"]) / self.g["fx"],
                -(v - self.g["cy"]) / self.g["fy"],
            ])
            bbox_bearing = round(math.degrees(math.atan2(ray[1], ray[0])), 2)

            if len(rows)<12 or len(rows)/area<0.5:
                locations.append({
                    "bbox": [x, y, x+w, y+h],
                    "status": "INSUFFICIENT_DEPTH",
                    "depth_quality_ok": False,
                    "bearing_deg": bbox_bearing,
                    "bbox_bearing_deg": bbox_bearing,
                    "chassis_xyz_m": None,
                    "map_xyz_m": None,
                    "map_location_available": False,
                    "person_confirmed": False,
                    "person_distance_verified": False,
                    "person_distance_m": None,
                })
                continue

            d = depth[valid].astype(np.float64)

            spread = float(
                np.percentile(d,90)
                -np.percentile(d,10)
            )

            # Gazebo kamera eksenleri:
            # X ileri, Y sol, Z yukari.

            points = np.column_stack([
                d,
                -(cols-self.g["cx"])*d/self.g["fx"],
                -(rows-self.g["cy"])*d/self.g["fy"]
            ])

            chassis_points = (
                points@self.g["rotation"].T
                +self.g["translation"]
            )

            point = np.median(chassis_points,axis=0)

            location = {
                "bbox":[x,y,x+w,y+h],
                "status":"THERMAL_SURFACE_CANDIDATE",
                "bbox_bearing_deg": bbox_bearing,
                "depth_median_m":round(float(np.median(d)),3),
                "depth_spread_m":round(spread,3),
                "depth_quality_ok":spread<=0.5,
                "valid_fraction":round(len(rows)/area,3),
                "chassis_xyz_m":point.round(3).tolist(),
                "bearing_deg":round(
                    math.degrees(math.atan2(point[1],point[0])),
                    2
                ),
                "map_xyz_m":None,
                "map_location_available":False,
                "person_confirmed":False
            }

            if spread<=0.5:
                try:
                    tf = self.tf.lookup_transform(
                        "map",
                        "rescue_ugv/chassis",
                        Time.from_msg(
                            tm.header.stamp,
                            clock_type=ClockType.ROS_TIME
                        )
                    )

                    p = transform_point(
                        point,tf.transform
                    )

                    if np.isfinite(p).all():
                        location["map_xyz_m"] = (
                            p.round(3).tolist()
                        )
                        location["map_location_available"] = True

                except Exception:
                    pass

            matched = any(
                candidate.get("bbox") == location["bbox"]
                and candidate.get("rgb_supported") is True
                and candidate.get("streak", 0) >= 2
                for thermal_stamp, candidates in self.recent_detections
                if abs(thermal_stamp - ts) <= 0.0001
                for candidate in candidates
            )
            verified = matched and location["depth_quality_ok"]
            location["person_confirmed"] = matched
            if location["depth_quality_ok"]:
                location["lidar_evidence"] = self.lidar_evidence(
                    ts, location["bbox"], float(np.median(d)),
                    math.hypot(point[0], point[1]),
                )
            else:
                location["chassis_xyz_m"] = None
                location["bearing_deg"] = bbox_bearing
                location["lidar_evidence"] = {"status": "DEPTH_QUALITY_INSUFFICIENT"}
            location["person_distance_verified"] = verified
            location["person_distance_m"] = (
                round(math.hypot(point[0], point[1]), 3) if verified else None
            )
            locations.append(location)

        result = {
            "stamp_sim_s":ts,
            "depth_sync_ms":round(abs(ts-ds)*1000,2),
            "locations":locations
        }

        self.pub.publish(
            String(data=json.dumps(result))
        )

        if time.monotonic()-self.last_log>=2:
            self.last_log = time.monotonic()

            print(
                "THERMAL_LOCATION:",
                json.dumps(result),
                flush=True
            )

            with self.output.open("a") as f:
                f.write(json.dumps(result)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--world",required=True)
    args = parser.parse_args()

    geometry = camera_geometry(args.world)

    print(
        "KAMERA_KALIBRASYONU:",
        geometry["fx"],
        geometry["translation"],
        flush=True
    )

    rclpy.init()
    node = ThermalLocalizer(geometry)

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__=="__main__":
    main()
