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

from sensor_msgs.msg import Image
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

        self.timer = self.create_timer(0.1,self.process)

        self.output = Path(
            "test_sonuclari/thermal_locations.jsonl"
        )

        self.output.parent.mkdir(
            parents=True,exist_ok=True
        )

        print("THERMAL_LOCALIZER: HAZIR",flush=True)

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

            if len(rows)<12 or len(rows)/area<0.5:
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
