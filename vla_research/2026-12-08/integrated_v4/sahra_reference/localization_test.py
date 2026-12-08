import json
import math
import unittest
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from sensor_msgs.msg import Image, LaserScan

from thermal_localizer import ThermalLocalizer
from thermal_detector import thermal_candidates


def image(array, encoding):
    msg = Image()
    msg.height, msg.width = array.shape
    msg.encoding = encoding
    msg.step = array.strides[0]
    msg.data = array.tobytes()
    return msg


class LocalizationTest(unittest.TestCase):
    def localize(self, depth_value, rgb_stamp):
        thermal = np.full((48, 64), 29315, dtype="<u2")
        thermal[20:40, 10:30] = 30800
        _, _, candidates = thermal_candidates(thermal)
        self.assertEqual(len(candidates), 1)
        bbox = candidates[0]["bbox"]
        node = SimpleNamespace(
            g={
                "h": 48, "w": 64, "fx": 50, "fy": 50, "cx": 31.5, "cy": 23.5,
                "rotation": np.eye(3), "translation": np.array([0.36, 0, 0.12]),
            },
            pub=Mock(),
            lidar_evidence=lambda *args: {"status": "NO_SYNCHRONIZED_SCAN"},
            recent_detections=[
                (rgb_stamp, [{"bbox": bbox, "rgb_supported": True, "streak": 3}])
            ],
            last_log=float("inf"),
        )
        depth = np.full((48, 64), depth_value, dtype="<f4")
        ThermalLocalizer.localize(node, image(thermal, "mono16"),
                                  image(depth, "32FC1"), 10.0, 10.0)
        payload = json.loads(node.pub.publish.call_args.args[0].data)
        self.assertEqual(len(payload["locations"]), 1)
        return payload["locations"][0]

    def test_invalid_depth_keeps_only_direction(self):
        result = self.localize(float("nan"), rgb_stamp=10.0)
        self.assertEqual(result["status"], "INSUFFICIENT_DEPTH")
        self.assertTrue(math.isfinite(result["bbox_bearing_deg"]))
        self.assertIsNone(result["chassis_xyz_m"])
        self.assertIsNone(result["map_xyz_m"])
        self.assertFalse(result["person_distance_verified"])
        self.assertIsNone(result["person_distance_m"])

    def test_lidar_must_agree_on_planar_distance(self):
        scan = LaserScan()
        scan.header.frame_id = "lidar"
        scan.angle_min = -0.02
        scan.angle_increment = 0.02
        scan.range_min = 0.1
        scan.range_max = 10.0
        scan.ranges = [2.4, 2.4, 2.4]
        transform = SimpleNamespace(
            rotation=SimpleNamespace(x=0, y=0, z=0, w=1),
            translation=SimpleNamespace(x=0, y=0, z=0.20),
        )
        node = SimpleNamespace(
            scans=[(10.0, time.monotonic(), scan)],
            tf=Mock(),
            g={
                "fx": 50, "fy": 50, "cx": 31.5, "cy": 23.5,
                "rotation": np.eye(3), "translation": np.array([0.36, 0, 0.12]),
            },
        )
        node.tf.lookup_transform.return_value = SimpleNamespace(transform=transform)
        bbox = [20, 15, 45, 35]
        supported = ThermalLocalizer.lidar_evidence(node, 10.0, bbox, 2.04, 2.4)
        rejected = ThermalLocalizer.lidar_evidence(node, 10.0, bbox, 2.04, 2.0)
        self.assertEqual(supported["status"], "CONSISTENT")
        self.assertEqual(rejected["status"], "INSUFFICIENT_LIDAR_SUPPORT")

    def test_stale_rgb_does_not_verify_distance(self):
        result = self.localize(2.0, rgb_stamp=9.0)
        self.assertTrue(result["depth_quality_ok"])
        self.assertFalse(result["person_distance_verified"])
        self.assertIsNone(result["person_distance_m"])

    def test_matching_rgb_and_valid_depth_verify_distance(self):
        result = self.localize(2.0, rgb_stamp=10.0)
        self.assertTrue(result["person_distance_verified"])
        self.assertGreater(result["person_distance_m"], 2.0)


if __name__ == "__main__":
    unittest.main()
