import math
import pathlib
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'rescue_final_integration'))
from approach_geometry import bearing_from_bbox, corridor_clearance, target_point, get_box_height


class GeometryTests(unittest.TestCase):
    def test_bearing(self):
        self.assertAlmostEqual(bearing_from_bbox([150, 30, 170, 90]), 0, places=4)
        self.assertGreater(bearing_from_bbox([60, 20, 80, 110]), 0.3)
        self.assertLess(bearing_from_bbox([240, 20, 260, 110]), -0.3)

    def test_clearance(self):
        scan = SimpleNamespace(ranges=[4.0] * 360, angle_min=-math.pi, angle_increment=2*math.pi/360, range_min=0.12, range_max=12.0)
        self.assertAlmostEqual(corridor_clearance(scan, 0), 4.0)
        scan.ranges[180] = 1.5
        self.assertAlmostEqual(corridor_clearance(scan, 0), 1.5)
        self.assertAlmostEqual(corridor_clearance(scan, 1.4), 4.0)

    def test_target(self):
        x, y, yaw = target_point(1, 2, 0, math.pi/2, 0.5)
        self.assertAlmostEqual(x, 1)
        self.assertAlmostEqual(y, 2.5)
        self.assertEqual(get_box_height([1, 2, 3, 52]), 50)


if __name__ == '__main__':
    unittest.main()
