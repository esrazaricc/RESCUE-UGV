import json
import time
import numpy as np
import rclpy
from pathlib import Path
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from vla_runtime import Runtime, encode, language, decision, save

rt = Runtime()
rclpy.init()
node = rclpy.create_node("r66_vla_shadow")
cv = CvBridge()

frames = {}
last = 0
count = 0
command = "Güvenli bölgeyi keşfet"

def receive(msg, kind):
    stamp = msg.header.stamp.sec * 10**9
    stamp += msg.header.stamp.nanosec
    if stamp <= 0:
        return
    image = cv.imgmsg_to_cv2(
        msg, "rgb8" if kind == "rgb" else "passthrough"
    )
    frames.setdefault(stamp, {})[kind] = image.copy()
    while len(frames) > 8:
        del frames[min(frames)]

for kind in ("rgb", "thermal", "depth"):
    node.create_subscription(
        Image,
        "/rescue/vla/ground/" + kind,
        lambda msg, k=kind: receive(msg, k),
        qos_profile_sensor_data
    )

print("R66_VLA_SHADOW_READY", flush=True)

try:
    while rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)

        ready = [
            t for t, f in frames.items()
            if len(f) == 3 and t > last
        ]

        if not ready:
            continue

        stamp = max(ready)
        last = stamp
        ids, lm = language(command)

        d = dict(
            ground=encode(frames[stamp], (240, 320)),
            aerial=np.zeros((1,6,640,640), np.float32),
            ids=ids,
            lm=lm,
            features=np.zeros((1,16,27), np.float32),
            mm=np.zeros((1,16), bool),
            state=np.zeros((1,7), np.float32),
            state_mask=np.zeros((1,7), bool),
            previous_executed=np.array([-100], np.int64),
            hidden=np.zeros((1,64), np.float32),
            reset=np.ones(1, bool),
            vision_mask=np.array(
                [[True,True,True,False,False,False]],
                dtype=bool
            ),
            feature_valid=np.zeros((1,16,27), bool)
        )

        y, ms = rt.infer(d)
        result = decision(
            y, [], command, "LIVE_GROUND_SHADOW", ms
        )

        count += 1
        result.update(
            sequence=count,
            stamp_ns=stamp,
            wall_time=time.time(),
            ground_available=True,
            aerial_available=False
        )

        save(Path("vla_live.json"), result)

        print(
            "VLA_LIVE",
            count,
            "ACTION:", result["raw_action"],
            "INFERENCE_MS:", round(ms, 2),
            "AUTHORIZED: False",
            flush=True
        )

except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
    rclpy.try_shutdown()
