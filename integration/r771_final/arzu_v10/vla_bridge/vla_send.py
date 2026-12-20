#!/usr/bin/env python3
"""V10 tek karar gonderici (elle test): JSON dosyasindaki karari /rescue/vla/decision'a yollar, onayi (ack) yazar.
  python3 vla_send.py test_komutlari/03_approach.json [--target V002] [--id ozel-001]
Ornek dosyalar TEST KOMUTUDUR (source = TEST_COMMAND_NOT_VLA).
"""
import argparse
import json
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--target", default=None)
    ap.add_argument("--id", default=None)
    a = ap.parse_args()
    d = json.load(open(a.file))
    if a.target:
        d["target_id"] = a.target
    d["decision_id"] = a.id or f"{d.get('decision_id', 'cli')}-{int(time.time())}"
    rclpy.init()
    n = Node("vla_send")
    topic = "/rescue/vla/operator" if "cmd" in d else "/rescue/vla/decision"
    pub = n.create_publisher(String, topic, 10)
    acks = []
    n.create_subscription(String, "/rescue/vla/decision_ack", lambda m: acks.append(json.loads(m.data)), 10)
    t0 = time.monotonic()
    while pub.get_subscription_count() == 0 and time.monotonic() - t0 < 5:
        rclpy.spin_once(n, timeout_sec=0.1)
    pub.publish(String(data=json.dumps(d)))
    print("GONDERILDI", json.dumps(d))
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5 and topic.endswith("decision"):
        rclpy.spin_once(n, timeout_sec=0.1)
        a_ = next((x for x in acks if x.get("decision_id") == d["decision_id"]), None)
        if a_:
            print("ACK", json.dumps(a_))
            break
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
