import sys
import time
import math
import json

from pathlib import Path

import rclpy

from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Twist


def read_info(info, key):

    if isinstance(info, dict):
        value = info.get(key, 0)
    else:
        value = getattr(info, key, 0)

    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


out = Path(sys.argv[1])

rclpy.init()

node = Node("rescue_watchdog_timing_v2")

rows = []
measuring = False

def callback(msg, info):

    if not measuring:
        return

    values = [
        msg.linear.x,
        msg.linear.y,
        msg.linear.z,
        msg.angular.x,
        msg.angular.y,
        msg.angular.z
    ]

    valid = all(math.isfinite(x) for x in values)

    rows.append({
        "rx_ns": time.monotonic_ns(),
        "source_ns": read_info(
            info, "source_timestamp"
        ),
        "received_ns": read_info(
            info, "received_timestamp"
        ),
        "valid": valid,
        "nonzero": (
            any(abs(x) > 1e-6 for x in values)
            if valid else None
        )
    })


topic = "/model/rescue_ugv/cmd_vel"

sub = node.create_subscription(
    Twist,
    topic,
    callback,
    QoSProfile(
        depth=32,
        reliability=ReliabilityPolicy.RELIABLE
    )
)

print("WARMUP_STARTED")

deadline = time.monotonic() + 5

while time.monotonic() < deadline:
    rclpy.spin_once(node, timeout_sec=0.05)

print("MOTOR_ONLY_MEASUREMENT_STARTED")

start_ns = time.monotonic_ns()

measuring = True

while time.monotonic_ns() - start_ns < 60 * 10**9:
    rclpy.spin_once(node, timeout_sec=0.05)

end_ns = time.monotonic_ns()

measuring = False

rx_gaps = []
source_gaps = []
received_gaps = []
late_events = []

for a, b in zip(rows, rows[1:]):

    rx_gap = (b["rx_ns"] - a["rx_ns"]) / 1e9

    rx_gaps.append(rx_gap)

    source_gap = None
    received_gap = None

    if a["source_ns"] > 0 and b["source_ns"] > 0:

        source_gap = (
            b["source_ns"] - a["source_ns"]
        ) / 1e9

        source_gaps.append(source_gap)

    if a["received_ns"] > 0 and b["received_ns"] > 0:

        received_gap = (
            b["received_ns"] - a["received_ns"]
        ) / 1e9

        received_gaps.append(received_gap)

    if rx_gap > 0.75 or (
        source_gap is not None
        and source_gap > 0.75
    ):

        event = {
            "rx_gap_s": rx_gap,
            "source_gap_s": source_gap,
            "received_gap_s": received_gap
        }

        late_events.append(event)

        print("LATE_EVENT", json.dumps(event))


def percentile(values, p):

    if not values:
        return None

    values = sorted(values)

    return values[
        min(
            len(values) - 1,
            math.ceil(len(values) * p) - 1
        )
    ]


publishers = [
    p.node_name for p in
    node.get_publishers_info_by_topic(topic)
]

duration = (end_ns - start_ns) / 1e9

source_available = (
    len(rows) >= 2
    and all(r["source_ns"] > 0 for r in rows)
)

first_delay = (
    (rows[0]["rx_ns"] - start_ns) / 1e9
    if rows else None
)

last_age = (
    (end_ns - rows[-1]["rx_ns"]) / 1e9
    if rows else None
)

invalid = sum(not r["valid"] for r in rows)

nonzero = sum(
    r["nonzero"] is True for r in rows
)

checks = {
    "enough_messages": len(rows) >= 2,
    "first_message_fresh": (
        first_delay is not None
        and first_delay <= 0.75
    ),
    "last_message_fresh": (
        last_age is not None
        and last_age <= 0.75
    ),
    "receiver_continuity": (
        bool(rx_gaps)
        and max(rx_gaps) <= 0.75
    ),
    "source_timestamp_available": source_available,
    "source_continuity": (
        source_available
        and bool(source_gaps)
        and min(source_gaps) >= 0
        and max(source_gaps) <= 0.75
    ),
    "zero_motor_output": (
        len(rows) >= 2
        and nonzero == 0
        and invalid == 0
    ),
    "single_watchdog_publisher": (
        publishers == [
            "rescue_safety_watchdog_v2"
        ]
    )
}

report = {
    "status": (
        "WATCHDOG_TIMING_V2_PASS"
        if all(checks.values())
        else "WATCHDOG_TIMING_V2_BLOCKED"
    ),
    "checks": checks,
    "failed_checks": [
        k for k, v in checks.items()
        if not v
    ],
    "count": len(rows),
    "duration_s": duration,
    "rate_hz": len(rows) / duration,
    "max_rx_gap_s": max(rx_gaps, default=None),
    "p95_rx_gap_s": percentile(rx_gaps, 0.95),
    "p99_rx_gap_s": percentile(rx_gaps, 0.99),
    "max_source_gap_s": max(
        source_gaps, default=None
    ),
    "max_received_gap_s": max(
        received_gaps, default=None
    ),
    "source_timestamp_count": sum(
        r["source_ns"] > 0 for r in rows
    ),
    "first_delay_s": first_delay,
    "last_age_s": last_age,
    "late_events": late_events,
    "invalid_count": invalid,
    "nonzero_count": nonzero,
    "publishers": publishers,
    "clock_subscribed": False,
    "motion_authorized": False
}

(out / "SAMPLES.json").write_text(
    json.dumps(rows, indent=2, allow_nan=False)
)

(out / "REPORT.json").write_text(
    json.dumps(report, indent=2, allow_nan=False)
)

print(json.dumps(report, indent=2))

print(report["status"])

node.destroy_node()

rclpy.shutdown()
