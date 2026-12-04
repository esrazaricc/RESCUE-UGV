import math
import json
import time
import sys

from pathlib import Path
from datetime import datetime, timezone


def angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def number(value):
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (ValueError, TypeError):
        return None


class BearingMemory:

    def __init__(self):
        self.records = []

    def add(self, observation):

        x, y = observation["origin_xy"]
        bearing = observation["bearing_map_rad"]
        stamp = observation["stamp_sim_s"]

        matches = []

        for record in self.records:

            ax, ay = record["anchor_xy"]

            distance = math.hypot(x-ax, y-ay)

            error = abs(angle(
                bearing-record["anchor_bearing_rad"]
            ))

            if (
                distance <= 0.45
                and error <= math.radians(8)
                and stamp > record["last_stamp"]
            ):
                matches.append((error, record))

        created = not matches

        if created:

            record = {
                "id": f"candidate_{len(self.records)+1:04d}",
                "anchor_xy": [x,y],
                "anchor_bearing_rad": bearing,
                "first_stamp": stamp,
                "last_stamp": stamp,
                "observations": 0,
                "status": "UNVERIFIED",
                "map_xyz_m": None,
                "person_confirmed": False,
                "max_area_px": 0
            }

            self.records.append(record)

        else:
            record = min(matches, key=lambda a:a[0])[1]

        record["observations"] += 1
        record["last_stamp"] = stamp
        record["latest_observation"] = observation

        record["max_area_px"] = max(
            record["max_area_px"],
            observation["area_px"]
        )

        return record, created


def self_test():

    memory = BearingMemory()

    def obs(t,x,y,deg,tid):

        return {
            "stamp_sim_s": t,
            "origin_xy": [x,y],
            "bearing_map_rad": math.radians(deg),
            "thermal_track_id": tid,
            "area_px": 30
        }

    first,_ = memory.add(
        obs(1,0,0,30,"thermal_1")
    )

    second,_ = memory.add(
        obs(2,0.1,0,32,"thermal_9")
    )

    assert first["id"] == second["id"]
    assert first["observations"] == 2

    third,_ = memory.add(
        obs(3,0,0,90,"thermal_12")
    )

    assert third["id"] != first["id"]

    fourth,_ = memory.add(
        obs(4,2,0,30,"thermal_15")
    )

    assert fourth["id"] != first["id"]

    assert len(memory.records) == 3

    assert all(
        not r["person_confirmed"]
        for r in memory.records
    )

    print("SEMANTIC_MEMORY_SELF_TEST: PASS")


def main():

    import rclpy

    from rclpy.node import Node
    from rclpy.time import Time
    from rclpy.clock import ClockType
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import String

    from tf2_ros import (
        Buffer,
        TransformListener,
        TransformException
    )

    class SemanticMemoryNode(Node):

        def __init__(self):

            super().__init__("rescue_semantic_memory")

            self.memory = BearingMemory()
            self.pending = {}
            self.last_stamp = -1.0
            self.tf_drops = 0
            self.dirty = False
            self.last_save = 0.0

            self.tf = Buffer(node=self)
            self.listener = TransformListener(
                self.tf,self
            )

            run_id = datetime.now(
                timezone.utc
            ).strftime("%Y%m%dT%H%M%S_%fZ")

            self.output = Path(
                "runs/rescue_vla_nav2/semantic_memory"
            ) / run_id

            self.output.mkdir(
                parents=True,exist_ok=False
            )

            self.log = self.output / "observations.jsonl"
            self.summary = self.output / "memory.json"

            self.sub = self.create_subscription(
                String,
                "/rescue_ugv/victim_detection",
                self.callback,
                qos_profile_sensor_data
            )

            self.timer = self.create_timer(
                0.10,self.process
            )

            self.save()

            print("SEMANTIC_MEMORY_V1: AKTIF",flush=True)
            print("MEMORY_OUTPUT:",self.output,flush=True)
            print("HAREKET KOMUTU YOK",flush=True)

        def callback(self,msg):

            try:

                payload = json.loads(msg.data)

                thermal = payload.get(
                    "thermal_fusion",{}
                )

                if thermal.get("status") != "THERMAL_SYNC_OK":
                    return

                stamp = number(
                    thermal.get("stamp_sim_s")
                )

                if stamp is None or stamp <= self.last_stamp:
                    return

                self.last_stamp = stamp

                candidates = thermal.get("candidates",[])

                if not candidates:
                    return

                if len(self.pending) >= 32:
                    oldest = min(self.pending)
                    self.pending.pop(oldest)
                    self.tf_drops += 1

                self.pending[stamp] = (
                    time.monotonic(),
                    candidates
                )

            except (ValueError,TypeError,AttributeError):
                return

        def process(self):

            for stamp in sorted(list(self.pending)):

                received,candidates = self.pending[stamp]

                if time.monotonic()-received > 2.5:

                    self.pending.pop(stamp)
                    self.tf_drops += 1
                    self.dirty = True
                    continue

                try:

                    transform = self.tf.lookup_transform(
                        "map",
                        "rescue_ugv/chassis",
                        Time(
                            nanoseconds=round(stamp*1e9),
                            clock_type=ClockType.ROS_TIME
                        )
                    )

                except TransformException:
                    # Sonraki gozlemleri zaman sirasinda isle.
                    break

                self.pending.pop(stamp)

                t = transform.transform.translation
                q = transform.transform.rotation

                yaw = math.atan2(
                    2*(q.w*q.z+q.x*q.y),
                    1-2*(q.y*q.y+q.z*q.z)
                )

                # Mevcut termal kamera geometrisi:
                # chassis'e gore x=0.36 m, yaw=0.
                ox = t.x+0.36*math.cos(yaw)
                oy = t.y+0.36*math.sin(yaw)

                for c in candidates:

                    try:

                        u = float(c["center"][0])
                        area = int(c["area_px"])

                        temp = number(
                            c.get("median_celsius")
                        )

                        if not (
                            math.isfinite(u)
                            and 0 <= u < 320
                            and area >= 12
                            and temp is not None
                        ):
                            continue

                        local_bearing = math.atan2(
                            159.5-u,190.680575
                        )

                        world_bearing = angle(
                            yaw+local_bearing
                        )

                        observation = {
                            "stamp_sim_s": stamp,
                            "origin_xy": [ox,oy],
                            "robot_xy": [t.x,t.y],
                            "robot_yaw_deg": math.degrees(yaw),
                            "bearing_map_rad": world_bearing,
                            "bearing_map_deg": math.degrees(
                                world_bearing
                            ),
                            "thermal_track_id": c.get("track_id"),
                            "bbox": c.get("bbox"),
                            "area_px": area,
                            "temperature_c": temp,
                            "surface_depth_m": number(
                                c.get("surface_depth_m")
                            ),
                            "depth_spread_m": number(
                                c.get("depth_spread_m")
                            ),
                            "rgb_supported": bool(
                                c.get("rgb_supported")
                            ),
                            "rgb_confidence": number(
                                c.get("rgb_confidence")
                            ),
                            "person_confirmed": False
                        }

                        record,created = self.memory.add(
                            observation
                        )

                        with self.log.open("a") as f:
                            f.write(json.dumps({
                                "candidate_id": record["id"],
                                **observation
                            },allow_nan=False)+"\n")

                        self.dirty = True

                        if created:

                            print(
                                "MEMORY_NEW:",
                                record["id"],
                                "| yon:",
                                round(
                                    observation["bearing_map_deg"],2
                                ),
                                "| sicaklik:",temp,
                                "| alan:",area,
                                flush=True
                            )

                        elif record["observations"] % 5 == 0:

                            print(
                                "MEMORY_UPDATE:",
                                record["id"],
                                "| gozlem:",
                                record["observations"],
                                flush=True
                            )

                    except (KeyError,ValueError,TypeError,IndexError):
                        continue

            if (
                self.dirty
                and time.monotonic()-self.last_save >= 1.0
            ):
                self.save()

        def save(self):

            report = {
                "version": "SEMANTIC_MEMORY_V1",
                "candidate_count": len(self.memory.records),
                "tf_drops": self.tf_drops,
                "candidates": self.memory.records
            }

            tmp = self.summary.with_suffix(".tmp")

            tmp.write_text(
                json.dumps(
                    report,indent=2,allow_nan=False
                )
            )

            tmp.replace(self.summary)

            self.dirty = False
            self.last_save = time.monotonic()

    rclpy.init()
    node = SemanticMemoryNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.save()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":

    if "--self-test" in sys.argv:
        self_test()

    else:
        main()
