#!/usr/bin/env python3
import argparse
import json
import re
import threading
import time
from pathlib import Path
from http.server import (
    BaseHTTPRequestHandler,
    ThreadingHTTPServer,
)

import rclpy
from live_telemetry import LiveTelemetry, CAMERAS

LOCK = threading.Lock()
STATE = {}
IMAGES = {}


def read_result(path):
    if path is None:
        return {"status": "SOURCE_NOT_CONFIGURED"}

    try:
        if path.stat().st_size > 5_000_000:
            return {"status": "FILE_TOO_LARGE"}

        data = json.loads(path.read_text())

        return {
            "status": "AVAILABLE",
            "source": path.name,
            "age_s": max(
                0, time.time()-path.stat().st_mtime
            ),
            "data": data,
        }

    except (OSError, ValueError):
        return {"status": "WAITING_FOR_VALID_FILE"}


def summarize_result(result, kind):
    if result.get("status") != "AVAILABLE":
        return result

    data = result["data"]

    if not isinstance(data, dict):
        return result

    steps = data.get("steps", [])
    steps = [x for x in steps if isinstance(x, dict)]
    last = steps[-1] if steps else {}

    summary = {
        "status": "AVAILABLE",
        "source": result["source"],
        "age_s": result["age_s"],
        "source_type": "RECORDED_RESULT_FILE",
        "live_session_verified": False,
        "mission_status": data.get("status"),
    }

    if kind == "vla":
        summary.update({
            "prompt": data.get("prompt"),
            "intent": data.get("intent"),
            "step_count": len(steps),
            "last_action": last.get("action"),
            "last_scores": last.get("scores"),
            "execution": last.get("execution"),
            "decision_history": [
                {
                    "step": x.get("step"),
                    "action": x.get("action"),
                    "execution": x.get("execution"),
                }
                for x in steps[-30:]
            ],
        })
    else:
        summary.update({
            "last_candidate": last.get("candidate"),
            "track_count": last.get("track_count"),
            "reported_candidates": [
                {
                    "step": x.get("step"),
                    "candidate": x["candidate"],
                }
                for x in steps
                if x.get("candidate") is not None
            ][-20:],
            "surface_evidence": last.get(
                "sahra_surface_evidence"
            ),
            "semantic_confirmation_inferred": False,
        })

    return summary


def diagnose(state):
    values = state.get("values", {})
    graph = state.get("connections", {})

    if not graph:
        return "Baglanti verisi bekleniyor."

    for topic, row in graph.items():
        if row["status"] == "FAIL":
            return (
                "Baglanti sorunu: " + topic
                + " | " + ", ".join(row["issues"])
            )

    for name in ("lidar", "odometry"):
        row = values.get(name, {})
        if not row.get("fresh"):
            return "Sensor verisi eksik veya eski: " + name

    for name, row in state.get("tf", {}).items():
        if not row.get("valid"):
            return "TF kullanilamiyor: " + name

        age = row.get("age_s")
        if age is not None and not -row.get("future_tolerance_s", 0.1) <= age <= 2:
            return "TF zaman uyumsuzlugu: " + name

    def motion(name):
        row = values.get(name)

        if not row:
            return None

        if name == "gate":
            if row.get("age_s", 999) > 4:
                return None
        elif not row.get("fresh"):
            return None

        v = row.get("linear")
        w = row.get("angular")

        if v is None or w is None:
            return None

        return abs(v) > 0.01 or abs(w) > 0.02

    active = any(
        status in (1, 2, 3)
        for row in state.get("goals", {}).values()
        for status in row.get("statuses", [])
    )

    chain = [
        "controller", "smoother",
        "collision_monitor", "gate",
        "watchdog", "odom"
    ]

    for a, b in zip(chain, chain[1:]):
        if motion(a) is True:
            downstream = motion(b)

            if downstream is None:
                return (
                    f"{a} -> {b}: cikis verisi yok "
                    "veya eski; kesin neden bilinmiyor."
                )

            if downstream is False:
                return (
                    f"Olasi hiz kesilme noktasi: {a} -> {b}. "
                    "Zaman farki veya guvenlik durusu olabilir."
                )

    gate = values.get("gate") or {}

    if gate.get("age_s", 999) <= 4:
        reason = gate.get("reason", "")
        if reason:
            return "Gate: " + reason

    if not active and motion("controller") is not True:
        return "Aktif hareket istegi gozlenmedi."

    if active and motion("controller") is not True:
        return (
            "Nav2 gorevi aktif; controller hiz "
            "komutu gozlenmedi."
        )

    return "Belirgin kesinti gozlenmedi."


class Handler(BaseHTTPRequestHandler):

    def do_GET(self):
        self.path = self.path.split("?", 1)[0]
        if self.path == "/":
            f = Path(__file__).with_name("panel.html")
            mime = "text/html; charset=utf-8"

        elif self.path == "/api/live":
            with LOCK:
                data = json.dumps(
                    STATE, ensure_ascii=False,
                    allow_nan=False
                ).encode("utf-8")

            return self.send_data(
                data, "application/json"
            )

        elif self.path.startswith("/api/camera/"):
            name = self.path.split("?", 1)[0].removeprefix(
                "/api/camera/"
            )

            if name not in CAMERAS:
                return self.send_error(404)

            with LOCK:
                row = IMAGES.get(name)

            if row is None or time.monotonic()-row[0] > 3:
                return self.send_error(503)

            return self.send_data(row[1], "image/jpeg")

        elif re.fullmatch(
            r"/(result\.json|victim_0[123]/"
            r"(rgb|thermal|depth)\.png)",
            self.path
        ):
            f = ROOT / self.path[1:]

            if not f.resolve().is_relative_to(ROOT):
                return self.send_error(403)

            mime = (
                "application/json"
                if f.suffix == ".json"
                else "image/png"
            )

        else:
            return self.send_error(404)

        try:
            data = f.read_bytes()
        except OSError:
            return self.send_error(404)

        self.send_data(data, mime)

    def send_data(self, data, mime):
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()

        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


def main():
    global ROOT, STATE, IMAGES

    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--gate-log", type=Path)
    parser.add_argument("--vla-result", type=Path)
    parser.add_argument("--victim-result", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    ROOT = args.root.resolve()

    if not ROOT.is_dir():
        parser.error("Sonuc klasoru bulunamadi")

    gate_log = args.gate_log or ROOT / "gate.log"

    rclpy.init()
    node = LiveTelemetry(gate_log)

    try:
        with ThreadingHTTPServer(
            ("127.0.0.1", args.port), Handler
        ) as server:

            thread = threading.Thread(
                target=server.serve_forever,
                daemon=True
            )
            thread.start()

            print(
                f"PANEL_URL: http://127.0.0.1:"
                f"{server.server_port}",
                flush=True
            )

            print("READ_ONLY: YES", flush=True)

            try:
                next_update = 0

                while rclpy.ok():
                    rclpy.spin_once(
                        node, timeout_sec=0.05
                    )

                    now = time.monotonic()

                    if now < next_update:
                        continue

                    next_update = now + 0.5
                    state = node.snapshot()

                    state["diagnosis"] = diagnose(state)

                    state["mission_result"] = read_result(
                        ROOT / "result.json"
                    )

                    state["vla_result"] = summarize_result(
                        read_result(args.vla_result), "vla"
                    )

                    state["victim_result"] = summarize_result(
                        read_result(args.victim_result), "victim"
                    )

                    with LOCK:
                        STATE = state
                        IMAGES = dict(node.images)

            finally:
                server.shutdown()
                thread.join(timeout=3)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
