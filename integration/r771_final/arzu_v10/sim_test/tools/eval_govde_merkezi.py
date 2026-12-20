#!/usr/bin/env python3
"""NAV2_E2E.json -> geometrik govde merkezine gore hava / kara hatasi ve Sahra'nin 0.30 m eslestirme kurali.
Govde merkezi: kazazede mesh sinir kutusu merkezi (model orijininden 0.887 m). Gercek konumlar yalniz degerlendirme.
  python3 eval_govde_merkezi.py LOG_DIR   -> LOG_DIR/GOVDE_MERKEZI_030.json
"""
import json
import math
import sys
from pathlib import Path

BC = {"V001": (-13.55, -3.74), "V002": (-11.151, -6.203), "V003": (13.753, -7.608)}      # victim_01..03
ORG = {"V001": (-13.547, -2.853), "V002": (-11.952, -5.822), "V003": (13.307, -8.375)}  # model orijinleri
LIMIT = 0.30


def main():
    log = Path(sys.argv[1])
    d = json.loads((log / "NAV2_E2E.json").read_text())
    out = []
    for t in d["visits"]:
        tid = t["task"]["target_id"]
        bc, a = BC[tid], t["task"]["target_xy_map"]
        ax = math.degrees(math.atan2(bc[1] - ORG[tid][1], bc[0] - ORG[tid][0]))
        for i, at in enumerate(t["attempts"], 1):
            if "verification" not in at:
                out.append({"target": tid, "view": i, "result": at.get("result")})
                continue
            v, go = at["verification"], at["ground_observation"]
            g, tr, am = v.get("ground_xy_map"), at["eval_robot_truth_xyyaw"], at["amcl_xy_at_end"]
            r = {"target": tid, "view": i, "ray_deg": at["ray_deg"],
                 "view_angle_to_body_axis_deg": round(abs((at["ray_deg"] - ax + 90) % 180 - 90), 1),
                 "nav2": at["nav2"], "dist_to_target_m": at["dist_to_target_m"], "status": v["status"],
                 "rgb_seen": go["rgb_seen"], "thermal_seen": go["thermal_seen"],
                 "max_rgb_thermal_obs": go["max_rgb_thermal_obs"], "reasons": go["reasons"],
                 "aerial_err_bodycenter_m": round(math.dist(a, bc), 3),
                 "amcl_vs_truth_xy_m": round(math.dist(am, tr[:2]), 3),
                 "amcl_minus_truth_yaw_deg": round(math.degrees(at["amcl_yaw_rad"] - tr[2]), 2)}
            if g:
                th = at["amcl_yaw_rad"]
                dx, dy = g[0] - am[0], g[1] - am[1]
                bx, by = math.cos(th) * dx + math.sin(th) * dy, -math.sin(th) * dx + math.cos(th) * dy
                x, y, T = tr
                gt = (x + math.cos(T) * bx - math.sin(T) * by, y + math.sin(T) * bx + math.cos(T) * by)
                r.update({"ground_err_bodycenter_m": round(math.dist(g, bc), 3),
                          "ground_err_bodycenter_truepose_m": round(math.dist(gt, bc), 3),
                          "aerial_ground_dist_m": round(math.dist(a, g), 3),
                          "sahra_030_pass": math.dist(a, g) <= LIMIT, "verifier_gate": v["same_victim"]})
            out.append(r)
            print(json.dumps({k: r.get(k) for k in ("target", "view", "view_angle_to_body_axis_deg", "status",
                                                    "aerial_err_bodycenter_m", "ground_err_bodycenter_m",
                                                    "ground_err_bodycenter_truepose_m", "aerial_ground_dist_m",
                                                    "sahra_030_pass", "result")}))
    (log / "GOVDE_MERKEZI_030.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
