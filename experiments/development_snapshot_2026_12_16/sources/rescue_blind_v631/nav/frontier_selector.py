"""Read-only exploration recommendations for the RESCUE-VLA mission manager."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from exploration_memory import ExplorationMemory
from information_gain import gain, visible
from rescue_local_policy import MapGuard
from stop_region_policy import STOP_MARGIN_M, point_report
from target_priority import Target, rank_targets
from traversability import Footprint, Traversability, project_aerial_floor


def propose(ground, resolution, origin, rotation, pose, footprint, *,
            aerial_floor=None, aerial_obstacles=None, targets=(), memory=None,
            revision=None, sensor_range_m=4.5, standoff_m=1.8,
            observation_range_m=2.3, route_clearance_m=1., stop_clearance_m=1.3,
            limit=6, sample_budget=400):
    """Return JSON-safe ranked destinations, target assessments and diagnostics."""
    targets = tuple(targets)
    if (len({target.id for target in targets}) != len(targets)
            or not 0 < sensor_range_m <= 4.5 or not 0 <= standoff_m < observation_range_m < math.inf
            or not 1 <= limit <= 30 or not 1 <= sample_budget <= 3000):
        raise ValueError('INVALID_EXPLORATION_CONFIGURATION')
    terrain = Traversability(
        ground, resolution, origin, rotation, pose, footprint,
        aerial_floor=aerial_floor, aerial_obstacles=aerial_obstacles,
        targets=[(t.xy, t.uncertainty_m) for t in targets], standoff_m=standoff_m,
        route_clearance_m=route_clearance_m, stop_clearance_m=stop_clearance_m,
    )
    fixed_revision = revision
    if revision is None:
        digest = sha256()
        for value in (terrain.observed, terrain.aerial_floor, terrain.origin,
                      terrain.rotation, np.array([resolution, *terrain.grid.shape])):
            digest.update(value.tobytes())
        revision = digest.hexdigest()
    memory = memory if memory is not None else ExplorationMemory()
    map_geometry = np.r_[terrain.origin, terrain.rotation.ravel(), resolution]
    local_radius = math.ceil(sensor_range_m / resolution)

    def site_revision(xy):
        if fixed_revision is not None:
            return fixed_revision
        x, y = np.floor((np.asarray(xy) - terrain.origin) @ terrain.rotation / resolution).astype(int)
        height, width = terrain.grid.shape
        if not (0 <= x < width and 0 <= y < height):
            return None
        y0, y1 = max(0, y-local_radius), y+local_radius+1
        x0, x1 = max(0, x-local_radius), x+local_radius+1
        local = terrain.observed[y0:y1, x0:x1]
        digest = sha256(map_geometry.tobytes())
        digest.update(np.array([y0, x0, *local.shape], dtype=np.int64).tobytes())
        digest.update(local.tobytes())
        return digest.hexdigest()

    diagnostics = terrain.diagnostic()
    result = dict(motion_authorized=False, map_revision=revision, diagnostics=diagnostics,
                  targets=rank_targets(terrain, targets, standoff_m, observation_range_m),
                  alternatives=[])
    if terrain.start_reason != 'OK':
        return result
    current = visible(terrain, terrain.start, sensor_range_m)
    is_unknown = terrain.observed == -1
    if not is_unknown.any():
        diagnostics['reason'] = 'NO_UNKNOWN_CELLS'
        return result
    distance = np.min(terrain.costs, axis=0)
    candidates = (np.isfinite(distance) & terrain.stop_mask
                  & (np.linalg.norm(terrain.xy - pose[:2], axis=-1) >= .55))
    candidates &= distance_transform_edt(~is_unknown) * resolution <= sensor_range_m + resolution
    # Keep the cheapest candidate in each spatial tile before tracing rays.
    spacing = max(1, round(.35 / resolution))
    cells = np.argwhere(candidates)
    sampled = {}
    suppressed = 0
    for y, x in cells:
        key = (y // spacing, x // spacing)
        xy = terrain.xy[y, x]
        if memory.exclusion(xy, site_revision):
            suppressed += 1
            continue
        cost = distance[y, x]
        if key not in sampled or cost < sampled[key][0]:
            sampled[key] = (cost, y, x)
    sites = list(sampled.values())
    if len(sites) > sample_budget:
        indices = np.linspace(0, len(sites) - 1, sample_budget, dtype=int)
        sites = [sites[i] for i in indices]
    options = []
    for cost, y, x in sites:
        information = gain(terrain, (y, x), sensor_range_m, current)
        if not information['new_unknown_cells']:
            continue
        score = information['weighted_gain'] / (1. + .25 * float(cost))
        hd = terrain.costs[:, y, x].argmin()
        options.append((score, (hd, y, x), information))
    recovering = memory.stalled(site_revision)
    reason = 'ALTERNATIVE_AFTER_FAILED_PROGRESS' if recovering else 'VISIBLE_UNKNOWN_FROM_REACHABLE_STOP'
    for score, state, information in sorted(options, key=lambda option: -option[0]):
        goal = terrain.state_pose(state)
        if any(math.dist(goal[:2], p['pose'][:2]) < .55 for p in result['alternatives']):
            continue
        route = terrain.route(state)
        result['alternatives'].append(dict(
            pose=goal, site_revision=site_revision(goal[:2]), route_hint=route, route_cost=float(terrain.costs[state]),
            score=score, information_gain=information, reason=reason,
        ))
        if len(result['alternatives']) == limit:
            break
    diagnostics.update(sampled_sites=len(sites), memory_suppressed_sites=suppressed,
                       thinned_sites=len(cells) - suppressed - len(sites),
                       baseline_visible_unknown=len(current),
                       reason='OK' if options else 'NO_NOVEL_REACHABLE_VIEW')
    return result


def mission_report(grid, resolution, origin, rotation, pose, rows, *, aerial_floor=None,
                   memory=None, sensor_range_m=4.5):
    """Use the current final mission schema and padded profile as a report adapter."""
    targets = [Target.from_aerial_row(row) for row in rows]
    report = propose(grid, resolution, origin, rotation, pose, Footprint(1.16, 1.14),
                     aerial_floor=aerial_floor, targets=targets, memory=memory, limit=30,
                     sensor_range_m=min(4.5, sensor_range_m), stop_clearance_m=1.30 + STOP_MARGIN_M)
    guard = MapGuard(grid, resolution, origin, math.atan2(rotation[1, 0], rotation[0, 0]))
    hypotheses = [target.xy for target in targets]
    for alternative in report['alternatives']:
        route = [pose[:2], *(p[:2] for p in alternative['route_hint'])]
        travel = 0.
        alternative['staging_prefix'] = None
        for i in range(1, len(route)):
            travel += math.dist(route[i - 1], route[i])
            if travel > 1.50:
                break
            if travel < .55:
                continue
            point = route[i]
            radius_report = point_report(guard, point, hypotheses, STOP_MARGIN_M)
            if radius_report['verified'] and guard.check(route[:i+1]):
                alternative['staging_prefix'] = {
                    'pose': alternative['route_hint'][i-1], 'length_m': travel,
                    'offline_stop_region': radius_report,
                }
    return report


def snapshot_report(snapshot):
    """Read the same recorded capture and aerial preview as the final runtime."""
    from rescue_global_exploration import STEP, build

    capture = snapshot / 'capture'
    meta = json.loads((capture / 'MAP_REPORT.json').read_text())
    registration = json.loads((snapshot / 'REGISTRATION_GEOMETRY_V1_REPORT.json').read_text())
    preview = json.loads((snapshot / 'AERIAL_MAP_PREVIEW.json').read_text())
    rows = preview['candidates']
    check = json.loads((snapshot / 'SNAPSHOT_CHECK.json').read_text())
    if (preview.get('status') != 'PROVISIONAL_ONLY'
            or preview.get('aerial_stamp_ns') != registration.get('aerial_stamp_ns')
            or not (check.get('map_unchanged') and check.get('clock_brackets_aerial')
                    and check['pose_endpoint_delta_m'] < .05
                    and check['pose_endpoint_delta_deg'] < 2)):
        raise ValueError('SNAPSHOT_INCONSISTENT')
    model = build(capture, registration)
    grid, resolution, origin, rotation = (model[k] for k in ('g', 'res', 'org', 'rot'))
    floor = project_aerial_floor(model, grid, resolution, origin, rotation, STEP)
    yaw = Rotation.from_quat(meta['map_chassis_quat']).as_euler('xyz')[2]
    pose = [*meta['map_chassis_xyz'][:2], yaw]
    return mission_report(grid, resolution, origin, rotation, pose, rows, aerial_floor=floor)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--snapshot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = snapshot_report(args.snapshot)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
