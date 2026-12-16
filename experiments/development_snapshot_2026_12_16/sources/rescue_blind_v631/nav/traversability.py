"""Heading-aware geometry on a ground-authoritative occupancy grid."""
from dataclasses import dataclass
import math

import numpy as np

from rescue_heading_audit import lattice
from rescue_mission_plan import clearance


def occupancy(grid):
    grid = np.asarray(grid)
    if (grid.ndim != 2 or not grid.size or grid.size > 250_000
            or grid.dtype.kind not in 'iuf' or not np.isfinite(grid).all()
            or not ((grid >= -1) & (grid <= 100) & (grid == np.floor(grid))).all()):
        raise ValueError('INVALID_OCCUPANCY_GRID')
    return grid.astype(np.int16, copy=False)


@dataclass(frozen=True)
class Footprint:
    length_m: float
    width_m: float
    padding_m: float = 0.

    def __post_init__(self):
        if not (0 < self.length_m <= 5 and 0 < self.width_m <= 5
                and 0 <= self.padding_m <= 1):
            raise ValueError('INVALID_FOOTPRINT')


def project_aerial_floor(model, grid, resolution, origin, rotation, aerial_resolution):
    """Sample registered aerial floor evidence at original SLAM cell centres."""
    yy, xx = np.indices(grid.shape)
    xy = ((np.stack((xx, yy), axis=-1) + .5) * resolution) @ rotation.T + origin
    col, row = np.rint((xy - model['lo']) / aerial_resolution).astype(int).transpose(2, 0, 1)
    floor = model['free'] & (model['vals'] == -1)
    inside = (row >= 0) & (row < floor.shape[0]) & (col >= 0) & (col < floor.shape[1])
    result = np.zeros(grid.shape, dtype=bool)
    result[inside] = floor[row[inside], col[inside]]
    return result


class Traversability:
    def __init__(self, ground, resolution, origin, rotation, pose, footprint, *,
                 aerial_floor=None, aerial_obstacles=None, targets=(),
                 standoff_m=0., route_clearance_m=0., stop_clearance_m=0.):
        self.grid = occupancy(ground)
        self.resolution = float(resolution)
        self.origin, self.rotation, self.pose = (np.asarray(v, float) for v in (origin, rotation, pose))
        if (not .02 <= self.resolution <= 1 or self.origin.shape != (2,)
                or self.rotation.shape != (2, 2) or self.pose.shape != (3,)
                or not all(np.isfinite(v).all() for v in (self.origin, self.rotation, self.pose))
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(2))
                or not np.isclose(np.linalg.det(self.rotation), 1.)):
            raise ValueError('INVALID_GRID_TRANSFORM')
        limits = (standoff_m, route_clearance_m, stop_clearance_m)
        if not all(math.isfinite(v) and v >= 0 for v in limits):
            raise ValueError('INVALID_CLEARANCE')
        floor, obstacles = (np.zeros(self.grid.shape, bool) if mask is None else np.asarray(mask)
                            for mask in (aerial_floor, aerial_obstacles))
        if any(m.shape != self.grid.shape or m.dtype != bool for m in (floor, obstacles)):
            raise ValueError('INVALID_ALIGNED_AERIAL_MASK')
        self.aerial_floor = floor & ~obstacles & (self.grid == -1)
        self.observed = np.where(obstacles, 100, self.grid)
        free = self.observed == 0
        self.yaw_offset = math.atan2(self.rotation[1, 0], self.rotation[0, 0])
        cell_xy = (self.pose[:2] - self.origin) @ self.rotation / self.resolution
        self.start = tuple(int(v) for v in np.floor(cell_xy)[::-1])
        yy, xx = np.indices(free.shape)
        self.xy = ((np.stack((xx, yy), axis=-1) + .5) * self.resolution) @ self.rotation.T + self.origin
        self.obstacle_clearance = clearance(self.observed <= 0, self.resolution)
        edge_margin = self.resolution / math.sqrt(2)
        allowed = free.copy()
        if route_clearance_m:
            allowed &= self.obstacle_clearance >= route_clearance_m + edge_margin
        for xy, uncertainty_m in targets:
            allowed &= np.linalg.norm(self.xy - xy, axis=-1) >= standoff_m + uncertainty_m + edge_margin
        self.costs = np.full((8, *free.shape), np.inf)
        self.stop_mask = self.obstacle_clearance >= stop_clearance_m
        self.start_reason = 'START_UNSUPPORTED'
        y, x = self.start
        if not (0 <= y < free.shape[0] and 0 <= x < free.shape[1] and allowed[y, x]):
            return
        hx = footprint.length_m / 2 + footprint.padding_m
        hy = footprint.width_m / 2 + footprint.padding_m
        yaw = self.pose[2] - self.yaw_offset
        offset = np.linalg.norm(self.pose[:2] - self.xy[y, x])
        exact = offset < 1e-9 and abs(math.remainder(yaw, math.pi / 4)) < 1e-9
        if not exact and clearance(free, self.resolution)[y, x] < math.hypot(hx, hy) + offset:
            return
        result = lattice(free, hx, hy, self.resolution, self.start, yaw, allowed,
                         reverse_penalty=1.25, require_start_turn=not exact)
        if result is not None:
            self.costs, self.predecessors, self.source = result
            self.costs += offset
            self.start_reason = 'OK'

    def route(self, state):
        """Return pose hints (x, y, yaw), including heading changes."""
        node = int(np.ravel_multi_index(state, self.costs.shape))
        if not math.isfinite(self.costs[state]):
            raise ValueError('UNREACHABLE_STATE')
        chain = [node]
        while node != self.source:
            node = int(self.predecessors[node])
            chain.append(node)
        return [self.state_pose(np.unravel_index(node, self.costs.shape)) for node in reversed(chain)]

    def state_pose(self, state):
        heading, row, col = state
        x, y = self.xy[row, col]
        return [float(x), float(y), math.remainder(heading * math.pi / 4 + self.yaw_offset, math.tau)]

    def diagnostic(self):
        reachable = np.isfinite(self.costs)
        return {
            'reason': self.start_reason,
            'reachable_cells': int(np.count_nonzero(reachable.any(axis=0))),
            'reachable_heading_states': int(np.count_nonzero(reachable)),
            'reachable_area_m2': float(reachable.any(axis=0).sum() * self.resolution ** 2),
            'aerial_floor_hint_cells': int(self.aerial_floor.sum()),
            'ground_free_veto_cells': int(np.count_nonzero((self.grid == 0) & (self.observed != 0))),
        }
