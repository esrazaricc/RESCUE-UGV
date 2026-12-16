"""Prioritize reachable observation stops for candidate victims."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Target:
    id: str
    xy: tuple
    confidence: float | None = None
    uncertainty_m: float = 0.

    def __post_init__(self):
        if (not isinstance(self.id, str) or not self.id or len(self.xy) != 2
                or not all(math.isfinite(v) for v in self.xy)
                or (self.confidence is not None and not 0 <= self.confidence <= 1)
                or not 0 <= self.uncertainty_m < math.inf):
            raise ValueError('INVALID_TARGET')

    @classmethod
    def from_aerial_row(cls, row):
        return cls(row['frame_local_id'], tuple(row['candidate_map_xy_m']),
                   row.get('confidence'), float(row.get('uncertainty_m', 0.)))


def clear_sight(terrain, cell, target):
    """Require a clear nominal ray up to the victim cell, which may be occupied."""
    row, col = cell
    source = np.array([col + .5, row + .5])
    dest = (np.asarray(target.xy) - terrain.origin) @ terrain.rotation / terrain.resolution
    end = np.floor(dest).astype(int)
    height, width = terrain.grid.shape
    if not (0 <= end[0] < width and 0 <= end[1] < height):
        return False
    # Intersect the segment with every closed grid square in its bounding box.
    direction = dest - source
    low = np.minimum([col, row], end)
    high = np.maximum([col, row], end)
    y, x = np.mgrid[low[1]:high[1]+1, low[0]:high[0]+1]
    corners = np.stack((x, y), axis=-1)
    enter = np.zeros(x.shape)
    leave = np.ones(x.shape)
    for axis in range(2):
        a = corners[..., axis] - source[axis]
        b = a + 1.
        if direction[axis] == 0:
            leave[(a > 0) | (b < 0)] = -1.
        else:
            t1, t2 = a / direction[axis], b / direction[axis]
            enter = np.maximum(enter, np.minimum(t1, t2))
            leave = np.minimum(leave, np.maximum(t1, t2))
    before_target = (enter <= leave + 1e-12) & ((x != end[0]) | (y != end[1]))
    return bool(np.all(terrain.observed[y[before_target], x[before_target]] == 0))


def rank_targets(terrain, targets, standoff_m, observation_range_m):
    """Use finite heading-graph costs, uncertainty standoff and nominal visibility."""
    costs = terrain.costs.min(axis=0)
    stops = terrain.stop_mask & np.isfinite(costs)
    ordered = []
    for target in targets:
        ranges = np.linalg.norm(terrain.xy - target.xy, axis=-1)
        possible = stops & (ranges >= standoff_m + target.uncertainty_m)
        possible &= ranges <= observation_range_m - target.uncertainty_m
        row = dict(id=target.id, confidence=target.confidence,
                   uncertainty_m=target.uncertainty_m, status='NO_REACHABLE_OBSERVATION_STOP',
                   route_cost=None, observation_pose=None, score=None,
                   closest_stop_m=float(ranges[stops].min()) if stops.any() else None)
        confidence_weight = .75 if target.confidence is None else .5 + .5 * target.confidence
        cells = np.argwhere(possible)
        if len(cells):
            row['status'] = 'NO_CLEAR_OBSERVATION_RAY'
        for y, x in sorted(cells, key=lambda p: costs[tuple(p)]):
            if not clear_sight(terrain, (y, x), target):
                continue
            cost = float(costs[y, x])
            heading = terrain.costs[:, y, x].argmin()
            row.update(status='GEOMETRIC_OBSERVATION_STOP', route_cost=cost,
                       observation_pose=terrain.state_pose((heading, y, x)),
                       score=confidence_weight / (1. + cost),
                       candidate_range_m=float(ranges[y, x]))
            break
        ordered.append(row)
    return sorted(ordered, key=lambda r: (r['score'] is None, -(r['score'] or 0.), r['id']))
