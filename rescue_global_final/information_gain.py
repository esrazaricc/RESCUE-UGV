"""Bounded next-view gain with the existing visibility model."""
from mission_exploration_policy import visible_frontier


def visible(terrain, cell, range_m):
    if range_m < terrain.resolution / 2:
        return set()
    return visible_frontier(terrain.observed, terrain.resolution, cell, range_m)


def gain(terrain, cell, range_m, current=()):
    """First visible unknown per ray, deduplicated, excluding current visibility."""
    cells = visible(terrain, cell, range_m).difference(current)
    supported = sum(bool(terrain.aerial_floor[p]) for p in cells)
    area = terrain.resolution ** 2
    return {
        'new_unknown_cells': len(cells),
        'aerial_floor_hint_cells': supported,
        'predicted_new_area_m2': len(cells) * area,
        'weighted_gain': (len(cells) + .25 * supported) * area,
    }
