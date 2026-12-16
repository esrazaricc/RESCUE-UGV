"""Bounded destination memory. Route vertices remain eligible for transit."""
from dataclasses import dataclass, field
import math


@dataclass
class ExplorationMemory:
    radius_m: float = .55
    retry_cycles: int = 3
    cycle: int = 0
    sites: list = field(default_factory=list)

    def __post_init__(self):
        if not (math.isfinite(self.radius_m) and self.radius_m > 0 and self.retry_cycles >= 1):
            raise ValueError('INVALID_MEMORY_CONFIG')

    def advance(self):
        self.cycle += 1

    def record(self, xy, outcome, version):
        """Call after confirmed observation or failed preflight/stalled progress."""
        if (len(xy) != 2 or not all(math.isfinite(v) for v in xy)
                or outcome not in ('observed', 'blocked', 'stalled')):
            raise ValueError('INVALID_EXPLORATION_OUTCOME')
        self.sites = [s for s in self.sites if math.dist(s['xy'], xy) >= self.radius_m]
        self.sites.append(dict(xy=list(xy), outcome=outcome, version=version, cycle=self.cycle))
        self.sites = self.sites[-128:]

    def exclusion(self, xy, version):
        for entry in reversed(self.sites):
            if math.dist(entry['xy'], xy) >= self.radius_m:
                continue
            if entry['version'] != (version(entry['xy']) if callable(version) else version):
                continue
            outcome = entry['outcome']
            if outcome == 'observed' or self.cycle - entry['cycle'] < self.retry_cycles:
                return outcome
        return None

    def stalled(self, version):
        return any(s['outcome'] in ('blocked', 'stalled') and s['version'] == (version(s['xy']) if callable(version) else version)
                   and self.cycle - s['cycle'] < self.retry_cycles for s in self.sites)
