#!/usr/bin/env python3
"""V8 canli akis denetcisi (Esra 16.12.2026, madde 1): her kare icin sensor zaman damgalarini ve icerigi denetler.

Eski, tekrarlanan ya da eszamanliligi bozulmus kareleri ISARETLER; modeli/izleyiciyi yeniden baslatmaz. Isaretli kare
yine islenir (izleyici durumunu korumak icin) ama `independent=False` olur: bagimsiz gozlem ve dogrulama sayilmaz.
Bayraklar:
  OUT_OF_ORDER      kare damgasi son kareden kucuk              -> islenmez
  DUPLICATE_STAMP   kare damgasi son kareyle ayni                -> islenmez
  STALE             saat (now_ns) - kare damgasi > max_age_s      -> bagimsiz degil
  DESYNC            sensor damgalari arasi fark > max_skew_ns     -> bagimsiz degil
  REPEATED_CONTENT  rgb+termal+derinlik icerigi onceki kareyle bit bit ayni -> bagimsiz degil
  SENSOR_STALLED:<s> sensorun kendi damgasi ilerlemedi (donmus sensor) -> bagimsiz degil
  MISSING:<s>       sensor yok / bos                              -> kare yine islenir, o sensor yok sayilir
"""
import hashlib

import numpy as np

SENSORS = ("rgb", "thermal", "depth")
DEFAULTS = {"max_skew_ns": 50_000_000, "max_age_s": 1.0, "stall_ns_tolerance": 0}


def _h(a):
    if a is None:
        return None
    return hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=8).hexdigest()


class StreamGuard:
    """Bir kaynagin (ground | aerial) akisini denetler. check() her kare icin cagrilir."""

    def __init__(self, name, cfg=None, sensors=SENSORS):
        self.name, self.c = name, dict(DEFAULTS, **(cfg or {}))
        self.sensors = tuple(sensors)
        self.last_stamp = None
        self.last_hash = None
        self.last_sensor_stamps = {}
        self.frames = 0
        self.counts = {}
        self.last_good_ns = None

    def check(self, stamp_ns, sensor_stamps_ns=None, arrays=None, now_ns=None):
        arrays = arrays or {}
        st = sensor_stamps_ns or {}
        flags = []
        stamp_ns = int(stamp_ns)
        if self.last_stamp is not None:
            if stamp_ns < self.last_stamp:
                flags.append("OUT_OF_ORDER")
            elif stamp_ns == self.last_stamp:
                flags.append("DUPLICATE_STAMP")
        missing = [s for s in self.sensors if arrays.get(s) is None or s not in st]
        flags += [f"MISSING:{s}" for s in missing]
        have = [int(st[s]) for s in self.sensors if s in st and arrays.get(s) is not None]
        if len(have) >= 2 and max(have) - min(have) > int(self.c["max_skew_ns"]):
            flags.append("DESYNC")
        if now_ns is not None and (int(now_ns) - stamp_ns) > self.c["max_age_s"] * 1e9:
            flags.append("STALE")
        for s in self.sensors:
            if s in st and arrays.get(s) is not None and s in self.last_sensor_stamps and \
                    int(st[s]) <= self.last_sensor_stamps[s] + int(self.c["stall_ns_tolerance"]) and \
                    stamp_ns > (self.last_stamp or 0):
                flags.append(f"SENSOR_STALLED:{s}")
        hashes = {s: _h(arrays.get(s)) for s in self.sensors}
        content = hashlib.blake2b(("|".join(str(hashes[s]) for s in self.sensors)).encode(), digest_size=8).hexdigest()
        if content == self.last_hash and "OUT_OF_ORDER" not in flags:
            flags.append("REPEATED_CONTENT")
        process = "OUT_OF_ORDER" not in flags and "DUPLICATE_STAMP" not in flags
        blocking = [f for f in flags if f in ("OUT_OF_ORDER", "DUPLICATE_STAMP", "STALE", "DESYNC", "REPEATED_CONTENT")
                    or f.startswith("SENSOR_STALLED")]
        independent = process and not blocking
        if process:
            self.last_stamp = stamp_ns
            self.last_hash = content
            for s in self.sensors:
                if s in st and arrays.get(s) is not None:
                    self.last_sensor_stamps[s] = int(st[s])
        self.frames += 1
        for f in flags:
            k = f.split(":")[0]
            self.counts[k] = self.counts.get(k, 0) + 1
        if independent:
            self.last_good_ns = stamp_ns
        return {"source": self.name, "stamp_ns": stamp_ns, "flags": flags, "process": process,
                "independent": independent, "content_hash": content, "sensor_hashes": hashes,
                "status": "OK" if not flags else ("REJECTED" if not process else "DEGRADED"),
                "usable_for_confirmation": independent and not missing}

    def health(self, now_ns):
        age = None if self.last_stamp is None else (int(now_ns) - self.last_stamp) / 1e9
        return {"source": self.name, "frames": self.frames, "flag_counts": dict(self.counts),
                "last_stamp_ns": self.last_stamp, "last_independent_ns": self.last_good_ns,
                "stream_age_s": None if age is None else round(age, 3),
                "stream_status": "NO_DATA" if age is None else ("STALLED" if age > self.c["max_age_s"] else "LIVE")}
