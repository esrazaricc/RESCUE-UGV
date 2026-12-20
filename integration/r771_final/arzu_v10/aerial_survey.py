#!/usr/bin/env python3
"""V9 hava taramasi (Esra V9 madde 1): hava kamerasinin TUM enkaz alanini taramasi, her kazazedeye kalici kimlik ve
map koordinati.

Ne yapar:
  * Gorev yoneticisinin verdigi alan dikdortgeni (dunya cercevesi) icin kapsama rotasi (serit/"lawnmower") onerir:
    serit araligi = kamera izdusumu genisligi x (1 - yan ortusme). Rota bir oneridir; IHA'yi bu modul surmez.
  * Islenen her hava karesinin izdusumunu alan izgarasina isler -> kapsama orani ve kapsanmayan hucreler.
  * Tarama bitince (finalize) her kazazede icin hava konumunu dondurur: kalici kimlik (TargetManager V001...),
    map konumu, belirsizlik, kac bagimsiz hava karesinde goruldugu.

Konum birlestirme (belirsizlik yapay kuculmez):
  konum      = hava gozlemlerinin bilesen bazinda medyani (map)
  kovaryans  = tek gozlem kovaryanslarinin medyani (World->Map dahil; 1/n ile KUCULTULMEZ: govde merkezi ve
               donusum hatasi kareler arasi bagimsiz degildir) + gozlemlerin kendi yayilim kovaryansi
Durum:
  AERIAL_CONFIRMED            >= min_independent (2) bagimsiz hava karesi ve >= 1 RGB+termal (V8 pencere ayarlari)
  AERIAL_SINGLE_OBSERVATION   yalniz bir bagimsiz kare ya da RGB+termal yok -> R18 gorevi uretilmez
Bu bir NAVIGASYON HEDEFIDIR, dogrulama degildir: kara robotu gozlem noktasinda GUNCEL kanit uretmeden kazazede
dogrulanmis sayilmaz (arrival_verifier.py). Gercek kazazede konumu girdi degildir. Yalniz standart kutuphane + NumPy.
"""
import math

import numpy as np

SCHEMA = "rescue_aerial_survey_v9"


def _sigma_h(C):
    return float(math.sqrt(max(float(np.linalg.eigvalsh(np.asarray(C, float)[:2, :2]).max()), 0.0)))


def camera_footprint_m(altitude_m, fx, width_px, height_px=None, fy=None):
    """Asagi bakan kameranin zemindeki izdusumu (genislik, yukseklik) m."""
    fy = fx if fy is None else fy
    height_px = width_px if height_px is None else height_px
    return altitude_m * width_px / fx, altitude_m * height_px / fy


class AerialSurvey:
    def __init__(self, area_world_xyxy, altitude_m, fx, width_px, height_px=None, side_overlap=0.5,
                 along_step_m=2.0, cell_m=0.5, min_independent=2, min_rgb_thermal=1):
        x0, y0, x1, y1 = [float(v) for v in area_world_xyxy]
        if not (x1 > x0 and y1 > y0):
            raise ValueError("alan: x1 > x0 ve y1 > y0 olmali")
        self.area = (x0, y0, x1, y1)
        self.alt = float(altitude_m)
        self.fw, self.fh = camera_footprint_m(self.alt, fx, width_px, height_px)
        self.overlap = float(side_overlap)
        self.along = float(along_step_m)
        self.cell = float(cell_m)
        self.nx = max(1, int(math.ceil((x1 - x0) / self.cell)))
        self.ny = max(1, int(math.ceil((y1 - y0) / self.cell)))
        self.cov = np.zeros((self.ny, self.nx), np.int32)      # her hucrenin kac karede goruldugu
        self.frames = []
        self.min_independent = int(min_independent)
        self.min_rgb_thermal = int(min_rgb_thermal)
        self.records = {}
        self.finalized_ns = None

    # ------------------------------------------------------------------ rota onerisi
    def plan_waypoints(self):
        """Serit taramasi: seritler x boyunca, seritler arasi y adimi = izdusum (1 - ortusme). Dunya cercevesi.
        Kamera goruntu ekseni dunya eksenlerine hizali varsayilir (simulasyonda Q_DOWN)."""
        x0, y0, x1, y1 = self.area
        step = max(self.fh * (1.0 - self.overlap), 0.5)
        span = (y1 - y0)
        inner = max(span - self.fh, 0.0)                 # ilk/son serit izdusum yarisi kadar iceride
        n_lines = 1 if inner <= 1e-9 else int(math.ceil(inner / step)) + 1
        ys = [y0 + span / 2.0] if n_lines == 1 else list(np.linspace(y0 + self.fh / 2, y1 - self.fh / 2, n_lines))
        # seritler arasi <= step (yan ortusme >= istenen); uclar kapsanmazsa kapsama raporu gosterir
        xs = np.arange(x0, x1 + 1e-6, self.along)
        if xs[-1] < x1 - 1e-6:
            xs = np.append(xs, x1)
        wps = []
        for i, y in enumerate(ys):
            row = xs if i % 2 == 0 else xs[::-1]
            wps += [(float(x), float(y), self.alt) for x in row]
        return wps

    # ------------------------------------------------------------------ kapsama
    def add_frame(self, stamp_ns, cam_xy_world, altitude_m=None, yaw_rad=0.0, processed=True):
        """Islenen bir hava karesinin zemindeki izdusumunu kapsama izgarasina isler (yaw: goruntu ekseni donusu)."""
        alt = self.alt if altitude_m is None else float(altitude_m)
        hw, hh = self.fw * alt / self.alt / 2.0, self.fh * alt / self.alt / 2.0
        self.frames.append({"stamp_ns": int(stamp_ns), "xy_world": [round(float(cam_xy_world[0]), 3),
                                                                    round(float(cam_xy_world[1]), 3)],
                            "altitude_m": alt, "processed": bool(processed)})
        if not processed:
            return
        x0, y0, _, _ = self.area
        cx = x0 + (np.arange(self.nx) + 0.5) * self.cell
        cy = y0 + (np.arange(self.ny) + 0.5) * self.cell
        X, Y = np.meshgrid(cx, cy)
        dx, dy = X - float(cam_xy_world[0]), Y - float(cam_xy_world[1])
        c, s = math.cos(-yaw_rad), math.sin(-yaw_rad)
        u, v = c * dx - s * dy, s * dx + c * dy
        self.cov += ((np.abs(u) <= hw) & (np.abs(v) <= hh)).astype(np.int32)

    def coverage(self):
        seen = self.cov > 0
        return {"area_world_xyxy": list(self.area), "cell_m": self.cell,
                "covered_fraction": round(float(seen.mean()), 4),
                "multi_view_fraction": round(float((self.cov >= 2).mean()), 4),
                "uncovered_cells": int((~seen).sum()), "frames": len(self.frames),
                "processed_frames": sum(1 for f in self.frames if f["processed"]),
                "footprint_m": [round(self.fw, 2), round(self.fh, 2)], "altitude_m": self.alt}

    # ------------------------------------------------------------------ kazazede kayitlari
    def _record(self, v, world_map):
        h = v.aerial_hist
        if not h:
            return None
        P = np.array([r[1][:2] for r in h], float)
        Cs = [np.asarray(r[2], float)[:2, :2] for r in h]
        xy = np.median(P, axis=0)
        tr = [float(np.trace(C)) for C in Cs]
        C_single = Cs[int(np.argsort(tr)[len(tr) // 2])]          # izi medyan olan tek gozlem kovaryansi
        C_spread = np.cov(P.T) if len(P) >= 2 else np.zeros((2, 2))
        C = C_single + C_spread
        n = len(h)
        n_rgbth = sum(1 for r in h if r[4])
        status = "AERIAL_CONFIRMED" if (n >= self.min_independent and n_rgbth >= self.min_rgb_thermal) \
            else "AERIAL_SINGLE_OBSERVATION"
        confs = [r[3] for r in h if r[3] is not None]
        wxy = world_map.map_to_world(xy) if (world_map is not None and world_map.available) else None
        return {"victim_id": v.id, "status": status, "map_xy": [round(float(xy[0]), 3), round(float(xy[1]), 3)],
                "world_xy": None if wxy is None else [round(float(wxy[0]), 3), round(float(wxy[1]), 3)],
                "covariance_m2": [[round(float(C[0, 0]), 5), round(float(C[0, 1]), 5)],
                                  [round(float(C[1, 0]), 5), round(float(C[1, 1]), 5)]],
                "sigma_h_m": round(_sigma_h(C), 3),
                "sigma_components_m": {"single_observation": round(_sigma_h(C_single), 3),
                                       "spread": round(_sigma_h(C_spread), 3) if n >= 2 else None},
                "aerial_observations": n, "aerial_rgb_thermal_observations": n_rgbth,
                "aerial_keys": sorted({r[5] for r in h}),
                "detection_confidence_max": None if not confs else round(float(max(confs)), 4),
                "detection_confidence_median": None if not confs else round(float(np.median(confs)), 4),
                "first_seen_ns": int(h[0][0]), "last_seen_ns": int(h[-1][0]),
                "world_map": None if world_map is None else world_map.info()}

    def finalize(self, mgr, stamp_ns):
        """Tarama sonu: her hava kazazedesinin konumu dondurulur ve TargetManager kaydina (v.survey, v.pos['aerial'])
        yazilir. Kara robotu sonra bu kazazedeyi gorurse ayni kimlige baglanir (konum kapisi)."""
        self.records = {}
        for v in mgr.victims:
            rec = self._record(v, mgr.world_map)
            if rec is None:
                continue
            v.survey = rec
            C = np.array(rec["covariance_m2"], float)
            v.pos["aerial"] = (np.array(rec["map_xy"], float), C, int(rec["last_seen_ns"]))
            self.records[v.id] = rec
        self.finalized_ns = int(stamp_ns)
        return self.report()

    def report(self):
        return {"schema": SCHEMA, "finalized_ns": self.finalized_ns, "coverage": self.coverage(),
                "victims": [self.records[k] for k in sorted(self.records)],
                "confirmed_victims": sorted(k for k, r in self.records.items() if r["status"] == "AERIAL_CONFIRMED"),
                "motion_authorized": False,
                "note": "Hava konumu navigasyon hedefidir; kara robotu guncel kanit uretmeden dogrulama sayilmaz."}
