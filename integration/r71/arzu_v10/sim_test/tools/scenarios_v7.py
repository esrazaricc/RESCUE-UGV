"""V7 (Esra 16.12.2026): mesafeye bagli algilama, aktif gozlem, kismi ortulme ve hava-kara eslestirme test sahneleri.

Dunyalar: W1, W2, D2 (S71 kalibrasyon dunyasi KULLANILMAZ). Kazazede konumlari onceki tum senaryolardaki kazazede ve
sicak nesne konumlarindan >= 3 m uzakta, yukseklik haritasinda bos yaklasma koridoru olan yerlerden, sonuclara
bakilmadan ilk uygun aday secilerek belirlendi (find_corridors). Kiyafetlerin cogu egitimde gorulmeyen 'toz'.
Her dunyada iki kazazede (bir yatan, bir oturan), her biri ayri koridorda. Gorus (view) basina kazazede yonu degisir,
robot hep ayni koridordan yaklasir:
  on    : yatan -> bas ucu robota donuk (govde ekseni boyunca); oturan -> yuzu robota donuk
  arka  : yatan -> ayak ucu robota donuk; oturan -> sirti robota donuk
  yan   : yatan -> govdeye dik (yandan); oturan -> profil
  ortulu: 'yan' + robot ile kazazede arasinda, kazazede merkezinden 0.55 m onde dikey enkaz levhasi (1.2 x 0.6 m,
          termal yok); levha govdenin bir yarisini (yatan: ayak tarafi, oturan: yan yarisi) kapatacak sekilde yanal
          0.6 m kaydirilir.
Yaklasma: robot merkezi -> kazazede merkezi yatay mesafe 8 / 6 / 5 / 4 / 3 / 2 / 1.8 m duruslar. Her durusta robot
hedeften 30 derece (sira ile +/-) uzaga doner, sonra hedefe doner (donus kaydedilir) ve 2 s bekler (gozlem penceresi).
Sicak dikkat dagitici (insan bandinda cansiz nesne): her dunyada bir tane, kazazede koridorunun yaninda.
Gercek konumlar yalnizca sahne kurulumu ve degerlendirmede kullanilir; algilama/takip girdisi degildir.
"""
import json
import math
from pathlib import Path

import numpy as np

from scene import body_frame

D2R = math.pi / 180
DISTS = (8.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.8)
VIEWS = ("on", "arka", "yan", "ortulu")
WALL = {"idx": 0, "size": (1.2, 0.6, 0.12), "ahead_m": 0.55, "lateral_m": 0.6, "z": 0.3, "tilt": 90 * D2R}
TURN_DEG = 30.0
WINDOW_S = 2.0

# dunya basina kazazedeler: (id, tur, poz, sicak dikkat dagitici)
WORLD_VICTIMS = {
    "W1": [("W1V7_lie", "marcus_toz", "sirtustu"), ("W1V7_sit", "sitting_kirmizi", "oturan")],
    "W2": [("W2V7_lie", "carlos_toz", "yuzustu"), ("W2V7_sit", "sitting_toz", "oturan")],
    "D2": [("D2V7_lie", "marcus_kirmizi", "sirtustu"), ("D2V7_sit", "sitting", "oturan")],
}
DISTRACTOR = {"W1": "hayvan_kopek", "W2": "kukla_ten_308", "D2": "radyator_sicak"}


def facing_unit(kind, pose, yaw):
    """Yatan: govde ekseni (ayak -> bas). Oturan: yuzun baktigi yon (yaw 0 -> -y; sim modeli, S71_K1 goruntusu)."""
    if pose == "oturan":
        return (math.cos(yaw - math.pi / 2), math.sin(yaw - math.pi / 2))
    return tuple(body_frame(kind, 0.0, 0.0, yaw, pose)["axis"])


def victim_for_view(vid, kind, pose, center, u, view):
    """Kazazede model orijini ve yaw'i: govde merkezi 'center', robot -> kazazede yonu u."""
    a_u = math.atan2(u[1], u[0])
    if pose == "oturan":
        # facing = yaw - 90 deg; on: facing = -u ; arka: facing = u ; yan/ortulu: facing = -u dondurulmus 90 deg
        want = {"on": a_u + math.pi, "arka": a_u, "yan": a_u + math.pi / 2, "ortulu": a_u + math.pi / 2}[view]
        yaw = want + math.pi / 2
    else:
        ax0 = body_frame(kind, 0.0, 0.0, 0.0, pose)["axis"]
        a0 = math.atan2(ax0[1], ax0[0])
        # on: bas robota (eksen = -u); arka: ayak robota (eksen = u); yan: eksen u'ya dik
        want = {"on": a_u + math.pi, "arka": a_u, "yan": a_u + math.pi / 2, "ortulu": a_u + math.pi / 2}[view]
        yaw = want - a0
    yaw = math.atan2(math.sin(yaw), math.cos(yaw))
    f = body_frame(kind, 0.0, 0.0, yaw, pose)
    c0 = ((f["foot"][0] + f["head"][0]) / 2, (f["foot"][1] + f["head"][1]) / 2)
    return {"id": vid, "kind": kind, "pose": pose, "x": round(center[0] - c0[0], 4), "y": round(center[1] - c0[1], 4),
            "yaw": round(yaw, 6), "view": view}


def wall_pose(victim, center, u):
    """Ortucu levha: merkezden robota dogru ahead_m, yanal lateral_m (yatan: ayak tarafina; oturan: +yanal)."""
    lat = (-u[1], u[0])
    sgn = 1.0
    if victim["pose"] != "oturan":
        f = body_frame(victim["kind"], victim["x"], victim["y"], victim["yaw"], victim["pose"])
        to_foot = (f["foot"][0] - center[0], f["foot"][1] - center[1])
        sgn = 1.0 if to_foot[0] * lat[0] + to_foot[1] * lat[1] > 0 else -1.0
    px = center[0] - WALL["ahead_m"] * u[0] + sgn * WALL["lateral_m"] * lat[0]
    py = center[1] - WALL["ahead_m"] * u[1] + sgn * WALL["lateral_m"] * lat[1]
    return {"idx": WALL["idx"], "x": round(px, 4), "y": round(py, 4), "z": WALL["z"],
            "yaw": round(math.atan2(lat[1], lat[0]), 6), "tilt": WALL["tilt"], "size": list(WALL["size"]),
            "lateral_sign": sgn}


def approach_cmds(center, u, dists=DISTS, turn=TURN_DEG, window=WINDOW_S):
    """Durus komutlari ve kayit bolumleri. ('capture', durus_mesafesi, bolum) etiketli komut indeksleri."""
    cmds, tags = [], []
    for k, d in enumerate(dists):
        cmds.append(("goto", round(center[0] - d * u[0], 3), round(center[1] - d * u[1], 3)))
        tags.append(None)
        cmds.append(("turn", turn if k % 2 == 0 else -turn))
        tags.append(None)
        cmds.append(("face", center[0], center[1]))
        tags.append(("turn_to_target", d))
        cmds.append(("wait", window))
        tags.append(("observation_window", d))
    return cmds, tags


def load_layout(path):
    return json.loads(Path(path).read_text())


def find_corridors(world, used_xy, hmap, res=0.1, lim=15.0, rng=(-13, 13), max_d=8.0):
    """Bos koridor adaylari (x, y, aci): kazazede cevresi 1.4 m ve robot yolu (0.6 m yaricap) yukseklik haritasinda
    0.06 m'nin altinda; onceki kazazede / sicak nesne konumlarina >= 3 m."""
    n = hmap.shape[0]
    occ = np.nan_to_num(hmap, nan=0.0) > 0.06

    def free(x, y, r):
        ix, iy = int((x + lim) / res), int((y + lim) / res)
        k = int(r / res) + 1
        if ix - k < 0 or iy - k < 0 or ix + k >= n or iy + k >= n:
            return False
        win = occ[iy - k:iy + k + 1, ix - k:ix + k + 1]
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
        return not (win & (np.hypot(xx, yy) * res <= r)).any()

    out = []
    for x in np.arange(rng[0], rng[1] + 0.01, 0.5):
        for y in np.arange(rng[0], rng[1] + 0.01, 0.5):
            if not free(x, y, 1.4) or min([math.hypot(x - a, y - b) for a, b in used_xy] + [99]) < 3.0:
                continue
            for ang in range(0, 360, 15):
                u = (math.cos(math.radians(ang)), math.sin(math.radians(ang)))
                if all(free(x - d * u[0], y - d * u[1], 0.6) for d in np.arange(1.4, max_d + 0.81, 0.2)):
                    out.append((round(float(x), 2), round(float(y), 2), ang))
    return out, free
