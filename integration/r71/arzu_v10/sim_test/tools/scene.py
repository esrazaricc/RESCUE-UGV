"""Sahne yönetimi: insan modelleri, örtücü enkaz levhaları, ışık.

Dünya dosyası DEĞİŞTİRİLMEZ; mevcut kazazedeler (victim_01..03) yerinden oynatılmaz. Ek insanlar ve örtücüler
simülasyon çalışırken bir kez eklenir (havuz), kullanılmadıklarında görüş alanı dışındaki park noktasında bekler,
çekim için set_pose ile taşınır. Sensörlü model eklenip silinmez (gz-sim render motoru çöküyor); bunlar sensörsüz.
"""
import math
import subprocess
from pathlib import Path

from humans import BASE, POSES, VARIANTS, geom, variant_obj
from paths import RESCUE_UGV_REPO, WORLD, gz_service, rpy_to_quat

HUMAN_TEMP_K = 308.0                     # dünyadaki kazazedelerle aynı yüzey sıcaklığı
PARK = (60.0, 60.0, -5.0)                # hava kamerası (34.6 m) ve yer kamerası görüşü dışında

# Ekipte bulunan dokulu insan modelleri + kıyafet varyantları (humans.py). z_off: dünyadaki kazazedelerle aynı
# yerleşim (marcus dünyada mesh tabanı +0.10 m'de). Geometri (oturma yüksekliği, gövde kutusu) pozdan hesaplanır.
_Z_OFF = {"marcus": 0.10, "carlos": 0.0, "sitting": 0.0}
HUMANS = {}
for _b, _info in BASE.items():
    for _c in [""] + VARIANTS.get(_b, []):
        _k = f"{_b}_{_c}" if _c else _b
        HUMANS[_k] = {"mesh": variant_obj(_k), "base": _b, "roll": _info["roll"], "z_off": _Z_OFF[_b],
                      "pose_kind": _info["pose_kind"], "clothing": _c or "orijinal"}


def pose_geom(kind, pose):
    return geom(HUMANS[kind]["base"], POSES.get(pose, 0.0))


OCCLUDER_TEXTURE = RESCUE_UGV_REPO / "sevde_delivery/assets/processed_models/A2_rubble_chunks/separate_parts/A2_texture.png"


def human_sdf(name, kind, temperature_k=HUMAN_TEMP_K):
    h = HUMANS[kind]
    thermal = ("" if temperature_k is None else
               f'<plugin filename="gz-sim-thermal-system" name="gz::sim::systems::Thermal">'
               f'<temperature>{temperature_k}</temperature></plugin>')
    return (f'<sdf version="1.9"><model name="{name}"><static>true</static><link name="body">'
            f'<visual name="v"><geometry><mesh><uri>file://{h["mesh"]}</uri></mesh></geometry>{thermal}</visual>'
            f'</link></model></sdf>')


def occluder_sdf(name, sx, sy, sz):
    """Beton görünümlü enkaz levhası (dünyadaki A2 enkazının dokusu). Termal eklentisi yok -> ortam sıcaklığı."""
    return (f'<sdf version="1.9"><model name="{name}"><static>true</static><link name="l"><visual name="v">'
            f'<geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'
            f'<material><diffuse>0.75 0.75 0.78 1</diffuse><pbr><metal><albedo_map>{OCCLUDER_TEXTURE}</albedo_map>'
            f'<roughness>0.9</roughness><metalness>0</metalness></metal></pbr></material>'
            f'</visual></link></model></sdf>')


def decoy_sdf(name, temperature_k, sx=0.6, sy=0.6, sz=0.5):
    """Sıcak fakat insan olmayan cisim (ör. sıcak makine parçası). Sıcaklığı insan bandının (298-312 K) ÜSTÜNDE:
    termal aday üretebilir ama insan etiketi almaz. Hava RGB doğrulamasının reddetmesi beklenir."""
    return (f'<sdf version="1.9"><model name="{name}"><static>true</static><link name="l"><visual name="v">'
            f'<geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'
            f'<material><diffuse>0.25 0.22 0.2 1</diffuse><ambient>0.25 0.22 0.2 1</ambient></material>'
            f'<plugin filename="gz-sim-thermal-system" name="gz::sim::systems::Thermal">'
            f'<temperature>{temperature_k}</temperature></plugin></visual></link></model></sdf>')


# İnsana benzeyen CANSIZ nesneler (termal eklentisi yok -> ortam sıcaklığı, insan etiketi almaz). Hepsi +y yönünde
# uzanır, zemine yatık. Parçalar: (geometri, x, y, z, roll, pitch, renk)
def _cyl(r, l):
    return f"<cylinder><radius>{r}</radius><length>{l}</length></cylinder>"


def _mannequin(skin, cloth):
    return [(_cyl(0.15, 0.6), 0, 0.95, 0.15, math.pi / 2, 0, cloth), ("<sphere><radius>0.11</radius></sphere>", 0,
            1.40, 0.11, 0, 0, skin), (_cyl(0.07, 0.8), -0.1, 0.32, 0.07, math.pi / 2, 0, cloth),
            (_cyl(0.07, 0.8), 0.1, 0.32, 0.07, math.pi / 2, 0, cloth), (_cyl(0.05, 0.6), -0.26, 0.95, 0.05,
            math.pi / 2, 0, skin), (_cyl(0.05, 0.6), 0.26, 0.95, 0.05, math.pi / 2, 0, skin)]


def _box(x, y, z):
    return f"<box><size>{x} {y} {z}</size></box>"


def _debris_human_a():
    """İnsan biçimli enkaz parçası A: beton dokulu kutulardan gövde, baş, kollar, bacaklar (yatık)."""
    T = "TEX"
    return [(_box(0.36, 0.62, 0.22), 0, 0.95, 0.11, 0, 0, T), (_box(0.2, 0.22, 0.2), 0, 1.42, 0.10, 0, 0, T),
            (_box(0.13, 0.78, 0.13), -0.1, 0.30, 0.065, 0, 0, T), (_box(0.13, 0.78, 0.13), 0.12, 0.30, 0.065, 0, 0.1, T),
            (_box(0.1, 0.58, 0.1), -0.27, 0.95, 0.05, 0, 0, T), (_box(0.1, 0.58, 0.1), 0.27, 0.92, 0.05, 0, 0, T)]


def _debris_human_b():
    """İnsan biçimli enkaz parçası B (yalnız yeni test): beton dokulu silindir gövde, küre baş, tek kol (kırık)."""
    T = "TEX"
    return [(_cyl(0.17, 0.7), 0, 0.9, 0.17, math.pi / 2, 0, T), ("<sphere><radius>0.13</radius></sphere>", 0.02,
            1.42, 0.13, 0, 0, T), (_cyl(0.08, 0.85), -0.09, 0.2, 0.08, math.pi / 2, 0, T),
            (_cyl(0.08, 0.6), 0.1, 0.35, 0.08, math.pi / 2, 0.15, T), (_cyl(0.06, 0.5), 0.3, 1.0, 0.06, math.pi / 2, 0, T)]


LIKE_OBJECTS = {   # ad: (parçalar, bölümler)  — V4: rulo halı, ten manken, insan biçimli enkaz eğitimde de var
    "kukla_gri": (_mannequin((0.55, 0.55, 0.55), (0.5, 0.5, 0.52)), ("train", "val", "test")),
    "kukla_ten": (_mannequin((0.85, 0.66, 0.52), (0.2, 0.25, 0.45)), ("train", "val", "test")),
    "cuval": ([("<capsule><radius>0.22</radius><length>0.9</length></capsule>", 0, 0.75, 0.22, math.pi / 2, 0,
                (0.68, 0.58, 0.42))], ("train", "val", "test")),
    "kutuk": ([(_cyl(0.15, 1.7), 0, 0.85, 0.15, math.pi / 2, 0, (0.36, 0.25, 0.15))], ("train", "val", "test")),
    "rulo_hali": ([(_cyl(0.18, 1.8), 0, 0.9, 0.18, math.pi / 2, 0, (0.55, 0.18, 0.15))], ("train", "val", "test")),
    "enkaz_insan_A": (_debris_human_a(), ("train", "val", "test")),
    # yalnız YENİ testte (eğitimde görülmeyen biçim/renk varyantları)
    "rulo_hali_mavi": ([(_cyl(0.22, 1.5), 0, 0.75, 0.22, math.pi / 2, 0, (0.2, 0.28, 0.5))], ("test",)),
    "kukla_koyu": (_mannequin((0.45, 0.3, 0.22), (0.6, 0.12, 0.1)), ("test",)),
    "enkaz_insan_B": (_debris_human_b(), ("test",)),
}
# V4 sıcak cansız nesneler (güneşte ısınmış): insan bandının (298-312 K) ÜSTÜNDE -> insan etiketi almaz
HOT_LIKES = {"kukla_ten_sicak": ("kukla_ten", 318.0), "rulo_hali_sicak": ("rulo_hali", 321.0),
             "enkaz_insan_A_sicak": ("enkaz_insan_A", 324.0)}
for _k, (_b, _t) in HOT_LIKES.items():
    LIKE_OBJECTS[_k] = (LIKE_OBJECTS[_b][0], ("train", "val", "test"), _t)


# V4 (Esra 13.12.2026 listesi): insan sicakligina YAKIN cansiz sicak nesneler. Hepsi insan bandinin (300-318 K) ICINDE:
# termal esik bunlari ayiramaz; ayrim RGB + geometri ile yapilmalidir. Parcalar +y yonunde, zeminde.
_GREY, _WHITE, _BROWN, _BLUE = (0.45, 0.45, 0.48), (0.9, 0.9, 0.88), (0.42, 0.28, 0.16), (0.2, 0.35, 0.6)
HUMAN_TEMP_OBJECTS = {
    "boru_sicak": ([(_cyl(0.06, 1.6), 0, 0.8, 0.06, math.pi / 2, 0, _GREY)], 313.0, "sicak metal boru"),
    "motor_sicak": ([(_box(0.45, 0.7, 0.45), 0, 0.35, 0.225, 0, 0, (0.25, 0.27, 0.3)),
                     (_cyl(0.17, 0.45), 0, 0.35, 0.62, math.pi / 2, 0, (0.3, 0.32, 0.35))], 315.0, "motor / makine"),
    "radyator_sicak": ([(_box(0.08, 0.9, 0.55), 0, 0.45, 0.40, 0, 0, _WHITE),
                        (_box(0.2, 0.05, 0.12), 0, 0.05, 0.06, 0, 0, _WHITE),
                        (_box(0.2, 0.05, 0.12), 0, 0.85, 0.06, 0, 0, _WHITE)], 311.0, "isitici / radyator"),
    "su_kabi_sicak": ([(_cyl(0.15, 0.34), 0, 0.15, 0.17, 0, 0, _BLUE)], 316.0, "sicak su kabi"),
    "kukla_ten_308": (None, 308.0, "insan boyutunda sicak cansiz nesne (ten renkli manken, insanla ayni sicaklik)"),
    "hayvan_kopek": ([(_box(0.22, 0.62, 0.24), 0, 0.31, 0.42, 0, 0, _BROWN),
                      ("<sphere><radius>0.11</radius></sphere>", 0, 0.70, 0.52, 0, 0, _BROWN),
                      (_cyl(0.04, 0.32), -0.07, 0.08, 0.16, 0, 0, _BROWN), (_cyl(0.04, 0.32), 0.07, 0.08, 0.16, 0, 0, _BROWN),
                      (_cyl(0.04, 0.32), -0.07, 0.54, 0.16, 0, 0, _BROWN), (_cyl(0.04, 0.32), 0.07, 0.54, 0.16, 0, 0, _BROWN),
                      (_cyl(0.025, 0.3), 0, -0.1, 0.5, 0.6, 0, _BROWN)], 311.5,
                     "hayvan (kopek; ilkel geometrik yaklasim, mesh yok)"),
    "beton_gunes": ([(_box(1.3, 2.4, 0.12), 0, 1.2, 0.06, 0, 0, "TEX")], 310.0, "gunes altinda isinmis beton plaka"),
    "tas_gunes": ([(_box(0.55, 0.7, 0.4), 0, 0.35, 0.2, 0, 0.15, "TEX")], 309.0, "gunes altinda isinmis tas"),
}
HUMAN_TEMP_OBJECTS["kukla_ten_308"] = (LIKE_OBJECTS["kukla_ten"][0],) + HUMAN_TEMP_OBJECTS["kukla_ten_308"][1:]
for _k, (_parts, _t, _d) in HUMAN_TEMP_OBJECTS.items():
    LIKE_OBJECTS[_k] = (_parts, ("test",), _t)


def like_sdf(name, kind):
    vis = ""
    temp = LIKE_OBJECTS[kind][2] if len(LIKE_OBJECTS[kind]) > 2 else None
    th = (f'<plugin filename="gz-sim-thermal-system" name="gz::sim::systems::Thermal"><temperature>{temp}'
          f'</temperature></plugin>') if temp else ""
    for i, (g, x, y, z, r, p, c) in enumerate(LIKE_OBJECTS[kind][0]):
        if c == "TEX":
            mat = (f'<material><diffuse>0.75 0.75 0.78 1</diffuse><pbr><metal><albedo_map>{OCCLUDER_TEXTURE}'
                   f'</albedo_map><roughness>0.9</roughness><metalness>0</metalness></metal></pbr></material>')
        else:
            col = " ".join(map(str, c)) + " 1"
            mat = f'<material><diffuse>{col}</diffuse><ambient>{col}</ambient></material>'
        vis += (f'<visual name="v{i}"><pose>{x} {y} {z} {r} {p} 0</pose><geometry>{g}</geometry>{mat}{th}</visual>')
    return f'<sdf version="1.9"><model name="{name}"><static>true</static><link name="l">{vis}</link></model></sdf>'


def _create(sdf, x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    qx, qy, qz, qw = rpy_to_quat(roll, pitch, yaw)
    sdf = " ".join(sdf.split())
    esc = sdf.replace("\\", "\\\\").replace('"', '\\"')
    req = (f'sdf: "{esc}" allow_renaming: false pose {{ position {{ x: {x} y: {y} z: {z} }} '
           f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }} }}')
    ok, out = gz_service(f"/world/{WORLD}/create", "gz.msgs.EntityFactory", "gz.msgs.Boolean", req, 90000)
    if not ok and "timed out" in out:            # büyük mesh yükü yanıtı geciktirebilir: varlığı ayrıca doğrula
        import re
        name = re.search(r'<model name="([^"]+)"', sdf).group(1)
        for _ in range(30):
            if name in existing_models().split():
                return True, "olusturuldu (yanit gecikti)"
            import time
            time.sleep(2)
    return ok, out


def set_pose(name, x, y, z, roll=0.0, pitch=0.0, yaw=0.0):
    qx, qy, qz, qw = rpy_to_quat(roll, pitch, yaw)
    req = (f'name: "{name}" position {{ x: {x} y: {y} z: {z} }} '
           f'orientation {{ x: {qx} y: {qy} z: {qz} w: {qw} }}')
    return gz_service(f"/world/{WORLD}/set_pose", "gz.msgs.Pose", "gz.msgs.Boolean", req)[0]


def existing_models():
    return subprocess.run(["gz", "model", "--list"], capture_output=True, text=True, timeout=30).stdout


class Scene:
    """Havuz: insanlar (tür başına sayı), eğik örtücü levhalar, gömme blokları (gövdenin çoğunu gömer), gölge panelleri,
    sıcak tuzaklar, insana benzeyen cansız nesneler. Kullanılmayanlar PARK noktasında bekler."""

    OCC_SIZES = [(1.2, 0.6, 0.12), (0.9, 0.5, 0.15), (1.0, 0.8, 0.10), (0.7, 0.4, 0.25), (1.4, 0.35, 0.18),
                 (0.6, 0.6, 0.30)]
    # gömme blokları (uzunluk gövde ekseni boyunca, genişlik, yükseklik): yalnız baş/bacak/kol tarafı dışarıda kalır
    BLOCK_SIZES = [(1.35, 1.0, 0.55), (1.35, 1.0, 0.55), (1.7, 0.7, 0.5), (0.9, 1.0, 0.6)]
    SHADE_SIZE = (2.4, 0.15, 2.2)          # dikey duvar parçası: gövdeye gölge düşürür
    DECOYS = [(0.6, 0.6, 0.5, 318.0), (1.0, 0.5, 0.35, 322.0), (0.5, 0.5, 0.8, 326.0)]

    def __init__(self, counts, n_occ=4, n_block=4, n_shade=2, n_decoy=3, like_kinds=()):
        have = existing_models().split()
        self.humans, self.occ, self.blocks, self.shades, self.decoys, self.likes = {}, [], [], [], [], {}

        def mk(n, sdf, roll=0.0):
            if n not in have:
                ok, out = _create(sdf, *PARK, roll=roll)
                if not ok:
                    raise RuntimeError(f"SPAWN_FAILED {n}: {out}")

        for i in range(n_decoy):
            n = f"x_decoy_{i}"
            sx, sy, sz, t = self.DECOYS[i % len(self.DECOYS)]
            mk(n, decoy_sdf(n, t, sx, sy, sz))
            self.decoys.append((n, (sx, sy, sz), t))
        for k, cnt in counts.items():
            for i in range(cnt):
                n = f"x_{k}_{i}"
                mk(n, human_sdf(n, k), HUMANS[k]["roll"])
                self.humans.setdefault(k, []).append(n)
        for i in range(n_occ):
            n = f"x_occ_{i}"
            sz_ = self.OCC_SIZES[i % len(self.OCC_SIZES)]
            mk(n, occluder_sdf(n, *sz_))
            self.occ.append((n, sz_))
        for i in range(n_block):
            n = f"x_blk_{i}"
            sz_ = self.BLOCK_SIZES[i % len(self.BLOCK_SIZES)]
            mk(n, occluder_sdf(n, *sz_))
            self.blocks.append((n, sz_))
        for i in range(n_shade):
            n = f"x_shade_{i}"
            mk(n, occluder_sdf(n, *self.SHADE_SIZE))
            self.shades.append((n, self.SHADE_SIZE))
        for k in like_kinds:
            n = f"x_like_{k}"
            mk(n, like_sdf(n, k))
            self.likes[k] = n
        self.active = set()

    def clear(self, keep=()):
        for n in list(self.active):
            if n not in keep:
                set_pose(n, *PARK)
                self.active.discard(n)

    def _put(self, n, *pose, **kw):
        import time
        for k in range(4):
            if set_pose(n, *pose, **kw):
                break
            time.sleep(1.0 + k)
        else:
            raise RuntimeError(f"SET_POSE_FAILED {n}")
        self.active.add(n)
        return n

    def put_decoy(self, idx, x, y, yaw):
        n, size, t = self.decoys[idx]
        self._put(n, x, y, size[2] / 2, yaw=yaw)
        return n, size, t

    def put_human(self, kind, idx, x, y, yaw, pose="sirtustu"):
        h = HUMANS[kind]
        g = pose_geom(kind, pose)
        return self._put(self.humans[kind][idx], x, y, g["z0"] + h["z_off"], roll=h["roll"],
                         pitch=POSES.get(pose, 0.0), yaw=yaw)

    def put_occluder(self, idx, x, y, z, yaw, tilt=0.0):
        n, size = self.occ[idx]
        self._put(n, x, y, z, roll=tilt, yaw=yaw)
        return n, size

    def put_block(self, idx, x, y, yaw):
        n, size = self.blocks[idx]
        self._put(n, x, y, size[2] / 2 - 0.02, yaw=yaw)
        return n, size

    def put_shade(self, idx, x, y, yaw):
        n, size = self.shades[idx]
        self._put(n, x, y, size[2] / 2, yaw=yaw)
        return n, size

    def put_like(self, kind, x, y, yaw):
        return self._put(self.likes[kind], x, y, 0.0, yaw=yaw)


def body_frame(kind, x, y, yaw, pose="sirtustu"):
    """Gövde ekseni (baş ucuna doğru birim vektör), yanal birim vektör, eksen boyu, eksen başlangıcı (ayak ucu)."""
    xmin, xmax, ymin, ymax = pose_geom(kind, pose)["extent"]
    he = pose_geom(kind, pose)["head_end"]
    lx = (xmin + xmax) / 2
    c, s_ = math.cos(yaw), math.sin(yaw)
    p_lo = (x + lx * c - ymin * s_, y + lx * s_ + ymin * c)
    p_hi = (x + lx * c - ymax * s_, y + lx * s_ + ymax * c)
    foot, head = (p_lo, p_hi) if he > 0 else (p_hi, p_lo)
    L = math.hypot(head[0] - foot[0], head[1] - foot[1])
    ax = ((head[0] - foot[0]) / L, (head[1] - foot[1]) / L)
    return {"foot": foot, "head": head, "axis": ax, "lat": (-ax[1], ax[0]), "length": L,
            "width": xmax - xmin}


def body_points(kind, x, y, yaw, n=9, pose="sirtustu"):
    """Gövde ekseni boyunca (ayaktan başa) n dünya xy noktası (yerleşim/örtme hesabı)."""
    f = body_frame(kind, x, y, yaw, pose)
    return [(f["foot"][0] + t * f["length"] * f["axis"][0], f["foot"][1] + t * f["length"] * f["axis"][1])
            for t in [i / (n - 1) for i in range(n)]]


def set_light(level):
    """Güneş ışığı. level 1.0 = dünyadaki değer (diffuse 0.9, intensity 1). Ortam ışığı (scene ambient 0.8)
    çalışma anında değiştirilemiyor; düşük ışık yalnız güneş üzerinden uygulanır (ölçülen parlaklık raporlanır)."""
    d = round(0.9 * level, 4)
    s = round(0.2 * level, 4)
    req = (f'name: "sun" type: DIRECTIONAL diffuse {{ r: {d} g: {d} b: {d} a: 1 }} '
           f'specular {{ r: {s} g: {s} b: {s} a: 1 }} intensity: {max(level, 0.0)} cast_shadows: true '
           f'direction {{ x: -0.5 y: -0.5 z: -1 }}')       # dünyadaki güneş yönü
    return gz_service(f"/world/{WORLD}/light_config", "gz.msgs.Light", "gz.msgs.Boolean", req)[0]
