#!/usr/bin/env python3
"""İnsan modelleri: kıyafet varyantları ve yatış pozisyonu geometrisi.

Kıyafet varyantı: modelin YALNIZ kıyafet dokusu (marcus: male_casualsuit01 -> texture_05.png;
sitting: üst 76cfd1a98b895e41.png + alt female_casualsuit02_diffuse.png) yeniden renklendirilir (HSV; doku deseni/parlaklık korunur). Mesh, ten,
saç, yüz dokuları aynıdır. Varyant klasörü: sim/human_variants/<tür>/ (mesh, mtl ve dokular KOPYA: Gazebo sembolik bağın gerçek yolunu
çözüp orijinal dokuları yüklüyor).
  kirmizi : kırmızı mont                         -> train/val/test
  yesil   : yeşil kıyafet                        -> yalnız train/val
  toz     : toz kaplı gri (beton tonuna yakın, DÜŞÜK KONTRAST) -> YALNIZ test (eğitimde görülmeyen kıyafet)

Yatış pozisyonu (yatan modeller): gövde ekseni etrafında dönüş = gz pozundaki pitch (R = Rz(yaw) Ry(pitch) Rx(roll)).
  sirtustu 0, yuzustu pi, yan_sol +pi/2, yan_sag -pi/2.  Zemine oturma yüksekliği ve gövde ekseni mesh köşelerinden
  hesaplanır (geom()); baş ucu saç malzemesinin köşelerinden bulunur.

  python humans.py   -> varyantları üretir, sim/human_geom.json yazar
"""
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from paths import PAZARTESI, RESCUE_UGV_REPO, ROOT

BASE = {
    "marcus": {"obj": RESCUE_UGV_REPO / "sevde_delivery/models/victim/marcus_victim.obj", "roll": math.pi / 2,
               "suit": ["texture_05.png"], "hair": "lie_marcus_hair", "pose_kind": "yatan"},
    "carlos": {"obj": PAZARTESI / "sevde_scenario_a/Rescue_UGV_Scenario_A/models/carlos/mesh/carlos_victim.obj",
               "roll": 0.0, "suit": ["male_casualsuit03_baseColorTexture.png"], "hair": "lie_carlos_hair",
               "pose_kind": "yatan"},
    "sitting": {"obj": PAZARTESI / ("sevde_gazebo_sahra_esra/Rescue_UGV_Gazebo/assets/processed_models/victims/"
                                    "sitting_person/victim_sitting.obj"),
                "roll": 0.0, "suit": ["female_casualsuit02_diffuse.png", "76cfd1a98b895e41.png"], "hair": "Jamie_|_anatomical_body.short03",
                "pose_kind": "oturan"},
}
CLOTHING = {"kirmizi": {"hue_deg": 0, "sat": 0.75}, "yesil": {"hue_deg": 115, "sat": 0.55},
            "toz": {"gray": True}, "tozlu_tam": {"dust_all": True}}
# V4: tozlu_tam = ten, saç ve kıyafet dahil tüm vücut toz kaplı (göz/diş hariç tüm dokular toz rengine karıştırılır)
VARIANT_BASES = ("marcus", "sitting", "carlos")
VARIANTS = {"marcus": ["kirmizi", "yesil", "toz"], "sitting": ["kirmizi", "yesil", "toz"], "carlos": ["toz"]}
DUST_BGR = np.array([140, 146, 150], np.float32)
POSES = {"sirtustu": 0.0, "yuzustu": math.pi, "yan_sol": math.pi / 2, "yan_sag": -math.pi / 2}
VDIR = ROOT / "sim/human_variants"


def recolor(src, dst, spec):
    import cv2
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    bgr = img[:, :, :3]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    if spec.get("dust_all"):
        out = (bgr.astype(np.float32) * 0.38 + DUST_BGR * 0.62).clip(0, 255).astype(np.uint8)
        if img.shape[2] == 4:
            out = np.dstack([out, img[:, :, 3]])
        cv2.imwrite(str(dst), out)
        return
    if spec.get("gray"):
        v = hsv[:, :, 2]
        v = 150 + (v - v.mean()) * 0.35                     # beton tonu (~0.59), düşük kontrastlı desen
        hsv[:, :, 1] = hsv[:, :, 1] * 0.08
        hsv[:, :, 0] = 15
        hsv[:, :, 2] = np.clip(v, 0, 255)
    else:
        hsv[:, :, 0] = spec["hue_deg"] / 2
        hsv[:, :, 1] = np.clip(np.maximum(hsv[:, :, 1], 255 * spec["sat"]), 0, 255)
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if img.shape[2] == 4:
        out = np.dstack([out, img[:, :, 3]])
    cv2.imwrite(str(dst), out)


def make_variants():
    made = {}
    for b in VARIANT_BASES:
        info = BASE[b]
        src_dir = info["obj"].parent
        for c in VARIANTS[b]:
            spec = CLOTHING[c]
            d = VDIR / f"{b}_{c}"
            (d / "textures").mkdir(parents=True, exist_ok=True)
            import shutil
            # Gazebo mesh/malzeme/dokuları ada göre önbelleğe alır: OBJ, MTL, malzeme ve doku adları varyanta özgü
            kind = f"{b}_{c}"
            obj_txt = info["obj"].read_text(encoding="utf-8", errors="ignore")
            mtl_txt = (src_dir / info["obj"].with_suffix(".mtl").name).read_text(encoding="utf-8", errors="ignore")
            mats = sorted({l.split(maxsplit=1)[1].strip() for l in mtl_txt.splitlines() if l.startswith("newmtl")})
            obj_lines = []
            for l in obj_txt.splitlines():
                if l.startswith("mtllib"):
                    l = f"mtllib {kind}.mtl"
                elif l.startswith("usemtl"):
                    l = f"usemtl {kind}__{l.split(maxsplit=1)[1].strip()}"
                obj_lines.append(l)
            (d / f"{kind}.obj").write_text("\n".join(obj_lines) + "\n", encoding="utf-8")
            new_mtl = []
            for l in mtl_txt.splitlines():
                if l.startswith("newmtl"):
                    l = f"newmtl {kind}__{l.split(maxsplit=1)[1].strip()}"
                elif l.strip().startswith("map_Kd"):
                    tex = l.split()[-1]
                    l = f"map_Kd textures/{kind}__{Path(tex).name}"
                new_mtl.append(l)
            (d / f"{kind}.mtl").write_text("\n".join(new_mtl) + "\n", encoding="utf-8")
            for f in (src_dir / "textures").iterdir():
                t = d / "textures" / f"{kind}__{f.name}"
                low = f.name.lower()
                if f.name in info["suit"] or (spec.get("dust_all") and not any(k in low for k in ("eye", "teeth", "high-poly", "texture_03", "texture_07"))):
                    recolor(f, t, spec)
                else:
                    shutil.copy2(f, t)
            made[f"{b}_{c}"] = str(d.relative_to(ROOT))
    return made


def variant_obj(kind):
    b, _, c = kind.partition("_")
    return BASE[b]["obj"] if not c else VDIR / kind / f"{kind}.obj"


def _rot(roll, pitch):
    cr, sr, cp, sp = math.cos(roll), math.sin(roll), math.cos(pitch), math.sin(pitch)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    return ry @ rx


@lru_cache(None)
def _verts(base):
    v, head = [], set()
    cur = None
    for line in open(BASE[base]["obj"], encoding="utf-8", errors="ignore"):
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("usemtl"):
            cur = line.split(maxsplit=1)[1].strip()
        elif line.startswith("f ") and cur == BASE[base]["hair"]:
            for t in line.split()[1:]:
                i = int(t.split("/")[0])
                head.add(i - 1 if i > 0 else len(v) + i)
    v = np.array(v)
    return v, v[sorted(head)] if head else v[:0]


@lru_cache(None)
def geom(base, pitch=0.0):
    """Pozdaki (yaw=0) geometri: z0 (zemine oturma), gövde kutusu xy, baş ucu (+1: ymax ucu)."""
    v, hv = _verts(base)
    r = _rot(BASE[base]["roll"], pitch)
    w = v @ r.T
    z0 = -float(w[:, 2].min())
    ext = (float(w[:, 0].min()), float(w[:, 0].max()), float(w[:, 1].min()), float(w[:, 1].max()))
    hy = float((hv @ r.T)[:, 1].mean()) if len(hv) else ext[3]
    return {"z0": round(z0, 4), "extent": [round(x, 4) for x in ext], "height": round(float(w[:, 2].max()) + z0, 3),
            "head_end": 1 if hy > (ext[2] + ext[3]) / 2 else -1}


if __name__ == "__main__":
    print(make_variants())
    out = {}
    for b, info in BASE.items():
        poses = POSES if info["pose_kind"] == "yatan" else {"oturan": 0.0}
        out[b] = {p: geom(b, a) for p, a in poses.items()}
        print(b, json.dumps(out[b]))
    (ROOT / "sim/human_geom.json").write_text(json.dumps(out, indent=1))
