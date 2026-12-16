#!/usr/bin/env python3
"""Düşük ışık için dünya kopyaları. YALNIZ ışık değerleri değişir (sahne ortam ışığı, arka plan, güneş);
geometri, kazazedeler, sensörler ve fizik birebir aynıdır. Ortam ışığı çalışma anında değiştirilemediği için kopya gerekir.
Üretilen dosyalar: sim/worlds/<ad>_los.sdf, <ad>_karanlik.sdf ve degisiklikler.json (her değişikliğin kaydı).
"""
import hashlib
import json
import xml.etree.ElementTree as ET

from paths import ROOT, WORLD_SDF

LEVELS = {
    # ad: (ortam, arka plan, güneş diffuse, güneş specular, güneş intensity)
    "los": (0.30, 0.30, 0.35, 0.08, 0.5),
    "karanlik": (0.10, 0.06, 0.12, 0.03, 0.2),
}


def main():
    src = WORLD_SDF.read_text()
    log = {"kaynak": WORLD_SDF.name, "kaynak_sha256": hashlib.sha256(src.encode()).hexdigest(), "seviyeler": {}}
    for name, (amb, bg, dif, spec, inten) in LEVELS.items():
        tree = ET.ElementTree(ET.fromstring(src))
        w = tree.getroot().find("world")
        sc = w.find("scene")
        sc.find("ambient").text = f"{amb} {amb} {amb} 1"
        sc.find("background").text = f"{bg} {bg} {bg} 1"
        sun = w.find("light[@name='sun']")
        sun.find("diffuse").text = f"{dif} {dif} {dif} 1"
        sun.find("specular").text = f"{spec} {spec} {spec} 1"
        sun.find("intensity").text = str(inten)
        out = WORLD_SDF.with_name(WORLD_SDF.stem + f"_{name}.sdf")
        tree.write(out, encoding="unicode", xml_declaration=False)
        log["seviyeler"][name] = {"dosya": out.name, "scene_ambient": amb, "scene_background": bg,
                                  "sun_diffuse": dif, "sun_specular": spec, "sun_intensity": inten}
    log["degismeyen"] = "modeller, kazazedeler, sensörler, fizik, termal ayarlar"
    (ROOT / "sim/worlds/degisiklikler.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print(json.dumps(log, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
