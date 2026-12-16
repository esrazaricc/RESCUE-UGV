#!/usr/bin/env python3
"""Eğitimde kullanılmamış enkaz dünyaları (YALNIZ TEST).

Sensör kabuğu Sevde'nin güncel dünyasından alınır (zemin, ışık/sahne ayarı, sensörlü robot, 30 m hava kamerası,
görev sınır duvarları); bu dünyanın TÜM enkazı (A1/A2/B1) ve 3 kazazedesi çıkarılır, yerine başka bir ekip
dünyasının enkaz düzeni konur. Hedef dünyanın kendi robotu/zemini/kazazedesi alınmaz (insanlar toplayıcı tarafından
test türleriyle yerleştirilir).

  dunyaB_esra_v6   : RESCUE-UGV worlds/rescue_disaster_world_v6.sdf  -> FARKLI enkaz varlıkları
                     (irregular_rubble.dae, kutu duvarlar, yıkık bina, çökmüş cephe, kirişler)
  dunyaC_senaryoA  : Sevde Senaryo A (rescue_demo_A.sdf) -> aynı A1/A2 varlık ailesi, FARKLI düzen
Çıktı: sim/worlds/gorulmemis_<ad>.sdf + sim/worlds/gorulmemis_dunyalar.json
"""
import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from paths import PAZARTESI, RESCUE_UGV_REPO, ROOT, WORLD_SDF

SOURCES = {
    "dunyaB_esra_v6": RESCUE_UGV_REPO / "worlds/rescue_disaster_world_v6.sdf",
    "dunyaC_senaryoA": PAZARTESI / "sevde_scenario_a/Rescue_UGV_Scenario_A/worlds/rescue_demo_A.sdf",
}
KEEP_FROM_SHELL = {"ground", "rescue_ugv", "aerial_recon", "mission_boundary_west", "mission_boundary_east",
                   "mission_boundary_south", "mission_boundary_north"}
SKIP_FROM_SOURCE = {"ground", "rescue_ugv", "ground_plane"}


def fix_uri(u, src):
    if u.startswith("file:///home/esra/rescue_ugv/"):
        return "file://" + str(RESCUE_UGV_REPO / u[len("file:///home/esra/rescue_ugv/"):])
    if u.startswith("../") or (not u.startswith(("file://", "model://", "http")) and not u.startswith("/")):
        return "file://" + str((src.parent / u).resolve())
    return u


def main():
    shell = ET.parse(WORLD_SDF)
    log = {}
    for tag, src in SOURCES.items():
        tree = copy.deepcopy(shell)
        w = tree.getroot().find("world")
        removed = []
        for m in list(w.findall("model")):
            if m.get("name") not in KEEP_FROM_SHELL:
                removed.append(m.get("name"))
                w.remove(m)
        sw = ET.parse(src).getroot().find("world")
        added = []
        for m in sw.findall("model"):
            n = m.get("name")
            if n in SKIP_FROM_SOURCE or "victim" in n.lower():
                continue
            m = copy.deepcopy(m)
            m.set("name", f"u_{n}")
            for u in m.iter("uri"):
                u.text = fix_uri(u.text.strip(), src)
                assert not u.text.startswith("file://") or Path(u.text[7:]).exists(), u.text
            w.append(m)
            added.append(n)
        out = ROOT / f"sim/worlds/gorulmemis_{tag}.sdf"
        tree.write(out, encoding="utf-8", xml_declaration=True)
        log[tag] = {"kaynak": str(src.relative_to(src.parents[3])) if len(src.parents) > 3 else src.name,
                    "kaynak_sha256": hashlib.sha256(src.read_bytes()).hexdigest(),
                    "kabuktan_cikarilan": removed, "eklenen_enkaz_modelleri": added,
                    "cikti": out.name, "cikti_sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
        print(tag, "eklenen", len(added), "cikarilan", len(removed))
    (ROOT / "sim/worlds/gorulmemis_dunyalar.json").write_text(json.dumps(log, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
