#!/usr/bin/env python3
"""V9.1 test yardimcisi: Sahra view03 SDF'ini bu makinede yuklenir hale getirir.
1) /home/esra/rescue_ugv/sevde_delivery varlik yollari -> yerel RESCUE-UGV_esra/sevde_delivery (SDF_ASSET_URIS.txt:
   MAY_REQUIRE_PATH_REMAP).
2) Esra'nin kosu klasorunde uretilmis enkaz parcalari (/home/esra/rescue_view/...) yerelde yok: o modeller cikarilir.
   Haritada engel olarak kalirlar (Nav2 onlardan kacinir; robot icin guvenli taraf).
  python3 sdf_local.py GIRDI.sdf CIKTI.sdf ROOT
"""
import re
import sys

src, dst, root = sys.argv[1:4]
s = open(src).read()
s = s.replace("file:///home/esra/rescue_ugv/sevde_delivery", f"file://{root}/RESCUE-UGV_esra/sevde_delivery")
n = 0


def _drop(m):
    global n
    if "/home/esra/rescue_view/" in m.group(0):         # view03 enkaz modelleri (tek satirda birden cok model)
        n += 1
        return ""
    return m.group(0)


s2 = re.sub(r'(?s)<model name="[^"]*">(?:(?!<model ).)*?</model>', _drop, s)
open(dst, "w").write(s2)
print("cikarilan_model", n, "kalan_esra_uri", s2.count("/home/esra/"))
