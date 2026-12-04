import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path.home() / "rescue_ugv"
SOURCE = ROOT / "worlds/rescue_disaster_world_v2_materialfix.sdf"
OUTPUT = ROOT / "worlds/rescue_disaster_world_v3.sdf"

if not SOURCE.exists():
    raise SystemExit("HATA: V2 dunyasi bulunamadi.")

if OUTPUT.exists():
    raise SystemExit("HATA: V3 zaten mevcut. Dosya korunuyor.")

tree = ET.parse(SOURCE)
world = tree.getroot().find("world")

if world is None:
    raise SystemExit("HATA: World bulunamadi.")

world.set("name", "rescue_disaster_world_v3")

# Eski sivri duvar prototiplerini kaldir.
removed = 0

for model in list(world.findall("model")):
    if model.get("name", "").startswith("v2_broken_wall_"):
        world.remove(model)
        removed += 1

# Yeni cok parcalı cokmus bina.
building = ET.SubElement(
    world, "model", name="collapsed_building_A"
)

ET.SubElement(building, "static").text = "true"
ET.SubElement(building, "pose").text = "7.5 -6.0 0 0 0 0"

count = 0

def add_box(name, x, y, z, sx, sy, sz,
            roll=0, pitch=0, yaw=0,
            color=(0.52, 0.50, 0.47)):

    global count

    link = ET.SubElement(building, "link", name=name)

    ET.SubElement(link, "pose").text = (
        f"{x} {y} {z} {roll} {pitch} {yaw}"
    )

    for kind in ("visual", "collision"):
        part = ET.SubElement(link, kind, name=kind)

        geometry = ET.SubElement(part, "geometry")
        box = ET.SubElement(geometry, "box")
        ET.SubElement(box, "size").text = f"{sx} {sy} {sz}"

        if kind == "visual":
            material = ET.SubElement(part, "material")
            rgba = " ".join(str(v) for v in (*color, 1))

            ET.SubElement(material, "ambient").text = rgba
            ET.SubElement(material, "diffuse").text = rgba

    count += 1


# Hasarli kolonlar.
add_box("column_01", -2.0, -1.7, 1.40, .35, .35, 2.8)
add_box("column_02",  2.0, -1.7, 1.05, .35, .35, 2.1)
add_box("column_03", -2.0,  1.7, 1.50, .35, .35, 3.0)
add_box("column_04",  2.0,  1.7, 1.25, .35, .35, 2.5)

# Cokmus ve egilmis kat dosemeleri.
add_box("fallen_floor_01",
        -1.0, 0.0, 2.45, 2.6, 3.5, .30, pitch=.22)

add_box("fallen_floor_02",
        1.4, .2, 1.65, 2.3, 3.5, .30, pitch=-.55)

add_box("fallen_floor_03",
        0.0, -2.1, .70, 3.6, 1.5, .25, roll=.38)

# Beton kirislar.
add_box("beam_01", -2.0, 0, 2.65,
        .32, 3.4, .35, pitch=.15)

add_box("beam_02", 1.8, 0, 1.75,
        .32, 3.6, .35, pitch=-.35)

add_box("beam_03", 0, 1.7, 2.5,
        3.7, .32, .35, roll=.12)

# Duvar kalintilari.
add_box("broken_wall_01",
        -2.1, -.7, .95, .25, 1.6, 1.9)

add_box("broken_wall_02",
        -2.1, 1.15, .55, .25, .9, 1.1)

add_box("broken_wall_03",
        .8, 1.85, .55, 1.4, .25, 1.1)

add_box("broken_wall_04",
        -1.45, 1.85, .75, .8, .25, 1.5)

# Yere dusmus kolon.
add_box("fallen_column",
        1.0, -2.0, .32, 2.8, .35, .35, yaw=.55)

# Dagilmis beton parcalari.
debris = [
    (-1.5, -2.7, .25, .8, .6, .45, .2),
    (-.5, -2.5, .18, .5, .7, .30, -.4),
    (1.8, 2.4, .27, .8, .5, .5, .6),
    (-2.5, 2.4, .19, .6, .7, .35, -.3),
    (2.6, -.5, .20, .7, .5, .35, .4),
    (.6, 2.5, .15, .5, .6, .28, .7),
]

for i, (x, y, z, sx, sy, sz, yaw) in enumerate(debris, 1):
    add_box(
        f"rubble_{i:02d}",
        x, y, z, sx, sy, sz,
        yaw=yaw,
        color=(.42, .41, .39)
    )

ET.indent(tree, space="  ")
tree.write(OUTPUT, encoding="utf-8", xml_declaration=True)

# XML dogrulamasi.
ET.parse(OUTPUT)

print("\nRESCUE-UGV V3 HAZIR")
print("Yeni bina:", building.get("name"))
print("Bina parca sayisi:", count)
print("Kaldirilan sivri duvar:", removed)
print("Toplam dunya modeli:", len(world.findall("model")))
print("Dosya:", OUTPUT)
print("V1 ve V2 korundu.")
