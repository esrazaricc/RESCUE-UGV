import random
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path.home() / "rescue_ugv"
SOURCE = ROOT / "worlds/rescue_disaster_world_v4.sdf"
OUTPUT = ROOT / "worlds/rescue_disaster_world_v5.sdf"

TEXTURE = ROOT / "assets/textures/v4_cracked_concrete.png"
RUBBLE_TEXTURE = ROOT / "assets/textures/v4_rubble_concrete.png"

for path in (SOURCE, TEXTURE, RUBBLE_TEXTURE):
    if not path.is_file():
        raise SystemExit(f"DOSYA BULUNAMADI: {path}")

if OUTPUT.exists():
    raise SystemExit("V5 zaten mevcut. Dosya korunuyor.")

tree = ET.parse(SOURCE)
world = tree.getroot().find("world")

if world is None:
    raise SystemExit("World bulunamadi.")

world.set("name", "rescue_disaster_world_v5")

building = ET.SubElement(
    world, "model", name="damaged_facade_v5"
)

ET.SubElement(building, "static").text = "true"
ET.SubElement(building, "pose").text = "-9 6 0 0 0 0"

count = 0


def add_box(name, x, y, z, sx, sy, sz,
            yaw=0, pitch=0, color=(0.5, 0.5, 0.5),
            texture=None, collision=True):

    global count

    link = ET.SubElement(building, "link", name=name)

    ET.SubElement(link, "pose").text = (
        f"{x} {y} {z} 0 {pitch} {yaw}"
    )

    kinds = ["visual", "collision"] if collision else ["visual"]

    for kind in kinds:
        part = ET.SubElement(link, kind, name=kind)
        geometry = ET.SubElement(part, "geometry")
        box = ET.SubElement(geometry, "box")

        ET.SubElement(box, "size").text = f"{sx} {sy} {sz}"

        if kind == "visual":
            material = ET.SubElement(part, "material")
            rgba = " ".join(map(str, (*color, 1)))

            ET.SubElement(material, "ambient").text = rgba
            ET.SubElement(material, "diffuse").text = rgba

            if texture:
                pbr = ET.SubElement(material, "pbr")
                metal = ET.SubElement(pbr, "metal")

                ET.SubElement(
                    metal, "albedo_map"
                ).text = str(texture.resolve())

                ET.SubElement(metal, "roughness").text = "0.95"
                ET.SubElement(metal, "metalness").text = "0"

    count += 1


# Alt kat kolonlari
for i, x in enumerate([-2.75, -1, 1, 2.75], 1):
    add_box(
        f"lower_column_{i}",
        x, 0, 1.15,
        .38, .38, 2.3,
        texture=TEXTURE
    )

# Pencere altindaki duvarlar
for i, x in enumerate([-1.87, 1.87], 1):
    add_box(
        f"window_sill_{i}",
        x, 0, .32,
        1.35, .35, .64,
        texture=TEXTURE
    )

# Katlar arasindaki beton kiris
add_box(
    "middle_beam",
    0, 0, 2.48,
    6, .45, .35,
    texture=TEXTURE
)

# Ust kattaki hasarli kolonlar
for i, (x, height) in enumerate(
    [(-2.75, 1.5), (-1, 1.3),
     (1, 1.45), (2.75, 1.1)], 1
):
    add_box(
        f"upper_column_{i}",
        x, 0, 2.67 + height / 2,
        .35, .35, height,
        texture=TEXTURE
    )

# Kirilmis ve egilmis ust kirisler
add_box(
    "broken_roof_left",
    -1.35, 0, 4.22,
    3.2, .43, .32,
    yaw=-.08,
    texture=TEXTURE
)

add_box(
    "broken_roof_right",
    1.5, 0, 4.05,
    2.5, .43, .32,
    yaw=.12,
    texture=TEXTURE
)

# Karanlik pencere icleri: yalnizca gorsel.
for i, x in enumerate([-1.87, 1.87], 1):
    add_box(
        f"dark_window_{i}",
        x, -.21, 1.52,
        1.30, .03, 1.05,
        color=(.07, .075, .08),
        collision=False
    )

# Binadan dusmus beton levhalar
add_box(
    "fallen_panel_01",
    -1.5, -1.7, .40,
    2.1, .9, .25,
    yaw=.4, pitch=.28,
    texture=TEXTURE
)

add_box(
    "fallen_panel_02",
    2, -1.8, .38,
    1.7, .8, .25,
    yaw=-.5, pitch=-.25,
    texture=TEXTURE
)

# Duzensiz konumlarda beton molazlari
rng = random.Random(2026)

for i in range(10):
    x = rng.uniform(-2.8, 2.8)
    y = rng.uniform(-3.0, -1.0)

    sx = rng.uniform(.35, .8)
    sy = rng.uniform(.3, .7)
    sz = rng.uniform(.2, .55)

    add_box(
        f"facade_rubble_{i+1:02d}",
        x, y, sz / 2,
        sx, sy, sz,
        yaw=rng.uniform(-1.5, 1.5),
        texture=RUBBLE_TEXTURE
    )

ET.indent(tree, space="  ")
tree.write(
    OUTPUT, encoding="utf-8",
    xml_declaration=True
)

ET.parse(OUTPUT)

print("\nRESCUE-UGV V5 HAZIR")
print("Dunya:", world.get("name"))
print("Yeni bina:", building.get("name"))
print("Yeni bina parcasi:", count)
print("Toplam dunya modeli:", len(world.findall("model")))
print("Dosya:", OUTPUT)
print("V4 dunyasi korundu.")
