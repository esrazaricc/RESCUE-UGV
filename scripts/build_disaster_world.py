
from pathlib import Path
import xml.etree.ElementTree as ET

BASE = Path.home() / "rescue_ugv"
SOURCE = BASE / "worlds/rescue_world.sdf"
OUTPUT = BASE / "worlds/rescue_disaster_world.sdf"

tree = ET.parse(SOURCE)
root = tree.getroot()
world = root.find("world")

if world is None:
    raise RuntimeError("Gazebo world bulunamadi.")

world.set("name", "rescue_disaster_world")


def add_box(name, x, y, sx, sy, sz, yaw, color):
    model = ET.SubElement(world, "model", name=name)
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = (
        f"{x} {y} {sz / 2} 0 0 {yaw}"
    )

    link = ET.SubElement(model, "link", name="link")

    for kind in ("collision", "visual"):
        part = ET.SubElement(link, kind, name=kind)
        geometry = ET.SubElement(part, "geometry")
        box = ET.SubElement(geometry, "box")
        ET.SubElement(box, "size").text = (
            f"{sx} {sy} {sz}"
        )

        if kind == "visual":
            material = ET.SubElement(part, "material")
            ET.SubElement(material, "ambient").text = color
            ET.SubElement(material, "diffuse").text = color


# Yikilmis beton duvarlar
walls = [
    ("wall_01", -1.0, 3.4, 3.2, 0.40, 1.6, 0.25),
    ("wall_02",  2.5, 4.5, 2.8, 0.45, 1.9, -0.5),
    ("wall_03",  0.5, -3.5, 3.3, 0.35, 1.5, 0.4),
    ("wall_04",  5.5, -4.0, 3.0, 0.40, 1.8, -0.3),
]

for data in walls:
    add_box(*data, "0.50 0.48 0.45 1")


# Kirilmis beton parcalari
debris = [
    (0.2,  2.1, 0.8, 0.8, 0.5, 0.3),
    (1.1,  3.0, 1.2, 0.6, 0.4, -0.4),
    (2.4,  2.8, 0.6, 1.1, 0.5, 0.8),
    (4.4,  3.4, 1.0, 0.7, 0.6, -0.2),
    (5.2,  2.0, 0.6, 0.9, 0.4, 0.7),
    (0.6, -2.2, 1.0, 0.8, 0.5, -0.3),
    (2.0, -3.1, 0.7, 0.7, 0.4, 0.5),
    (3.5, -2.5, 1.1, 0.6, 0.7, -0.6),
    (5.4, -3.1, 0.7, 1.1, 0.5, 0.2),
    (7.2,  3.3, 1.2, 0.8, 0.5, 0.5),
]

for i, item in enumerate(debris, start=1):
    add_box(
        f"concrete_debris_{i:02d}",
        *item,
        "0.39 0.38 0.36 1"
    )


# Devrilmis yapisal parcalar
add_box(
    "fallen_beam_01",
    3.8, 1.5,
    3.0, 0.28, 0.35,
    0.9,
    "0.34 0.35 0.38 1"
)

add_box(
    "fallen_beam_02",
    6.7, -1.0,
    2.8, 0.30, 0.40,
    -0.7,
    "0.34 0.35 0.38 1"
)


# Navigasyon testi icin gecidi daraltan engel
add_box(
    "navigation_blocker",
    1.4, 0.0,
    0.8, 1.1, 0.65,
    0.0,
    "0.48 0.42 0.38 1"
)


# Simule edilmis kazazede maketi
dummy = ET.SubElement(
    world, "model", name="victim_dummy_01"
)
ET.SubElement(dummy, "static").text = "true"
ET.SubElement(dummy, "pose").text = (
    "6.0 3.8 0 0 0 0"
)

link = ET.SubElement(
    dummy, "link", name="dummy_link"
)

collision = ET.SubElement(
    link, "collision", name="body_collision"
)
ET.SubElement(collision, "pose").text = (
    "0 0 0.14 0 0 0"
)

geometry = ET.SubElement(collision, "geometry")
box = ET.SubElement(geometry, "box")
ET.SubElement(box, "size").text = "1.2 0.5 0.28"


def add_dummy_visual(name, pose, shape, dimensions, color):
    visual = ET.SubElement(link, "visual", name=name)
    ET.SubElement(visual, "pose").text = pose

    geometry = ET.SubElement(visual, "geometry")
    element = ET.SubElement(geometry, shape)

    if shape == "box":
        ET.SubElement(element, "size").text = dimensions
    elif shape == "sphere":
        ET.SubElement(element, "radius").text = dimensions

    material = ET.SubElement(visual, "material")
    ET.SubElement(material, "ambient").text = color
    ET.SubElement(material, "diffuse").text = color


add_dummy_visual(
    "torso", "0 0 0.15 0 0 0",
    "box", "0.65 0.40 0.22",
    "0.92 0.40 0.13 1"
)

add_dummy_visual(
    "head", "0.49 0 0.17 0 0 0",
    "sphere", "0.16",
    "0.76 0.57 0.43 1"
)

add_dummy_visual(
    "legs", "-0.46 0 0.13 0 0 0",
    "box", "0.55 0.33 0.18",
    "0.18 0.25 0.35 1"
)


ET.indent(tree, space="  ")
tree.write(
    OUTPUT,
    encoding="utf-8",
    xml_declaration=True
)

print("DEPREM ENKAZI DUNYASI HAZIR")
print("Yeni dosya:", OUTPUT)
print("Yeni enkaz nesnesi:", 4 + len(debris) + 3)
print("Kazazede maketi: 1")
print("Eski dunya dosyasi korundu.")
