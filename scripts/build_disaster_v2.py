import math
import random
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path.home() / "rescue_ugv"
SOURCE = ROOT / "worlds/backup/rescue_disaster_world_v1.sdf"
OUTPUT = ROOT / "worlds/rescue_disaster_world_v2.sdf"
MESH_DIR = ROOT / "assets/meshes"

MESH_DIR.mkdir(parents=True, exist_ok=True)


def save_obj(name, vertices, faces):
    path = MESH_DIR / name

    with path.open("w", encoding="utf-8") as f:
        f.write("# Rescue-UGV procedural mesh\n")

        for x, y, z in vertices:
            f.write(f"v {x} {y} {z}\n")

        for a, b, c in faces:
            f.write(f"f {a} {b} {c}\n")

    return path


def make_wall():
    xs = [-2, -1.5, -0.8, -0.1, 0.6, 1.3, 2]
    hs = [1.8, 2.2, 1.4, 2.5, 1.6, 2.0, 1.3]

    vertices = []

    for x, h in zip(xs, hs):
        vertices.extend([
            (x, -0.17, 0),
            (x, -0.17, h),
            (x,  0.17, 0),
            (x,  0.17, h),
        ])

    faces = []

    def tri(a, b, c):
        faces.append((a + 1, b + 1, c + 1))

    def quad(a, b, c, d):
        tri(a, b, c)
        tri(a, c, d)

    for i in range(len(xs) - 1):
        a = i * 4
        b = (i + 1) * 4

        quad(a, b, b + 1, a + 1)
        quad(a + 2, a + 3, b + 3, b + 2)
        quad(a + 1, b + 1, b + 3, a + 3)
        quad(a, a + 2, b + 2, b)

    quad(0, 1, 3, 2)

    k = (len(xs) - 1) * 4
    quad(k, k + 2, k + 3, k + 1)

    return save_obj("broken_wall.obj", vertices, faces)


def make_rubble():
    vertices = [
        (-0.50, -0.48, -0.45),
        ( 0.48, -0.43, -0.45),
        ( 0.45,  0.46, -0.45),
        (-0.43,  0.43, -0.45),
        (-0.35, -0.34,  0.50),
        ( 0.40, -0.30,  0.25),
        ( 0.32,  0.36,  0.42),
        (-0.28,  0.40,  0.32),
    ]

    quads = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]

    faces = []

    for a, b, c, d in quads:
        faces.append((a + 1, b + 1, c + 1))
        faces.append((a + 1, c + 1, d + 1))

    return save_obj("irregular_rubble.obj", vertices, faces)


def element(parent, tag, value=None, **attrs):
    child = ET.SubElement(parent, tag, attrs)

    if value is not None:
        child.text = str(value)

    return child


def add_model(
    world, name, mesh, x, y, z,
    sx, sy, sz, yaw, color,
    wall=False
):
    model = element(world, "model", name=name)
    element(model, "static", "true")
    element(model, "pose", f"{x} {y} {z} 0 0 {yaw}")

    link = element(model, "link", name="body")

    visual = element(link, "visual", name="visual")
    geometry = element(visual, "geometry")
    mesh_node = element(geometry, "mesh")

    element(mesh_node, "uri", mesh.as_uri())
    element(mesh_node, "scale", f"{sx} {sy} {sz}")

    material = element(visual, "material")
    element(material, "ambient", f"{color} 1")
    element(material, "diffuse", f"{color} 1")

    collision = element(link, "collision", name="collision")

    if wall:
        element(collision, "pose", "0 0 1.25 0 0 0")

    cg = element(collision, "geometry")
    box = element(cg, "box")

    if wall:
        element(box, "size", "4.0 0.34 2.5")
    else:
        element(box, "size", f"{sx} {sy} {sz}")


if not SOURCE.is_file():
    raise SystemExit(f"Kaynak bulunamadi: {SOURCE}")

wall_mesh = make_wall()
rubble_mesh = make_rubble()

tree = ET.parse(SOURCE)
root = tree.getroot()

world = root.find("world")

if world is None:
    raise SystemExit("SDF dosyasinda world bulunamadi.")

world.set("name", "rescue_disaster_world_v2")

walls = [
    (7.5, -6.0, 0.15),
    (9.5, -4.2, 1.10),
    (5.5, -7.7, -0.20),
]

for i, (x, y, yaw) in enumerate(walls, 1):
    add_model(
        world,
        f"v2_broken_wall_{i:02d}",
        wall_mesh,
        x, y, 0,
        1, 1, 1,
        yaw,
        "0.55 0.53 0.49",
        wall=True
    )

rng = random.Random(42)

for i in range(12):
    x = rng.uniform(5.5, 10.0)
    y = rng.uniform(-8.0, -3.0)

    sx = rng.uniform(0.45, 1.3)
    sy = rng.uniform(0.4, 1.1)
    sz = rng.uniform(0.25, 0.8)
    yaw = rng.uniform(-math.pi, math.pi)

    grey = rng.uniform(0.38, 0.65)
    color = f"{grey:.3f} {grey * 0.96:.3f} {grey * 0.91:.3f}"

    add_model(
        world,
        f"v2_rubble_{i + 1:02d}",
        rubble_mesh,
        x, y, sz / 2,
        sx, sy, sz,
        yaw,
        color
    )

ET.indent(tree, space="  ")

tree.write(
    OUTPUT,
    encoding="utf-8",
    xml_declaration=True
)

# Son dosyanin XML yapisini da dogrula.
ET.parse(OUTPUT)

print("\nRESCUE-UGV V2 HAZIR")
print("Dunya:", world.get("name"))
print("Yeni kirik duvar:", len(walls))
print("Yeni enkaz parcasi:", 12)
print("OBJ model:", 2)
print("Toplam dunya modeli:", len(world.findall("model")))
print("Dosya:", OUTPUT)
print("Eski dunya korundu.")
