import math
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path.home() / "rescue_ugv"
MESHES = ROOT / "assets/meshes"
SOURCE = ROOT / "worlds/rescue_disaster_world_v2.sdf"
OUTPUT = ROOT / "worlds/rescue_disaster_world_v2_materialfix.sdf"

COLORS = {
    "broken_wall": (0.52, 0.50, 0.47),
    "irregular_rubble": (0.43, 0.42, 0.40),
}


def add(parent, tag, value=None, **attrs):
    child = ET.SubElement(parent, tag, attrs)
    if value is not None:
        child.text = str(value)
    return child


def read_obj(path):
    vertices = []
    faces = []

    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue

        if parts[0] == "v":
            vertices.append(tuple(map(float, parts[1:4])))

        elif parts[0] == "f":
            indices = [
                int(p.split("/")[0]) - 1
                for p in parts[1:]
            ]
            for j in range(1, len(indices) - 1):
                faces.append(
                    (indices[0], indices[j], indices[j + 1])
                )

    if not vertices or not faces:
        raise ValueError(f"Gecersiz OBJ: {path}")

    return vertices, faces


def face_normal(vertices, face):
    a, b, c = (vertices[i] for i in face)
    u = [b[i] - a[i] for i in range(3)]
    v = [c[i] - a[i] for i in range(3)]

    n = (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )

    length = math.sqrt(sum(x*x for x in n))
    return tuple(x / length for x in n) if length else (0, 0, 1)


def make_dae(name, rgb):
    vertices, faces = read_obj(MESHES / f"{name}.obj")
    normals = [face_normal(vertices, f) for f in faces]

    root = ET.Element(
        "COLLADA",
        {
            "xmlns": "http://www.collada.org/2005/11/COLLADASchema",
            "version": "1.4.1"
        }
    )

    asset = add(root, "asset")
    date = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    add(asset, "created", date)
    add(asset, "modified", date)
    add(asset, "unit", name="meter", meter="1")
    add(asset, "up_axis", "Z_UP")

    effects = add(root, "library_effects")
    effect = add(effects, "effect", id="concrete_effect")
    profile = add(effect, "profile_COMMON")
    technique = add(profile, "technique", sid="common")
    lambert = add(technique, "lambert")

    color = " ".join(map(str, (*rgb, 1.0)))
    add(add(lambert, "diffuse"), "color", color)

    materials = add(root, "library_materials")
    material = add(materials, "material", id="concrete_material")
    add(material, "instance_effect", url="#concrete_effect")

    library = add(root, "library_geometries")
    geometry = add(library, "geometry", id="mesh_geometry")
    mesh = add(geometry, "mesh")

    def add_source(source_id, vectors):
        source = add(mesh, "source", id=source_id)
        flattened = [v for vector in vectors for v in vector]

        add(
            source, "float_array",
            " ".join(f"{v:.8f}" for v in flattened),
            id=source_id + "_array",
            count=str(len(flattened))
        )

        common = add(source, "technique_common")
        accessor = add(
            common, "accessor",
            source="#" + source_id + "_array",
            count=str(len(vectors)),
            stride="3"
        )

        for label in ("X", "Y", "Z"):
            add(accessor, "param", name=label, type="float")

    add_source("positions", vertices)
    add_source("normals", normals)

    verts = add(mesh, "vertices", id="vertices")
    add(verts, "input", semantic="POSITION", source="#positions")

    triangles = add(
        mesh, "triangles",
        count=str(len(faces)),
        material="concrete_symbol"
    )

    add(
        triangles, "input",
        semantic="VERTEX",
        source="#vertices",
        offset="0"
    )
    add(
        triangles, "input",
        semantic="NORMAL",
        source="#normals",
        offset="1"
    )

    indices = []
    for face_number, face in enumerate(faces):
        for vertex_index in face:
            indices.extend([vertex_index, face_number])

    add(triangles, "p", " ".join(map(str, indices)))

    scenes = add(root, "library_visual_scenes")
    scene = add(scenes, "visual_scene", id="Scene")
    node = add(scene, "node", id="MeshNode")

    instance = add(node, "instance_geometry", url="#mesh_geometry")
    binding = add(instance, "bind_material")
    common = add(binding, "technique_common")

    add(
        common, "instance_material",
        symbol="concrete_symbol",
        target="#concrete_material"
    )

    add(
        add(root, "scene"),
        "instance_visual_scene",
        url="#Scene"
    )

    path = MESHES / f"{name}.dae"
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")
    tree.write(path, encoding="utf-8", xml_declaration=True)
    ET.parse(path)

    print(f"DAE HAZIR: {path.name}, ucgen sayisi: {len(faces)}")
    return path


if OUTPUT.exists():
    raise SystemExit("Cikti dosyasi zaten var; uzerine yazilmadi.")

for name, color in COLORS.items():
    make_dae(name, color)

tree = ET.parse(SOURCE)
world = tree.getroot().find("world")
world.set("name", "rescue_disaster_world_v2_materialfix")

updated = 0

for model in world.findall("model"):
    if not model.get("name", "").startswith("v2_"):
        continue

    uri = model.find("./link/visual/geometry/mesh/uri")

    if uri is None:
        continue

    old_name = Path(uri.text).stem

    if old_name in COLORS:
        uri.text = (MESHES / f"{old_name}.dae").as_uri()
        updated += 1

ET.indent(tree, space="  ")
tree.write(OUTPUT, encoding="utf-8", xml_declaration=True)
ET.parse(OUTPUT)

print("\nMALZEME DUZELTME DOSYASI HAZIR")
print("Guncellenen model:", updated)
print("Dosya:", OUTPUT)
print("Eski V2 dunyasi korundu.")
