
from pathlib import Path
from copy import deepcopy
import xml.etree.ElementTree as ET

base = Path.home() / "rescue_ugv"
model_file = base / "models/rescue_ugv/model.sdf"
backup_file = base / "models/rescue_ugv/model_two_wheels_backup.sdf"

# Mevcut modeli koru.
if not backup_file.exists():
    raise FileNotFoundError("Robot yedegi bulunamadi.")

tree = ET.parse(backup_file)
root = tree.getroot()
model = root.find("model")

if model is None:
    raise RuntimeError("Model bulunamadi.")

# Robotun govde merkezini tekerleklere uygun yukseklige getir.
model.find("pose").text = "0 0 0.24 0 0 0"

left_template = deepcopy(model.find("link[@name='left_wheel']"))
right_template = deepcopy(model.find("link[@name='right_wheel']"))

if left_template is None or right_template is None:
    raise RuntimeError("Eski tekerlekler bulunamadi.")

# Eski iki tekerlegi ve eklemlerini cikar.
for name in ("left_wheel", "right_wheel"):
    model.remove(model.find(f"link[@name='{name}']"))

for name in ("left_wheel_joint", "right_wheel_joint"):
    model.remove(model.find(f"joint[@name='{name}']"))

wheels = [
    ("front_left",  0.28,  0.40),
    ("rear_left",  -0.28,  0.40),
    ("front_right", 0.28, -0.40),
    ("rear_right", -0.28, -0.40),
]

for name, x, y in wheels:
    template = (
        left_template if y > 0 else right_template
    )

    wheel = deepcopy(template)
    wheel.set("name", f"{name}_wheel")

    wheel.find("pose").text = (
        f"{x} {y} -0.04 -1.57079632679 0 0"
    )
    model.append(wheel)

    joint = ET.SubElement(
        model,
        "joint",
        {
            "name": f"{name}_wheel_joint",
            "type": "revolute",
        },
    )

    ET.SubElement(joint, "parent").text = "chassis"
    ET.SubElement(joint, "child").text = f"{name}_wheel"

    axis = ET.SubElement(joint, "axis")

    xyz = ET.SubElement(
        axis, "xyz", {"expressed_in": "__model__"}
    )
    xyz.text = "0 1 0"

    limit = ET.SubElement(axis, "limit")
    ET.SubElement(limit, "lower").text = "-1.79769e+308"
    ET.SubElement(limit, "upper").text = "1.79769e+308"

# Dort motor eklemini DiffDrive sistemine bagla.
plugin = model.find(
    "plugin[@name='gz::sim::systems::DiffDrive']"
)

if plugin is None:
    raise RuntimeError("DiffDrive bulunamadi.")

for element in list(plugin):
    if element.tag in ("left_joint", "right_joint"):
        plugin.remove(element)

for name in ("front_left", "rear_left"):
    ET.SubElement(plugin, "left_joint").text = (
        f"{name}_wheel_joint"
    )

for name in ("front_right", "rear_right"):
    ET.SubElement(plugin, "right_joint").text = (
        f"{name}_wheel_joint"
    )

ET.indent(tree, space="  ")

tree.write(
    model_file,
    encoding="utf-8",
    xml_declaration=True,
)

print("DORT TEKERLEKLI RESCUE-UGV HAZIR")
print("Tekerlek sayisi:", len(wheels))
print("Kamera:", len(model.findall(".//sensor[@type='camera']")))
print("LiDAR:", len(model.findall(".//sensor[@type='gpu_lidar']")))
print("Dosya:", model_file)
