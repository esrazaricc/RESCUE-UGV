from pathlib import Path
import argparse
import re
import shutil
import sys

parser = argparse.ArgumentParser()
parser.add_argument("glb", type=Path)
args = parser.parse_args()

root = Path(__file__).resolve().parent
world = root / "worlds" / "rescue_disaster_world_v5.sdf"
new_world = root / "worlds" / "rescue_disaster_world_v6.sdf"
source = args.glb.expanduser().resolve()
mesh_dest = root / "assets" / "meshes" / "victim_human.glb"

if not world.is_file():
    sys.exit(f"HATA: Gazebo V5 dosyasi bulunamadi: {world}")
if not source.is_file() or source.suffix.lower() != ".glb":
    sys.exit(f"HATA: GLB dosyasi bulunamadi: {source}")

original = world.read_text(encoding="utf-8")
pattern = re.compile(r'(?P<indent>^[ \t]*)<model\s+name=["\']victim_dummy_01["\']\s*>.*?</model>', re.M | re.S)
if len(pattern.findall(original)) != 1:
    sys.exit("HATA: V5 dosyasinda tek bir victim_dummy_01 modeli bulunamadi; dosyaya dokunulmadi")

new_model = f'''<model name="victim_dummy_01">
  <static>true</static>
  <pose>6.0 3.8 0 0 0 0</pose>
  <link name="human_link">
    <collision name="body_collision">
      <pose>0 0 0.185 0 0 0</pose>
      <geometry>
        <box>
          <size>1.77 0.80 0.37</size>
        </box>
      </geometry>
    </collision>
    <visual name="human_visual">
      <pose>0 0 0.015 0 0 1.570796327</pose>
      <geometry>
        <mesh>
          <uri>file://{mesh_dest}</uri>
          <scale>1 1 1</scale>
        </mesh>
      </geometry>
    </visual>
  </link>
</model>'''

def repl(match):
    indent = match.group('indent')
    return "\n".join(indent + line for line in new_model.splitlines())

updated = pattern.sub(repl, original, count=1)
mesh_dest.parent.mkdir(parents=True, exist_ok=True)
if source != mesh_dest.resolve():
    shutil.copy2(source, mesh_dest)
new_world.write_text(updated, encoding="utf-8")

print("MODEL_KOPYALANDI:", mesh_dest)
print("YENI_DUNYA:", new_world)
print("ORIJINAL_KORUNDU:", world)
print("NOT: Yeni dunyayi Gazebo'yu yeniden baslatarak yukleyin.")
print("NOT: Modelin yatay yonunu ve dokularini Gazebo ekraninda kontrol edin.")
