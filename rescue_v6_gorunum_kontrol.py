from pathlib import Path
import copy
import sys
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
world_file = root / 'worlds' / 'rescue_disaster_world_v6.sdf'
mesh_file = root / 'assets' / 'meshes' / 'victim_human.glb'
test_file = root / 'worlds' / 'victim_gorunum_test.sdf'

if not world_file.is_file():
    sys.exit(f'HATA: V6 dunya dosyasi bulunamadi: {world_file}')
if not mesh_file.is_file():
    sys.exit(f'HATA: Insan modeli bulunamadi: {mesh_file}')
with mesh_file.open('rb') as f:
    header = f.read(12)
if len(header) < 12 or header[:4] != b'glTF' or int.from_bytes(header[4:8], 'little') != 2:
    sys.exit('HATA: Dosya gecerli bir GLB 2.0 basligi tasimiyor')

source = ET.parse(world_file).getroot()
model = source.find(".//world/model[@name='victim_dummy_01']")
if model is None:
    sys.exit('HATA: V6 dunyasinda victim_dummy_01 bulunamadi')
mesh = model.find('.//visual/geometry/mesh/uri')
if mesh is None or not mesh.text:
    sys.exit('HATA: V6 modelinde GLB visual mesh tanimi yok')
model = copy.deepcopy(model)
pose = model.find('pose')
if pose is None:
    pose = ET.SubElement(model, 'pose')
pose.text = '0 0 0 0 0 0'

sdf = ET.Element('sdf', version='1.9')
world = ET.SubElement(sdf, 'world', name='victim_gorunum_test')
for filename, name in [
    ('gz-sim-physics-system', 'gz::sim::systems::Physics'),
    ('gz-sim-user-commands-system', 'gz::sim::systems::UserCommands'),
    ('gz-sim-scene-broadcaster-system', 'gz::sim::systems::SceneBroadcaster'),
]:
    ET.SubElement(world, 'plugin', filename=filename, name=name)

gui = ET.SubElement(world, 'gui', fullscreen='0')
view = ET.SubElement(gui, 'plugin', filename='MinimalScene', name='3D View')
viewgui = ET.SubElement(view, 'gz-gui')
ET.SubElement(viewgui, 'property', type='bool', key='showTitleBar').text = 'false'
ET.SubElement(view, 'engine').text = 'ogre2'
ET.SubElement(view, 'scene').text = 'scene'
ET.SubElement(view, 'ambient_light').text = '0.6 0.6 0.6'
ET.SubElement(view, 'background_color').text = '0.8 0.8 0.8'
ET.SubElement(view, 'camera_pose').text = '0 -3.4 2.0 0 0.38 1.5707963'
ET.SubElement(gui, 'plugin', filename='GzSceneManager', name='Scene Manager')
ET.SubElement(gui, 'plugin', filename='EntityTree', name='Entity tree')

light = ET.SubElement(world, 'light', type='directional', name='sun')
ET.SubElement(light, 'pose').text = '0 0 10 0 0 0'
ET.SubElement(light, 'diffuse').text = '0.9 0.9 0.9 1'
ET.SubElement(light, 'specular').text = '0.2 0.2 0.2 1'
ET.SubElement(light, 'direction').text = '-0.5 0.1 -0.9'

ground = ET.SubElement(world, 'model', name='test_ground')
ET.SubElement(ground, 'static').text = 'true'
link = ET.SubElement(ground, 'link', name='ground_link')
for tag in ['collision', 'visual']:
    child = ET.SubElement(link, tag, name=tag)
    geom = ET.SubElement(child, 'geometry')
    plane = ET.SubElement(geom, 'plane')
    ET.SubElement(plane, 'normal').text = '0 0 1'
    ET.SubElement(plane, 'size').text = '12 12'
world.append(model)
ET.indent(sdf, space='  ')
ET.ElementTree(sdf).write(test_file, encoding='utf-8', xml_declaration=True)

print('GLB_KONTROL: BASARILI')
print('GLB_BOYUT_MB:', round(mesh_file.stat().st_size / 1024**2, 2))
print('V6_MESH_URI:', mesh.text)
print('TEST_DUNYASI:', test_file)
print('NOT: Bu yalnizca modelin cizimini ayri dunyada kontrol eder; robot eklenmez.')
