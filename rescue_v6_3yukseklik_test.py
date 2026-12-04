from pathlib import Path
import copy
import json
import struct
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
source = root / 'worlds' / 'victim_gorunum_test.sdf'
mesh = root / 'assets' / 'meshes' / 'victim_human.glb'
target = root / 'worlds' / 'victim_uc_yukseklik_test.sdf'

if not source.is_file() or not mesh.is_file():
    raise SystemExit('HATA: victim_gorunum_test.sdf veya victim_human.glb bulunamadi')

with mesh.open('rb') as f:
    header = f.read(20)
    if len(header) != 20 or header[:4] != b'glTF':
        raise SystemExit('HATA: GLB dosyasi gecersiz')
    json_length, json_type = struct.unpack('<II', header[12:20])
    if json_type != 0x4E4F534A:
        raise SystemExit('HATA: GLB JSON bolumu bulunamadi')
    doc = json.loads(f.read(json_length).decode('utf-8').rstrip('\0 \t\r\n'))
print('GLB: meshes=', len(doc.get('meshes', [])), 'materials=', len(doc.get('materials', [])), 'skins=', len(doc.get('skins', [])))

sdf = ET.parse(source).getroot()
world = sdf.find('world')
if world is None:
    raise SystemExit('HATA: SDF world yok')
model = world.find("model[@name='victim_dummy_01']")
if model is None:
    raise SystemExit('HATA: Insan modeli test dunyasinda yok')
world.remove(model)
for name, x, z in [('SOL_020m', -3.0, 0.20), ('ORTA_130m', 0.0, 1.30), ('SAG_280m', 3.0, 2.80)]:
    m = copy.deepcopy(model)
    m.set('name', 'insan_' + name)
    p = m.find('pose')
    if p is None:
        p = ET.SubElement(m, 'pose')
    p.text = f'{x:.2f} 0 {z:.2f} 0 0 0'
    world.append(m)

floor = world.find("model[@name='test_ground']/link/visual")
if floor is not None:
    material = floor.find('material')
    if material is None:
        material = ET.SubElement(floor, 'material')
    for key, value in [('ambient','0.72 0.73 0.75 1'),('diffuse','0.72 0.73 0.75 1'),('specular','0.05 0.05 0.05 1')]:
        e = material.find(key)
        if e is None:
            e = ET.SubElement(material, key)
        e.text = value

camera = world.find('.//gui/plugin[@name="MinimalScene"]/camera_pose')
if camera is not None:
    camera.text = '0 -8.5 5.0 0 0.36 1.5707963'

ambient = world.find('ambient')
if ambient is None:
    ambient = ET.SubElement(world,'ambient')
ambient.text = '0.65 0.65 0.65 1'

ET.indent(sdf, space='  ')
ET.ElementTree(sdf).write(target, encoding='utf-8', xml_declaration=True)
print('TEST_DUNYASI:', target)
print('SOL: 0.20m | ORTA: 1.30m | SAG: 2.80m')
print('V5/V6 dunya dosyalarina dokunulmadi')
