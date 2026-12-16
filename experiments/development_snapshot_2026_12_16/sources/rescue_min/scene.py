"""Generate an isolated flat calibration scene from the local robot SDF."""
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

def build(src, out):
    out.mkdir(parents=True,exist_ok=True)
    doc=ET.parse(src)
    w=doc.find('world')
    if w is None or w.findall('include'): raise ValueError('Unexpected world / includes')
    for m in list(w.findall('model')):
        if m.get('name') not in ('rescue_ugv','ground','victim_01'): w.remove(m)
    def model(name):
        m=w.find(f"model[@name='{name}']")
        if m is None: raise ValueError('Missing '+name)
        return m
    model('ground')
    robot=model('rescue_ugv')
    rp=robot.find('pose')
    rp.text='0 0 '+rp.text.split()[2]+' 0 0 0'
    cam=robot.find(".//sensor[@name='victim_depth_camera']")
    if cam is None or cam.findtext('topic')!='/rescue_ugv/depth': raise ValueError('Depth config')
    if [float(x) for x in cam.findtext('pose').split()] != [.36,0,.12,0,0,0]: raise ValueError('Depth extrinsics changed')
    v=model('victim_01')
    # Original mesh local origin is near one end. Approximate measured centre +0.886 m.
    v.find('pose').text='4 -0.886 0.10 1.5708 0 0'
    for u in w.iter('uri'):
        if '://' not in u.text:
            p=(src.parent/u.text).resolve()
            if not p.exists(): raise FileNotFoundError(p)
            u.text=p.as_uri()
    for i,(x,y,a,b) in enumerate([(-6,0,.2,12.2),(6,0,.2,12.2),(0,6,12.2,.2),(0,-6,12.2,.2)]):
        box=f'<geometry><box><size>{a} {b} 1</size></box></geometry>'
        w.append(ET.fromstring(f'<model name="wall_{i}"><static>true</static><pose>{x} {y} 0.5 0 0 0</pose><link name="wall"><visual name="v">{box}</visual><collision name="c">{box}</collision></link></model>'))
    w.set('name','rescue_min')
    doc.write(out/'room.sdf',encoding='utf-8',xml_declaration=True)
    (out/'room.pgm').write_bytes(b'P5\n244 244\n255\n'+bytes(0 if min(i,j,243-i,243-j)<4 else 254 for i in range(244) for j in range(244)))
    (out/'room.yaml').write_text('image: room.pgm\nmode: trinary\nresolution: 0.05\norigin: [-6.1, -6.1, 0.0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.196\n')
    (out/'clock.yaml').write_text("""- ros_topic_name: "/clock"
  gz_topic_name: "/world/rescue_min/clock"
  ros_type_name: "rosgraph_msgs/msg/Clock"
  gz_type_name: "gz.msgs.Clock"
  direction: GZ_TO_ROS
  qos_profile: CLOCK
  publisher_queue: 1
  lazy: false
""")
if __name__=='__main__': build(Path(sys.argv[1]),Path(sys.argv[2]))
