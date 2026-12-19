from pathlib import Path
import hashlib,os,secrets,xml.etree.ElementTree as ET
B=Path(__file__).resolve().parent
def prepare(src,d):
    if hashlib.sha256(src.read_bytes()).hexdigest()!='c0377741b6078a8bb500d96af6320b040319ab0a95eca7fef94d9b7456505d2b':raise ValueError('V2_FILE_CHANGED')
    t=ET.parse(src)
    for u in t.iter('uri'):
        p=(B/u.text.strip()).resolve()
        if not p.is_file() or not p.is_relative_to(B/'assets'):raise ValueError(p)
        u.text=p.as_uri()
    key='sim_r54_'+secrets.token_hex(10)
    os.environ['R54_SIM_KEY']=key
    topic=t.find(".//model[@name='rescue_ugv']/plugin[@filename='gz-sim-diff-drive-system']/topic")
    if topic.text!='/model/rescue_ugv/cmd_vel':raise RuntimeError('UNEXPECTED_DRIVE')
    topic.text='/'+key
    (d/'bridge.yaml').write_text((B/'bridge.yaml').read_text().replace('TOKEN',key))
    world=d/'scene.sdf'
    t.write(world,encoding='utf-8',xml_declaration=True)
    return world
