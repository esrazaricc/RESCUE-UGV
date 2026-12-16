from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess,sys,zipfile,json,os
with TemporaryDirectory() as tmp:
    p=Path(tmp)
    scene=p/'test.sdf'
    scene.write_text("""<sdf version="1.9"><world name="m"><model name="rescue_ugv"><pose>0 0 0 0 0 0</pose></model>
    <model name="ruins"><link name="part"><collision name="mesh"><geometry><mesh><uri>test.obj</uri></mesh></geometry></collision></link></model>
    <model name="victim_01"><pose>1 1 0 0 0 0</pose></model></world></sdf>""")
    for closed in (False,True):
        data=''
        for x in [-4,4,0]:
            h=2 if x==0 and not closed else 0
            data+=f'v {x} -3 {h}\nv {x} 3 {h}\nv {x} 3 {h+1}\nv {x} -3 {h+1}\nf -4 -3 -2 -1\n'
        (p/'test.obj').write_text(data)
        r=subprocess.run([sys.executable,'run.py','--no-open','--rescue',str(scene)],capture_output=True,text=True)
        z=zipfile.ZipFile(r.stdout.split('KANIT ')[-1].strip())
        a=json.loads(z.read('run1/audit.json'))
        assert a['blockers']==(['ruins'] if closed else [])
        if closed:assert r.returncode!=0 and b'BLOCKED_START' in z.read('error.txt')
        else:assert r.returncode==0 and 'run1/report.json' in z.namelist()
        print('PASS','blocked' if closed else 'open')
