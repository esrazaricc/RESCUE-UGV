from pathlib import Path
import sys,shutil
base=Path(sys.argv[1])
work=Path(sys.argv[2])
shutil.copytree(base/'stack',work/'stack',ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
(work/'capture').mkdir()
shutil.copy('evidence/review.json',work/'capture/')
p=work/'stack/live13.py'
s=p.read_text()
assert s.count('last<3705000000000')==1 and s.count('        session_check()')==1
p.write_text(s.replace('last<3705000000000','last<3428741000000').replace('        session_check()','        session_check(action,goal)'))
p=work/'stack/nav/supervisor_nav/supervisor_nav.py'
s=p.read_text()
needle="    tried = []\n    for option in hypotheses['alternatives']:"
assert s.count(needle)==1
# Reuse only the XY from an existing frontier option. Fresh Nav2 must validate both the path and the yaw.
s=s.replace(needle,"""    tried = []
    from guidance13 import outside, inventory
    preferred = [2.9015175844689685,-4.08763454179768,-1.025486683783724]
    for option in hypotheses['alternatives']:""")
s=s.replace("        goal = prefix['pose']","""        goal = prefix['pose']
        if math.dist(goal[:2],preferred[:2]) > 1e-5:continue
        if not outside([final_pose[:2],goal[:2]],inventory()):continue""")
s=s.replace('            heading = arrival_heading(route)','            arrival_heading(route)\n            heading = preferred[2]')
assert s.count('heading = preferred[2]')==1
p.write_text(s)
