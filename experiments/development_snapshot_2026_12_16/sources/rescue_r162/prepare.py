from pathlib import Path
import sys,shutil
base=Path(sys.argv[1]);work=Path(sys.argv[2])
shutil.copytree(base/'stack',work/'stack',ignore=shutil.ignore_patterns('*.pyc','__pycache__'))
(work/'capture').mkdir()
shutil.copy('evidence/review.json',work/'capture/')
p=work/'stack/live13.py'
s=p.read_text()
for before,after in [('last<3705000000000','last<3634729000000'),('        session_check()','        session_check(action,goal)'),("                if result['status']=='PLAN_ONLY_PASSED':break","""                if result['status']=='PLAN_ONLY_PASSED':
                    if view_ok(step,goal,result):break
                    emit('VIEW_ANGLE_REJECTED',goal=goal)
                    continue""")]:
    assert s.count(before)==1,before
    s=s.replace(before,after)
p.write_text(s)
