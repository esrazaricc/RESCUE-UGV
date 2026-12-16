#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
old="$HOME/rescue_blind_v62/runs/v62_20261214_230415"
prior="$HOME/rescue_blind_v63/runs/v63_20261214_231203"
out="/mnt/c/Users/Esra/Downloads/V631_TESHIS_$(date +%s).zip"
log="kontrol_$(date +%s).log"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
printf 'V6.3.1 PLAN ONLY\n' > "$log"
save_report() {
  /usr/bin/python3 - "$prior" "$out" "$log" <<'PY'
from pathlib import Path
import sys,zipfile
old,out,log=map(Path,sys.argv[1:])
with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
    z.write(log,log.name)
    paths=[old]+[Path(s.strip()) for s in log.read_text().splitlines() if s.startswith(str(Path.cwd()/'runs'/'v631_'))]
    for d in paths:
        if not d.is_dir():continue
        for pat in ('cost*.npz','map*.zip','events.jsonl','blind-*.out','tracks.jsonl'):
            for f in d.glob(pat):z.write(f,d.name+'/'+f.name)
print('TESHIS:',out)
PY
}
trap save_report EXIT
if [[ -f "$prior/cost0.npz" ]]; then
 /usr/bin/python3 replay631.py "$old/map3.zip" "$prior/cost0.npz" 2>&1 | tee -a "$log"
fi
/usr/bin/python3 - "$old" <<'PY' | tee -a "$log"
import sys,numpy as np
from pathlib import Path
ranges=[]
for p in Path(sys.argv[1]).glob('v6_*.npz'):
    with np.load(p) as z:
        t=z['thermal']
        ranges.append((int(t.min()),int(t.max())))
print('THERMAL',len(ranges),'min/max ck',min(ranges)[0],max(b for a,b in ranges),'flat_frames',sum(a==b for a,b in ranges))
PY
bash run.sh --history "$old" 2>&1 | tee -a "$log"
