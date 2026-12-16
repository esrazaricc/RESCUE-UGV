"""Explicit simulation-only handoff after a verified stop in a previous OS boot.
Original supervisor performs all planning, dispatch and stop checks. No lock deletion.
"""
import argparse, hashlib, json, os, time
from contextlib import redirect_stdout
from pathlib import Path
from zipfile import ZipFile
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import supervisor_nav as core


def require(ok,reason):
    if not ok: raise ValueError(reason)


def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def boot_evidence():
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    btime=int(next(l.split()[1] for l in Path('/proc/stat').read_text().splitlines() if l.startswith('btime ')))
    return boot,btime


def verify(base,old,expected_sha,snapshot,expected_boot,boot=None):
    boot_id,btime=boot if boot is not None else boot_evidence()
    require(boot_id==expected_boot,'BOOT_ID_MISMATCH')
    pred=core.Task(base,old)
    lock=pred.interlock
    require(lock.is_file() and digest(lock)==expected_sha,'OLD_LOCK_HASH_MISMATCH')
    require(json.loads(lock.read_text())['task_id']==old,'OLD_TASK_MISMATCH')
    require(lock.stat().st_mtime < btime and pred.status.stat().st_mtime < btime,'OLD_STOP_NOT_BEFORE_CURRENT_BOOT')
    d=pred.read()
    require(d.get('task_id')==old and d.get('status')=='STOPPED_ALTERNATIVE_PLANNED'
        and d.get('final_idle_verified') is True and d.get('terminal_stop',{}).get('verified') is True
        and d.get('motion_authorized') is False and d.get('action_status') in (4,5,6)
        and d.get('victim') is None,'PREVIOUS_STOP_NOT_VERIFIED')
    old_snap=Path(d['stopped_snapshot'])
    require(old_snap.resolve()==(base/(old+'.snapshot.zip')).resolve() and old_snap.is_file()
        and digest(old_snap)==d.get('stopped_snapshot_sha256'),'OLD_STOP_SNAPSHOT_INVALID')
    with ZipFile(snapshot) as z: meta=json.loads(z.read('MAP_REPORT.json'))
    clock=meta['receipt_clock_ns']; old_clock=d['arrival_clock_ns']
    require(meta['frame_id']=='map' and type(clock) is int and 0<clock<old_clock,'NEW_SIM_CLOCK_NOT_RESET')
    require(snapshot.resolve()!=old_snap.resolve(),'OLD_SNAPSHOT_REUSED')
    require(snapshot.stat().st_mtime>=btime and 0<=time.time()-snapshot.stat().st_mtime<180,'FRESH_SNAPSHOT_REQUIRED')
    return dict(old_task=old,old_lock_sha256=expected_sha,old_snapshot_sha256=d['stopped_snapshot_sha256'],
        new_snapshot_sha256=digest(snapshot),old_clock_ns=old_clock,new_clock_ns=clock,boot_id=boot_id,
        old_lock_mtime=lock.stat().st_mtime,boot_epoch=btime),d


class SessionTask(core.Task):
    def __init__(self,base,ident,args):
        super().__init__(base,ident); self.args=args; self.admitted=None
    def validate_restart(self,predecessor_id,snapshot,goal,victim):
        require(predecessor_id is None and victim is None,'ONLY_NEW_EXPLORATION_SESSION')
        self.admitted,_=verify(self.directory,self.args.old_task,self.args.old_sha,snapshot,self.args.boot_id)
        self.evidence=Path(self.args.request).parent/(self.ident+'.handoff.json')
        self.evidence.write_text(json.dumps(dict(self.admitted,status='PREFLIGHT_ONLY',motion_authorized=False),indent=2))
    def arm_motion(self):
        # Called only after existing live_plan/follow dispatch guards, under navigation.lock.
        evidence,old_report=verify(self.directory,self.args.old_task,self.args.old_sha,self.args.snapshot,self.args.boot_id)
        require(evidence==self.admitted,'SESSION_EVIDENCE_CHANGED')
        folder=self.evidence.parent
        (folder/(self.ident+'.old_stop.json')).write_bytes(self.interlock.read_bytes())
        (folder/(self.ident+'.old_report.json')).write_text(json.dumps(old_report,indent=2))
        self.evidence.write_text(json.dumps(dict(evidence,status='HANDOFF_AT_DISPATCH',motion_authorized=False),indent=2))
        super().arm_motion() # atomic transfer to new task, never unlink old STOP first


def main():
    p=argparse.ArgumentParser();p.add_argument('--stack',type=Path,required=True);p.add_argument('--request',type=Path,required=True);p.add_argument('--snapshot',type=Path,required=True)
    p.add_argument('--old-task',required=True);p.add_argument('--old-sha',required=True);p.add_argument('--boot-id',required=True);p.add_argument('--execute-sim',action='store_true',required=True)
    a=p.parse_args();a.operation='start';a.resume_from=None
    try:
        req=json.loads(a.request.read_text()); require(req.get('victim') is None,'NO_VICTIM_GOALS')
        with redirect_stdout(sys.stderr): result=core.run(a,req,SessionTask(Path.home()/'.rescue_nav_tasks',req['task_id'],a))
    except Exception as exc: result=dict(status='REQUEST_REJECTED',reason=f'{type(exc).__name__}: {exc}',motion_authorized=False)
    print(json.dumps(result,allow_nan=False));return 0 if result['status']=='REACHED_AND_STOPPED' else 2
if __name__=='__main__': raise SystemExit(main())
