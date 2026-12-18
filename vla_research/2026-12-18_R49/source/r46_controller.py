"""V10 simulation mission client. Raw VLA selection, separate deterministic actions."""
import argparse,json,os,time,uuid
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String
from policy import select,next_visit
from patch47 import scan_views

class Driver(Node):
    def __init__(self,a):
        super().__init__('r46_hybrid_mission',parameter_overrides=[Parameter('use_sim_time',value=True)])
        self.a=a; self.msg={};self.receipt={};self.events=[];self.pending=None;self.active=None;self.attempts=0;self.verified_request=False;self.visited=set();self.last_sweep=0;self.sweeps=0;self.task_id=None;self.phase='START';self.until=time.monotonic()+60;self.failed=False;self.done=False;self.end=time.monotonic()+2400;self.chosen=None
        self.clock_ns=0;self.clock_progress=time.monotonic()
        self.log=open(a.log,'a');self.lease=Path(os.environ['R46_LEASE']);self.lease.unlink(missing_ok=True)
        self.pub=self.create_publisher(String,'/rescue/vla/decision',10)
        self.hold=self.create_publisher(String,'/rescue/vla/aerial_cmd',10)
        for k,t in {'model':'/rescue/r46/model','targets':'/rescue/vla/victims','status':'/rescue/vla/mission_status','aerial':'/rescue/vla/aerial_status','ack':'/rescue/vla/decision_ack','events':'/rescue/vla/events','reports':'/rescue/vla/reports'}.items():
            self.create_subscription(String,t,lambda m,k=k:self.receive(k,m),10)
    def write(self,k,d):
        self.log.write(json.dumps(dict(kind=k,wall=time.time(),data=d),allow_nan=False)+'\n');self.log.flush()
    def receive(self,k,m):
        d=json.loads(m.data);self.msg[k]=d;self.receipt[k]=time.monotonic()
        if k=='events':
            self.events.append(d);self.events=self.events[-100:];self.write(k,d)
            if d.get('event') in ('NAVIGATION_FAILED','STOPPED'):self.failed=True
        if k in ('ack','reports'):self.write(k,d)
        if k=='reports':print('R46_REPORT',d.get('target_id'),d.get('map_xy'),flush=True)
        if k=='model':
            self.write(k,d)
            if d.get('raw_action')=='STOP':self.failed=True
    def graph(self):
        def pubs(topic):return [p.node_name for p in self.get_publishers_info_by_topic(topic)]
        return pubs('/cmd_vel')==['collision_monitor'] and pubs('/rescue_ugv/cmd_vel_request')==['rescue_nav2_watchdog_bridge'] and pubs('/model/rescue_ugv/cmd_vel')==['rescue_safety_watchdog_v2'] and self.count_publishers('/clock')==1 and self.count_subscribers('/rescue/vla/decision')==1 and self.count_subscribers('/rescue/r18/task')==1 and self.count_subscribers('/rescue/r18/cancel')==1 and self.count_publishers('/rescue/vla/decision')==1
    def renew(self):
        tmp=self.lease.with_suffix('.tmp');tmp.write_text(json.dumps(dict(pid=os.getpid(),monotonic=time.monotonic(),session=self.a.session)));tmp.replace(self.lease)
    def send(self,k,tid=None,params=None):
        if self.pending:raise RuntimeError('DECISION_PENDING')
        d=dict(schema='rescue_vla_decision_v1',decision_id='r46-'+uuid.uuid4().hex,decision=k,target_id=tid,params=params or {},source='R46_HYBRID_POLICY_NOT_RAW_VLA',raw_model_action=(self.chosen or {}).get('raw_action'),raw_model_target=((self.chosen or {}).get('selected_target') or {}).get('target_id'),model_observation_ns=(self.chosen or {}).get('aerial_ns'),motion_authorized=False)
        self.pub.publish(String(data=json.dumps(d)));self.pending=d;self.until=time.monotonic()+20;self.write('command',d);print('R46_POLICY',k,tid,flush=True)
    def stop(self,why):
        self.lease.unlink(missing_ok=True);d=dict(schema='rescue_vla_decision_v1',decision_id='r46-stop-'+uuid.uuid4().hex,decision='STOP',target_id=None,params={},source='R46_FAIL_CLOSED',motion_authorized=False)
        self.pub.publish(String(data=json.dumps(d)));self.write('STOP',dict(reason=why,decision=d));print('R46_HOLD',why,flush=True);self.done=True
    def scan(self):
        views=scan_views(self.sweeps)
        self.last_sweep=int((self.msg.get('aerial') or {}).get('sweep_id') or 0)
        self.sweeps+=1;self.send('EXPLORE',params=dict(views=views));self.phase='SCAN'
    def rows(self):return (self.msg.get('targets') or {}).get('targets',[])
    def tick(self):
        now=time.monotonic();st=self.msg.get('status') or {};ar=self.msg.get('aerial') or {};state=st.get('state');tid=self.active
        clock=self.get_clock().now().nanoseconds
        if clock<self.clock_ns:return self.stop('CLOCK_REVERSED')
        if clock>self.clock_ns:self.clock_ns=clock;self.clock_progress=now
        if now>self.end:return self.stop('MISSION_TIME_LIMIT')
        if ar.get('state')=='FAILED':return self.stop('AERIAL_FAILED')
        if self.failed or state=='STOPPED':return self.stop('MODEL_OR_NAVIGATION_STOP')
        graph=self.graph()
        if self.phase=='START':
            if not graph or not state or not ar.get('state') or self.get_clock().now().nanoseconds<=0:
                if now>self.until:self.stop('STACK_NOT_READY')
                return
            if state!='IDLE':return self.stop('INITIAL_STATE_NOT_IDLE')
            return self.scan()
        if not graph:return self.stop('SAFETY_GRAPH_CHANGED')
        if now-self.receipt.get('status',0)>5:return self.stop('MISSION_STATUS_STALE')
        if st.get('session_id')!=self.a.session:return self.stop('MISSION_SESSION_MISMATCH')
        if self.phase in ('NAV','VERIFY','HOLD_AIR') and now-self.clock_progress>5:return self.stop('SIM_CLOCK_STALLED')
        if self.pending:
            ack=self.msg.get('ack') or {}
            if ack.get('decision_id')!=self.pending['decision_id']:
                if now>self.until:return self.stop('ACK_TIMEOUT')
                return
            p=self.pending;self.pending=None
            if not ack.get('accepted'):return self.stop('REJECTED '+str(ack.get('reason')))
            self.until=now+(420 if p['decision'] in ('APPROACH','EXPLORE') else 35)
            if p['decision']=='APPROACH':
                self.task_id=(ack.get('result') or {}).get('r18_task',{}).get('task_id')
                if not self.task_id:return self.stop('APPROACH_ACK_WITHOUT_TASK')
                self.phase='NAV'
            elif p['decision']=='VERIFY':self.phase='VERIFY'
            elif p['decision']=='REPORT':self.phase='REPORTED'
            return
        if now>self.until:return self.stop('PHASE_TIMEOUT '+self.phase)
        if self.phase=='SCAN':
            v=self.msg.get('targets') or {};m=self.msg.get('model') or {};clock=self.get_clock().now().nanoseconds
            chosen=select(m,self.rows(),clock,set(st.get('reported',[]))|self.visited) if v.get('world_map',{}).get('validation_status')=='VALIDATED' else None
            if chosen and int(ar.get('sweep_id') or 0)>self.last_sweep and now-self.receipt.get('targets',0)<5 and now-self.receipt.get('model',0)<8:
                self.chosen=m;self.active=chosen;self.attempts=0;self.verified_request=False;self.hold.publish(String(data='{"cmd":"HOLD"}'));self.phase='HOLD_AIR';self.until=now+30;return
            if ar.get('state')=='HOLDING' and int(ar.get('sweep_id') or 0)>self.last_sweep and state=='IDLE':
                if self.sweeps>=2:
                    print('R46_SEARCH_LIMIT_REACHED REPORTED',sorted(self.visited),'NOT_A_COMPLETENESS_CLAIM',flush=True);self.stop('BOUNDED_SEARCH_COMPLETE');return
                self.scan()
        elif self.phase=='HOLD_AIR':
            if ar.get('state')=='HOLDING' and state=='IDLE':
                if now-self.receipt.get('aerial',0)>3 or now-self.receipt.get('targets',0)>5:return self.stop('HOLD_OR_TARGET_STALE')
                if select(self.chosen,self.rows(),self.get_clock().now().nanoseconds,st.get('reported',[]))!=tid:return self.stop('TARGET_STALE_BEFORE_APPROACH')
                self.attempts+=1;self.send('APPROACH',tid)
        elif self.phase=='NAV':
            if state=='NAVIGATING':
                if st.get('active_r18_task')!=self.task_id or st.get('active_target')!=tid:return self.stop('ACTIVE_TASK_MISMATCH')
                self.renew();return
            self.lease.unlink(missing_ok=True)
            if state=='IDLE' and any(e.get('event')=='ARRIVED' and e.get('target_id')==tid for e in self.events):
                self.send('VERIFY',tid,dict(dwell_s=12.));self.verified_request=True
        elif self.phase=='VERIFY':
            if state!='IDLE':return
            record=next((v.get('mission') or {} for v in self.rows() if v.get('target_id')==tid),{})
            ev=next((e for e in reversed(self.events) if e.get('event')=='VERIFICATION_RESULT' and e.get('target_id')==tid),None)
            if not ev:return
            if ev.get('visit_verified') is True and record.get('visit_verified') is not True:return
            if ev.get('visit_verified') is not True and record.get('visit_verified') is True:return
            action=next_visit(tid,record,self.attempts)
            if action=='HOLD':return self.stop('GROUND_VERIFICATION_UNRESOLVED '+str(tid))
            if action=='REPORT':return self.send('REPORT',tid)
            # Retain original model's selected visit; require current eligibility before alternative view.
            if not any(v.get('target_id')==tid and v.get('eligible_for_visit') for v in self.rows()):return self.stop('REOBSERVE_TARGET_NOT_ELIGIBLE')
            self.attempts+=1;self.events=[e for e in self.events if e.get('target_id')!=tid];self.send('APPROACH',tid)
        elif self.phase=='REPORTED':
            if tid not in st.get('reported',[]):return
            self.visited.add(tid);self.active=None;self.chosen=None;self.events=[];self.sweeps=0;self.scan()

def main():
    p=argparse.ArgumentParser();p.add_argument('--session',required=True);p.add_argument('--log',required=True);a=p.parse_args();rclpy.init();n=Driver(a)
    try:
        while rclpy.ok() and not n.done:rclpy.spin_once(n,timeout_sec=.05);n.tick()
    except (KeyboardInterrupt,Exception) as e:n.stop(repr(e))
    finally:
        n.lease.unlink(missing_ok=True)
        end=time.monotonic()+2
        while rclpy.ok() and time.monotonic()<end:rclpy.spin_once(n,timeout_sec=.1)
        n.log.close();n.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
