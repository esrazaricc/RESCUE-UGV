"""Gazebo Harmonic, ROS 2 Jazzy. İki sabit görüş. SDF yalnız geçici kopyada değişir."""
import os,sys,copy,zipfile,tempfile,hashlib,json,subprocess,signal,time,io
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
ROOT=Path.home()/'SEVDE_R49_ENKAZ_FINAL'
DEST=Path('/mnt/c/Users/Esra/Downloads')
K=('rgb','thermal','depth')
TOP=('/aerial','/r50b')
def check(ok,msg):
    if not ok:raise RuntimeError(msg)
def add(tree):
    w=tree.find('world')
    check(w.get('name')=='rescue_disaster_30x30_v4','Beklenmeyen dünya')
    a=w.find("model[@name='aerial_recon']")
    check(a.findtext('static')=='true' and np.allclose(list(map(float,a.findtext('pose').split())),[0,0,30,0,np.pi/2,0]),'İlk kamera pozu farklı')
    b=copy.deepcopy(a);b.set('name','r50_b');b.find('pose').text='2 0 30 0 1.5707963267948966 0'
    check({v.text for v in b.iter('topic')}=={'/aerial/'+k for k in K},'Konu adları farklı')
    for v in b.iter('topic'):v.text=v.text.replace('/aerial/','/r50b/')
    w.append(b)
def select(buf):
    for a in sorted(buf[0]):
        if len(buf[0][a])!=3:continue
        for b in sorted(buf[1]):
            if len(buf[1][b])==3 and 0<b-a<=2000000000:return a,b

def record(pair,buf,dest):
    rows=[];images=[]
    for i,t in enumerate(pair):
        ar=buf[i][t];images.append(ar)
        rows.append(dict(stamp_ns=t,pose=dict(xyz=[2*i,0,30],rpy=[0,np.pi/2,0]),images={k:dict(sha256=hashlib.sha256(ar[k].tobytes()).hexdigest(),topic=TOP[i]+'/'+k) for k in K}))
    changed={k:int(np.count_nonzero(np.any(images[0][k]!=images[1][k],axis=2) if k=='rgb' else images[0][k]!=images[1][k])) for k in K}
    # Kayma ölçümü yalnız bu simülasyonun 300 K üstü sıcak maskesi içindir.
    a,b=[x['thermal']>30000 for x in images]
    scores={dy:int((a[:640-dy,:]&b[dy:,:]).sum()) for dy in range(81)}
    shift=max(scores,key=scores.get)
    overlap=scores[shift]/max(1,int(a.sum()),int(b.sum()))
    info=dict(views=rows,pose_source='SDF nominal, not measured TF',tf_recorded=False,motion_authorized=False,
              delta_s=(pair[1]-pair[0])/1e9,changed_pixels=changed,thermal_dy_px=shift,overlap=overlap)
    print('Değişen piksel:',changed,'Aralık:',info['delta_s'],'sn')
    print('Termal kayma:',shift,'px | Örtüşme:',round(overlap,3))
    if not all(changed.values()) or abs(shift-37)>4 or overlap<.5:print('UYARI: Geometri incelenmeli. Takip için onay yok.')
    with (dest/'views.zip').open('wb') as f:
        with zipfile.ZipFile(f,'w',zipfile.ZIP_DEFLATED) as z:
            z.writestr('index.json',json.dumps(info,indent=2))
            for i,ar in enumerate(images):
                stream=io.BytesIO();np.savez(stream,**ar);z.writestr(f'view_{i}.npz',stream.getvalue())
    print('Kayıt:',f.name)
    return info

def reason(counts,buf,clock):
    missing=[name for name,n in counts.items() if not n]
    if len(clock)<2 or clock[0]>=clock[-1]:return 'CLOCK_NOT_ADVANCING'
    if missing:return 'MISSING '+','.join(missing)
    if any(not any(len(row)==3 for row in view.values()) for view in buf):
        return 'NO_SAME_STAMP_TRIPLE'
    return 'NO_ORDERED_PAIR_WITHIN_2S'

def main():
    import rclpy
    from cv_bridge import CvBridge
    from sensor_msgs.msg import Image
    from rosgraph_msgs.msg import Clock
    from rclpy.qos import qos_profile_sensor_data as qos
    dest=Path(sys.argv[1]);attempt=sys.argv[2]
    diagnostic=dest/('air_'+attempt+'.json')
    rclpy.init(args=[]);node=rclpy.create_node('r62b_pair_'+attempt)
    cv=CvBridge();buf=[{},{}]
    counts={prefix+'/'+k:0 for prefix in TOP for k in K}
    stamps={k:[] for k in counts};clock=[]
    def ns(s):return s.sec*10**9+s.nanosec
    def tick(m):
        t=ns(m.clock)
        check(not clock or t>=clock[-1],'CLOCK_RESET')
        clock[1:]=[t]
    def receive(m,i,k):
        t=ns(m.header.stamp);topic=TOP[i]+'/'+k
        stamps[topic]=(stamps[topic]+[t])[-12:]
        if t<=0:return
        x=cv.imgmsg_to_cv2(m,'rgb8' if k=='rgb' else 'passthrough')
        check(x.shape==((640,640,3) if k=='rgb' else (640,640)) and x.dtype==dict(rgb=np.uint8,thermal=np.uint16,depth=np.float32)[k],'FORMAT '+topic)
        counts[topic]+=1
        buf[i].setdefault(t,{})[k]=x.copy()
        if len(buf[i])>12:del buf[i][min(buf[i])]
    def snapshot(status):
        data=dict(status=status,clock_ns=clock,counts=counts,stamps_ns=stamps,
                  publishers={t:node.count_publishers(t) for t in counts},
                  complete_ns=[[t for t,r in view.items() if len(r)==3] for view in buf])
        diagnostic.write_text(json.dumps(data,indent=2))
        print(status,counts,flush=True)
    try:
        node.create_subscription(Clock,'/clock',tick,qos)
        for i,prefix in enumerate(TOP):
            for k in K:
                node.create_subscription(Image,prefix+'/'+k,lambda m,i=i,k=k:receive(m,i,k),qos)
        end=time.monotonic()+75;next_log=0
        while time.monotonic()<end:
            rclpy.spin_once(node,timeout_sec=.1)
            if time.monotonic()>=next_log:
                snapshot('WAIT');next_log=time.monotonic()+10
            pair=select(buf)
            if not pair or len(clock)<2 or clock[-1]<=clock[0]:continue
            pubs=[node.count_publishers(t) for t in counts]
            check(max(pubs)<=1 and node.count_publishers('/clock')<=1,'MULTIPLE_PUBLISHERS')
            if min(pubs)!=1 or node.count_publishers('/clock')!=1:continue
            info=record(pair,buf,dest)
            check(all(info['changed_pixels'].values()) and abs(info['thermal_dy_px']-37)<=4 and info['overlap']>=.5,'Aerial geometry')
            snapshot('AIR_OK');return
        why=reason(counts,buf,clock) if not select(buf) or len(clock)<2 or clock[0]>=clock[-1] else 'PUBLISHER_DISCOVERY'
        snapshot('AERIAL_TIMEOUT '+why)
        raise SystemExit(42)
    except Exception as exc:
        snapshot(str(exc));raise
    finally:
        node.destroy_node();rclpy.try_shutdown()
if __name__=='__main__':main()
