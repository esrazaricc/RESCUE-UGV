"""Static broken concrete in the local coordinate system of the occupied cavity."""
import numpy as np
import xml.etree.ElementTree as ET
from pathlib import Path
import math
from build_map import geometry,transform

def install(w,d,t,axis,normal,body,num=2):
    model=ET.SubElement(w,'model',name=f'collapsed_cover_{num:02d}')
    ET.SubElement(model,'static').text='true'
    ET.SubElement(model,'pose').text=f'{t[0]} {t[1]} 0 0 0 {math.atan2(axis[1],axis[0])}'
    link=ET.SubElement(model,'link',name='concrete')
    local=(body.reshape(-1,3)-[*t,0])@np.array([[axis[0],normal[0],0],[axis[1],normal[1],0],[0,0,1]])
    rng=np.random.default_rng(52)
    meshes=[]
    def slab(name,outline,bottom,top,shade,rough=.02):
        a=np.array(outline,float)
        if np.sum(a[:,0]*np.roll(a[:,1],-1)-a[:,1]*np.roll(a[:,0],-1))<0:a=a[::-1]
        n=len(a);ctr=a.mean(0)
        points=[]
        for level,shrink in [(0,.91),(.13,1),(.84,1),(1,.91)]:
            for xy in a:
                x,y=ctr+(xy-ctr)*shrink
                lo=bottom(x,y);hi=top(x,y)
                z=lo+(hi-lo)*level
                if 0<level<1:
                    x,y=np.array([x,y])+rng.uniform(-rough,rough,2)
                    z+=rng.uniform(-rough/2,rough/2)
                points.append((x,y,z))
        faces=[]
        for j in range(n):
            k=(j+1)%n
            for start in (0,n,2*n):
                u,v=start+j,start+k
                faces.extend([(u,v,v+n),(u,v+n,u+n)])
            faces.extend([(4*n,k,j),(4*n+1,3*n+j,3*n+k)])
        points.extend([(*ctr,bottom(*ctr)),(*ctr,top(*ctr))])
        path=d/(name+'.obj')
        lines=['o '+name]+['v %.7f %.7f %.7f'%tuple(p) for p in points]
        for a,b,c in faces:
            v=np.array(points[b])-points[a];r=np.cross(v,np.array(points[c])-points[a])
            lines.append('vn %.7f %.7f %.7f'%tuple(r/np.linalg.norm(r)))
        for i,f in enumerate(faces,1):lines.append('f '+' '.join(f'{j+1}//{i}' for j in f))
        path.write_text('\n'.join(lines)+'\n')
        for kind in ('visual','collision'):
            block=ET.SubElement(link,kind,name=name+'_'+kind)
            mesh=ET.SubElement(ET.SubElement(block,'geometry'),'mesh')
            ET.SubElement(mesh,'uri').text=path.resolve().as_uri()
            if kind=='visual':
                mat=ET.SubElement(block,'material')
                for tag in ['ambient','diffuse']:
                    ET.SubElement(mat,tag).text=f'{shade*.97} {shade} {shade*1.04} 1'
                ET.SubElement(mat,'specular').text='0.03 0.03 0.03 1'
        meshes.append(np.array(points)[np.array(faces)])
    floor=lambda x,y:0.
    if num!=2:
        def piece(label,poly,lo,hi,shade):
            slab(f'ruin_{num}_{label}',poly,lo,hi,shade,.004)
        roof=lambda x,y:.55+.06*x-.035*y
        cap=lambda x,y:roof(x,y)+.18
        left=-.97 if num==1 else -.91
        right=.93 if num==1 else .85
        end=-.31 if num==1 else -.065
        inner=.287 if num==1 else .35
        piece('screen',[(left,inner),(end,inner),(end+.005,.445),(end-.13,.475),(left,.474)],floor,roof,.28)
        if num==1:piece('end',[(-1.02,-.53),(-.96,-.48),(-.956,.46),(-1.02,.42)],floor,roof,.255)
        piece('back',[(left,-.55),(right,-.54),(right,-.47),(left,-.47)],floor,roof,.31)
        piece('pier',[(.49,.36),(right,.36),(right,.46),(.55,.47)],floor,roof,.33)
        piece('ceiling',[(left,-.55),(right,-.54),(right,.46),(.54,.47),(.4,.26),(.28,.23),(.19,.33),(-.12,.47),(left,.48)],roof,cap,.365)
        piece('chip',[(-.71,-.25),(-.5,-.39),(.05,-.33),(.18,.03),(-.32,.28),(-.7,.22)],cap,lambda x,y:cap(x,y)+.17-.17*x,.26)
        piece('chip2',[(.24,-.42),(.6,-.48),(.78,-.19),(.53,.16),(.36,.12)],cap,lambda x,y:cap(x,y)+.15-.2*y,.32)
        x,y,z=local.T
        if (np.any((x<end+.015)&(y>=inner-.01)) or np.any((x>.48)&(y>=.35))
            or y.min()<=-.46 or np.min(roof(x,y)-z)<.04):raise ValueError('COVER_GAP')
        return np.concatenate(meshes),local
    base=lambda x,y:.48+.108*x+.042*y
    cap=lambda x,y:base(x,y)+.211
    slab('broken_panel',[(-1.45,-.41),(-1.25,-.55),(-.75,-.56),(-.23,-.53),(.27,-.58),(.66,-.51),(.62,-.29),(.53,-.21),(.58,-.13),(.51,.03),(.56,.17),(.42,.39),(.04,.455),(-.45,.447),(-.83,.42),(-1.32,.39),(-1.48,.13)],base,cap,.355)
    slab('fallen_block',[(-1.46,-.42),(-1.06,-.43),(-1,-.29),(-1.02,.28),(-1.31,.39),(-1.51,.12)],floor,base,.26)
    slab('side_wedge',[(.24,-.596),(.7,-.606),(.79,-.42),(.64,-.407),(.52,-.47),(.26,-.47)],floor,base,.31,.008)
    slab('front_break',[(-1.14,.31),(-.72,.29),(-.46,.31),(-.29,.40),(-.39,.464),(-.83,.475),(-1.29,.414)],floor,lambda x,y:base(x,y)-.36*(x+1.14),.29,.009)
    for i,(x,y,z,rx,ry) in enumerate([(-1.22,-.04,.23,.22,.25),(-.69,-.22,.19,.41,.24),(-.32,.13,.15,.31,.16),(.12,-.28,.115,.27,.16),(-.97,.17,.09,.16,.12),(.16,.02,.08,.10,.09)]):
        hull=[]
        for a in np.linspace(0,2*math.pi,8,endpoint=False):
            k=rng.uniform(.70,1.05)
            hull.append((x+k*rx*math.cos(a),y+k*ry*math.sin(a)))
        slab('fragment_'+str(i),hull,cap,lambda u,v:cap(u,v)+z*(1+.42*(u-x)/rx),.23+.04*(i%4),.009)
    # Loose rubble at both ends of the opening.
    for i,(x,y,z,rx,ry) in enumerate([(1.28,-.24,.44,.28,.31),(1.20,.14,.21,.19,.20),(1.56,.16,.13,.16,.17),(1.07,.38,.095,.13,.11),(-1.64,.12,.24,.24,.22),(-1.48,.38,.14,.15,.14),(-.27,.435,.135,.12,.055),(.54,.434,.095,.10,.067),(.76,.37,.07,.08,.065)]):
        hull=[]
        for a in np.linspace(0,2*math.pi,9,endpoint=False):
            k=rng.uniform(.73,1.05)
            hull.append((x+k*rx*math.cos(a),y+k*ry*math.sin(a)))
        slab('loose_'+str(i),hull,floor,lambda u,v:z*(1-.28*(u-x)/rx+.15*(v-y)/ry),.26+.035*(i%4),.004)
    # Conservative separation from the two supports and roof in the test model.
    x,y,z=local.T
    if np.min(base(x,y)-z)<.04 or x.min()<-.96 or y.min()<-.46 or np.any((x>.49)&(y<-.39)) or np.any((x<-.26)&(y>.275)):
        raise ValueError('BODY_CLEARANCE_CHECK')
    return np.concatenate(meshes),local
