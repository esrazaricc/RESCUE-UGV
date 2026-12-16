import numpy as np

def depth(tri,cam,aim,focal,shape):
    direction=aim-cam
    direction/=np.linalg.norm(direction)
    x=np.cross(direction,[0.,0.,1.])
    x/=np.linalg.norm(x)
    y=np.cross(direction,x)
    q=(tri-cam)@np.stack([x,y,direction],axis=1)
    H,W=shape
    out=np.zeros((H,W))
    q=q[q[:,:,2].min(1)>.01]
    q[:,:,:2]=q[:,:,:2]*focal/q[:,:,2:]+[W/2,H/2]
    q[:,:,2]=1/q[:,:,2]
    lo=np.maximum(0,np.floor(q[:,:,:2].min(1))).astype(int)
    hi=np.minimum([W,H],np.ceil(q[:,:,:2].max(1))).astype(int)
    for j in range(H):
        ids=np.where((lo[:,1]<=j)&(hi[:,1]>j)&(hi[:,0]>lo[:,0]))[0]
        if not len(ids):continue
        widths=hi[ids,0]-lo[ids,0]
        col=np.arange(widths.sum())+np.repeat(lo[ids,0]+widths-widths.cumsum(),widths)
        a,b,c=q[np.repeat(ids,widths)].transpose(1,0,2)
        dx=col+.5-a[:,0];dy=j+.5-a[:,1]
        b-=a;c-=a
        den=b[:,0]*c[:,1]-b[:,1]*c[:,0]
        den[abs(den)<1e-10]=np.nan
        u=(dx*c[:,1]-dy*c[:,0])/den
        v=(dy*b[:,0]-dx*b[:,1])/den
        ok=(u>=0)&(v>=0)&(u+v<=1)
        z=a[:,2]+u*b[:,2]+v*c[:,2]
        np.maximum.at(out[j],col[ok],z[ok])
    return out

def check(body,cover):
    results={}
    for name,cam,aim,f,shape in [
        ('high',[-1.4,4.,5.3],[-.18,0,.34],800*57/36,(540,800)),
        ('front',[0.,1.64,.36],[0.,0.,.36],160/np.tan(np.deg2rad(40)),(240,320))]:
        args=(np.array(cam),np.array(aim),f,shape)
        b=depth(body,*args);m=depth(cover,*args)
        results[name]=round(float((b>m).sum()/max((b>0).sum(),1)),4)
    return results
