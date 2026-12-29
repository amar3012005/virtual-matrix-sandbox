import sys; sys.argv=["x","frames/rehearsal_29/ep_501028/frames","32","32","385","262"]
exec(open("experiments/offline.py").read().split("c0,n0=fit")[0])
def f(q,pred,wp):
    rng=0; m0=q.mean(0); c=m0+m0/np.linalg.norm(m0)*.02
    for _ in range(3):
        w=wp*np.sqrt(len(q)); c=least_squares(lambda x:np.r_[np.linalg.norm(q-x,axis=1)-.033,w*(x-pred)],c,loss="soft_l1",f_scale=.002).x; k=abs(np.linalg.norm(q-c,axis=1)-.033)<.004; q=q[k] if k.sum()>50 else q
    return c
for fr in (30,32,35):
    o=ob(fr); dd,P,_,_=pc.cloud(o); ch=pc.chroma(np.load(o["rgb_npy"])); m=(np.linalg.norm(ch-col,axis=-1)<.05)&(dd>.1)&(dd<.6); q=P[m]; full=f(q,q.mean(0),0); print("frame",fr,len(q),"r-res",(np.linalg.norm(q-full,axis=1)-.033).std())
    for name,ax,sg in (("left kept",0,1),("low kept",1,-1)):
        for fk in (.5,.35,.25,.15,.08):
            t=np.quantile(sg*q[:,ax],fk); s=q[sg*q[:,ax]<t]
            bad=full+np.array([.01,0,0]); print("  ",name,fk,len(s),"err mm",(1000*(f(s,full,0)-full)).round(1),"with 10mm-wrong prior",(1000*(f(s,bad,.004)-full)).round(1))
