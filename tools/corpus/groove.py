"""Per-16th transcription of the drop's low end: onset strength, level, pitch relative to the bar's root; click and noise bands too.

  python groove.py measured.jsonl AUDIO_DIR grooves.jsonl
"""
import sys,json,os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import measure as M, numpy as np
from scipy.signal import butter,sosfiltfilt
from multiprocessing import Pool
SR=44100
def env(y,lo,hi,ms):
    b=sosfiltfilt(butter(4,[lo,hi],"bp",fs=SR,output="sos"),y); w=int(ms*SR/1000); return b,np.sqrt(np.convolve(b*b,np.ones(w)/w,"same"))
def f0(s,lo=30,hi=200):
    s=s[::8]; sr=SR/8; s=s-s.mean(); n=len(s); best=[]
    l=np.arange(int(sr/hi),int(sr/lo)+1); l=l[l<n*.7]
    c=np.array([np.dot(s[:-k],s[k:])/np.sqrt(np.dot(s[:-k],s[:-k])*np.dot(s[k:],s[k:])+1e-12) for k in l]); m=c.max()
    if m<.7: return np.nan
    for i in range(1,len(c)-1):
        if c[i]>=c[i-1] and c[i]>=c[i+1] and c[i]>.9*m: return sr/l[i]
    return np.nan
def go(a):
    p,r=a
    try:
        y=M.load(p).mean(1); B=60/r["bpm"]; q=B/4
        lo,el=env(y,30,170,12); _,em=env(y,250,2000,6); _,ec=env(y,1500,6000,6); _,eh=env(y,7000,15000,6)
        k=8; t0=max(0,r["drop"]*4*B-2*B); t1=min(len(y)/SR-.2,t0+(4*k+2)*B); 
        E=lambda e,t: np.interp(np.atleast_1d(t)*SR,np.arange(len(e)),e)
        rise=lambda e,t: np.maximum(0,np.max([E(e,t+d) for d in(.012,.02,.03)],0)-np.min([E(e,t+d) for d in(-.03,-.02,-.012)],0))
        # beat phase: where the click+low rise together, searched over one beat
        ph=np.arange(0,B,.003); n=int((t1-t0)/B)-1
        rl=rise(el,(t0+ph[:,None]+np.arange(n)*B).ravel()).reshape(len(ph),-1).mean(1); rm=rise(em,(t0+ph[:,None]+np.arange(n)*B).ravel()).reshape(len(ph),-1).mean(1)
        o=ph[np.argmax(rl/rl.max()+rm/rm.max())]
        # the beat is where the click is: a sub hit alone must not claim it
        cd=lambda c: np.abs((ph-c+B/2)%B-B/2)<.025                    # a sub's rise can trail its 16th by 20 ms
        ck=[rm[cd((o+j*q)%B)].max() for j in range(4)]; j=int(np.argmax(ck))
        if ck[j]>1.4*ck[0]: m=np.where(cd((o+j*q)%B),rm,-1); o=float(np.median(ph[m>.9*m.max()])) if np.ptp(ph[m>.9*m.max()])<.06 else float(ph[m.argmax()])
        sn=rise(ec,t0+o+np.arange(n)*B); o+=B*int(np.argmax([sn[(j+1)%4::4].mean()+sn[(j+3)%4::4].mean()-sn[j::4].mean()-sn[(j+2)%4::4].mean() for j in range(4)]))
        nb=int((t1-t0-o)/(4*B)); st=t0+o+np.arange(nb*16)*q
        out={}
        for nme,e in(("low",el),("click",em),("snare",ec),("hat",eh)):
            v=rise(e,st).reshape(nb,16); out[nme]=(np.median(v,0)/(np.percentile(e[int(t0*SR):int(t1*SR)],95)+1e-9)).round(3).tolist()
        lv=E(el,(st+q*.5)).reshape(nb,16); out["level"]=(np.median(lv,0)/lv.max()).round(3).tolist()
        P=np.array([f0(lo[int((t+.012)*SR):int((t+max(q,.08))*SR)]) for t in st]).reshape(nb,16); midi=12*np.log2(P/440)+69
        root=np.nanmedian(midi,1,keepdims=True); rel=midi-root
        with np.errstate(all="ignore"): out["pitch"]=[None if v!=v else round(float(v),1) for v in np.nanmedian(rel,0)]
        out["roots"]=[None if v!=v else round(float(v)) for v in root[:,0]]
        return dict(file=r["file"],bpm=r["bpm"],**out)
    except Exception as e: return dict(file=r["file"],error=repr(e))
if __name__=="__main__":
    _,inp,dirn,outp=sys.argv; R=[json.loads(l) for l in open(inp)]
    import warnings; warnings.filterwarnings("ignore")
    with Pool(4) as pool, open(outp,"w") as f:
        for r in pool.imap(go,[(os.path.join(dirn,r["file"]),r) for r in R]): f.write(json.dumps(r)+"\n")
