"""Measure hardtekk tracks: tempo, 16-step grid profile, kick shape, bass, tone, form. Same code for references and renders.

  python measure.py out.jsonl track1.m4a track2.wav ...      (needs ffmpeg, numpy, scipy)
"""
import sys,os,json,subprocess
for v in("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
import numpy as np
from scipy.signal import butter,sosfiltfilt,stft
from multiprocessing import Pool
SR=44100
OCT=[31.25,62.5,125,250,500,1000,2000,4000,8000,16000]
MAJ=np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88]);MIN=np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.34,3.17])
def load(p):
    r=subprocess.run(["ffmpeg","-v","error","-i",p,"-ac","2","-ar",str(SR),"-f","f32le","-"],capture_output=True)
    return np.frombuffer(r.stdout,dtype=np.float32).reshape(-1,2).astype(np.float64)
def lufs(p):
    r=subprocess.run(["ffmpeg","-nostats","-i",p,"-af","ebur128","-f","null","-"],capture_output=True,text=True).stderr
    L=[l for l in r.splitlines() if l.strip().startswith("I:")]; R=[l for l in r.splitlines() if l.strip().startswith("LRA:")]
    return float(L[-1].split()[1]),float(R[-1].split()[1])
def measure(p):
    x=load(p); y=x.mean(1); dur=len(y)/SR
    H=256; f,t,Z=stft(y,SR,nperseg=1024,noverlap=1024-H,padded=False); P=np.abs(Z)**2; fr=SR/H
    def flux(lo,hi):
        b=(f>=lo)&(f<hi); L=np.log1p(1e4*P[b]); d=np.maximum(0,np.diff(L,axis=1,prepend=L[:,:1])).sum(0); return d/(d.mean()+1e-9)
    FL,FM,FH=flux(30,160),flux(160,2000),flux(5000,16000); F=FL+FM+0.5*FH; F=F-F.mean(); n=len(F); T=np.arange(n)/fr
    # tempo: periodicity at beat, 8th and 16th over the track in 20 s windows (tolerates cuts between sections)
    w=int(20*fr); wins=[(a,min(n,a+w)) for a in range(0,max(1,n-w//2),w)]
    def sc(b,arr=F):
        s=0
        for a,e in wins:
            tt=T[a:e]; s+=sum(k*abs(np.dot(arr[a:e],np.exp(-2j*np.pi*b/60*m*tt))) for m,k in((1,1),(2,.8),(4,.8)))
        return s
    g=np.arange(140,212,.5); s=np.array([sc(b) for b in g]); b0=g[s.argmax()]
    g2=np.arange(b0-.6,b0+.6,.04); bpm=float(g2[np.argmax([sc(b) for b in g2])]); conf=float(s.max()/np.median(s))
    B=60/bpm
    low=sosfiltfilt(butter(4,[28,160],"bp",fs=SR,output="sos"),y); BL=int(round(4*B*SR))
    nb=len(y)//BL
    rl=np.array([np.sqrt(np.mean(low[i*BL:(i+1)*BL]**2)) for i in range(nb)]); rf=np.array([np.sqrt(np.mean(y[i*BL:(i+1)*BL]**2)) for i in range(nb)])
    k=min(8,nb); st=int(np.argmax(np.convolve(rl,np.ones(k),"valid"))); t0=st*4*B; t1=t0+k*4*B     # loudest-low 8 bars = the drop
    i0,i1=int(t0*fr),int(t1*fr)
    # phase within the beat: mid flux (kick knock, clap) + low flux
    ph=np.arange(0,B,.002); def_=lambda arr,o,per: np.interp(np.arange(t0+o,t1-.02,per),T,arr).mean()
    ps=np.array([def_(FM,o,B)+def_(FL,o,B) for o in ph]); o=float(ph[ps.argmax()])
    # beats → bar phase from clap/snare band: strongest pair; steps
    def steps(arr,o4): return [float(max(np.interp(np.arange(t0+o4+s*B/4,t1-.03,4*B)[:,None]+np.array([-.01,-.005,0,.005,.01]),T,arr).max(1).mean(),0)) for s in range(16)]
    snare=flux(1500,6000); sb=[def_(snare,o+j*B,4*B) for j in range(4)]; j=int(np.argmax([sb[(a+1)%4]+sb[(a+3)%4]-sb[a]-sb[(a+2)%4]for a in range(4)])); o4=o+j*B
    prof={k:steps(a,o4) for k,a in(("low",FL),("mid",FM),("high",FH))}
    # low-band level through the beat (24 points): where sound sits
    env=np.sqrt(np.convolve(low**2,np.ones(441)/441,"same")); bt=np.arange(t0+o,t1-B,B)
    be=np.array([[env[int((b+q*B/24)*SR)] for q in range(24)] for b in bt if b+B<dur]); bev=(np.median(be,0)/(np.median(be,0).max()+1e-9))
    # kick/bass pitch via autocorr of low band over windows in beat
    def f0(a,L=.085):
        s=low[int(a*SR):int((a+L)*SR)]; s=s[::6]; sr=SR/6
        if len(s)<100: return np.nan
        s=s-s.mean(); N=len(s); lags=np.arange(int(sr/170),min(int(sr/33),N//2+60)); c=[np.dot(s[:-l],s[l:])/np.sqrt(np.dot(s[:-l],s[:-l])*np.dot(s[l:],s[l:])+1e-12) for l in lags]; c=np.array(c)
        m=c.max()
        if m<.6: return np.nan
        pk=[i for i in range(1,len(c)-1) if c[i]>=c[i-1] and c[i]>=c[i+1] and c[i]>.88*m]; return float(sr/lags[pk[0]]) if pk else np.nan
    kf=[f0(b+.06) for b in bt]; of=[f0(b+B/2+.02) for b in bt]; pairs=[(a,b) for a,b in zip(kf,of) if a==a and b==b]
    nt=[round(12*np.log2(a/440)+69) for a in kf if a==a]; ch=float(np.mean(np.diff(nt)!=0)) if len(nt)>3 else None
    iv=float(np.median([12*np.log2(b/a) for a,b in pairs])) if len(pairs)>5 else None
    # tone in the drop
    seg=y[int(t0*SR):int(t1*SR)]; ff,_,S=stft(seg,SR,nperseg=8192); PS=(np.abs(S)**2).mean(1); ob=np.array([10*np.log10(PS[(ff>=c/2**.5)&(ff<c*2**.5)].sum()+1e-20) for c in OCT]); ob-=ob.max()
    side=(x[:,0]-x[:,1])/2; sg=side[int(t0*SR):int(t1*SR)]; width=float(np.sqrt((sg**2).mean()/((seg**2).mean()+1e-12)))
    crest=float(20*np.log10(np.abs(seg).max()/np.sqrt((seg**2).mean())))
    # key
    kb=(ff>=110)&(ff<2000); pc=np.zeros(12); np.add.at(pc,np.round(12*np.log2(ff[kb]/440)+69).astype(int)%12,PS[kb]**.5)
    kc=[(np.corrcoef(np.roll(pc,-r),pf)[0,1],r,m) for r in range(12) for pf,m in((MAJ,"major"),(MIN,"minor"))]; ky=max(kc)
    # form: a bar is "on" when its low band is within 7 dB of the drop's
    on=rl>rl[st:st+k].mean()*10**(-7/20); onb="".join("#" if v else "." for v in on); runs=[];a=0
    for i in range(1,nb+1):
        if i==nb or on[i]!=on[a]: runs.append((bool(on[a]),a,i-a)); a=i
    big=[r for r in runs if r[0] and r[2]>=4]
    L,LRA=lufs(p)
    return dict(file=os.path.basename(p),dur=dur,bpm=bpm,conf=conf,bars=nb,drop=st,prof=prof,beat_low=bev.tolist(),kick_hz=float(np.nanmedian(kf)) if np.isfinite(kf).any() else None,off_iv=iv,note_change=ch,voiced=len(nt)/max(1,len(bt)),
      oct=ob.tolist(),width=width,crest=crest,lufs=L,lra=LRA,key=int(ky[1]),mode=ky[2],form=onb,first=big[0][1] if big else None,ndrops=len(big),droplen=float(np.median([r[2] for r in big])) if big else None,on_frac=float(on.mean()))
def safe(p):
    try: return measure(p)
    except Exception as e: return dict(file=os.path.basename(p),error=repr(e))
if __name__=="__main__":
    with Pool(4) as pool, open(sys.argv[1],"w") as fo:
        for r in pool.imap_unordered(safe,sys.argv[2:]): fo.write(json.dumps(r)+"\n"); fo.flush()
