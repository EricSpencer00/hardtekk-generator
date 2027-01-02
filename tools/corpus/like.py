"""Does each recreation sound like ITS original's groove? Compared on: tempo, kick+sub per 16th (hits and levels), low note.

  python like.py ref_measured.jsonl ref_grooves.jsonl render_measured.jsonl render_grooves.jsonl     (files named alike)
"""
import json,sys,numpy as np
def L(p): return {r['file'].rsplit('.',1)[0]:r for r in map(json.loads,open(p)) if 'error' not in r}
def vec(g):
    lo=np.array(g['low'],float); lv=np.array(g['level'],float); z=lambda v:(v-v.mean())/(v.std()+1e-9)
    return np.concatenate([z(lo),z(lv)])
M,G=L(sys.argv[1]),L(sys.argv[2])
for tag in ['recreations']:
    m,g=L(sys.argv[3]),L(sys.argv[4]); K=[k for k in G if k in g]; V=np.array([vec(G[k]) for k in K]); 
    # the bar's downbeat is ambiguous in a 1-beat loop: allow shifts by whole beats
    def sim(a,B): 
        best=-np.ones(len(B))
        for s in range(0,16,4): b=np.concatenate([np.roll(a[:16],s),np.roll(a[16:],s)]); best=np.maximum(best,B@b/len(b))
        return best
    own=[];rank=[];oth=[]
    for i,k in enumerate(K):
        s=sim(vec(g[k]),V); own.append(s[i]); rank.append(int((s>s[i]).sum())+1); oth.append(np.median(np.delete(s,i)))
    be=[abs(m[k]['bpm']-M[k]['bpm']) for k in K]
    md=lambda r:[x for x in r['roots'] if x is not None]
    nt=[]
    for k in K:
        a,b=md(G[k]),md(g[k])
        if a and b: d=abs((np.median(a)-np.median(b)+6)%12-6); nt.append(d<=1)
    own=np.array(own);rank=np.array(rank)
    print(f'{tag}: n={len(K)} tempo within 0.5 BPM {np.mean(np.array(be)<.5):.0%} | low note within 1 st {np.mean(nt):.0%} | groove corr with own original: median {np.median(own):.2f} (>0.8: {np.mean(own>.8):.0%}, <0.5: {np.mean(own<.5):.0%}); with others {np.median(oth):.2f} | own original ranked top1 {np.mean(rank==1):.0%} top5 {np.mean(rank<=5):.0%} top10 {np.mean(rank<=10):.0%} median rank {np.median(rank):.0f}')
