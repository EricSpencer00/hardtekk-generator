"""Turn a measured track (measure.py + groove.py rows) into generator options: tempo, key, kick/sub lanes, roots, form.

  python spec.py measured.jsonl grooves.jsonl specs.jsonl

Render one with: node tools/remix_node.js out.wav --scratch 1 --set=bpm=.. --set=tonic=.. --set=roots=.. --set=groove=".." --set=arrangement=".."
"""
import json,sys,numpy as np
M={r['file']:r for r in map(json.loads,open(sys.argv[1]))}
def spec(g,m):
    lo,lv,ck=(np.array(g[k],float) for k in('low','level','click'))
    sub='';held=False
    for s in range(16):
        if lo[s]>=.35*lo.max(): sub+='x';held=True
        elif held and lv[s]>=.62*lv.max(): sub+='='
        else: sub+='.';held=False
    kick=''.join('x' if v>=.45*ck.max() else '.' for v in ck)
    r=[x for x in g['roots'] if x is not None]
    f=m['form']; q=[f[i:i+4].count('#')>=2 for i in range(0,len(f)-3,4)]; runs=[]
    for v in q:
        if runs and runs[-1][0]==v: runs[-1][1]+=4
        else: runs.append([v,4])
    a=[]
    for i,(v,n) in enumerate(runs):
        if v: a.append(f'drop:{n}')
        elif i==0: a.append(f'intro:{n}')
        elif i==len(runs)-1: a.append(f'outro:{n}')
        elif n>=12: a+= [f'break:{n-8}','build:8']
        else: a.append(f'break:{n}')
    return dict(file=g['file'],bpm=round(m['bpm'],2),tonic=m['key'],roots=','.join(str(x%12) for x in r),groove=f'{kick}|{sub}',arrangement=', '.join(a))
S=[spec(g,M[g['file']]) for g in map(json.loads,open(sys.argv[2]))]
with open(sys.argv[3],'w') as f: [f.write(json.dumps(s)+'\n') for s in S]
