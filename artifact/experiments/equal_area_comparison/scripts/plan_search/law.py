""
import json, numpy as np
from pathlib import Path
B0=Path('records/revision/replication_pricing')
def load(plans='plans_B1',priced='priced_B1'):
    L=json.load(open(B0/f'out/{plans}.json')); R=json.load(open(B0/f'out/{priced}.json')); return [(L[q['plan']],q) for q in R if q.get('k')]
def fit(chip='study',rows=None):
    rows=rows or load(); A=[];y=[];T=[];yt=[]; arch=sorted({r['arch'] for r,q in rows}); ia={a:i for i,a in enumerate(arch)}; meta=[]
    for r,q in rows:
        for K in (1,16,64):
            s=q['k'].get(f'{chip}|{K}')
            if not s or not s.get('t') or not s.get('e'): continue
            W=(s['write'] or 0); one=[0]*len(arch); one[ia[r['arch']]]=1; on=(q['carry']['onchip_out_bytes']+q['carry']['onchip_in_bytes'])/8
            buf=q['buf']; t=s['t'][1]*1e6; T.append([r['P'],W]+one); yt.append(t)
            A.append([r['P'],(s['carry_in']+s['carry_out']),on*ebuf(buf,chip),t,W]+one); y.append(s['e'][1]*1e3); meta.append((r,q,K))
    T,yt,A,y=map(np.array,(T,yt,A,y)); ct,_,_,_=np.linalg.lstsq(T,yt,rcond=None); ce,_,_,_=np.linalg.lstsq(A/np.abs(A).max(0),y,rcond=None); ce=ce/np.abs(A).max(0)
    return dict(arch=arch,ct=ct,ce=ce,rt=np.abs(T@ct-yt).max(),re=np.abs(A@ce-y).max(),n=len(y))
def ebuf(b,chip='study'):
    r=[(8192,1.25),(32768,2.5),(1048576,12.5)]
    for (a,x),(c,z) in zip(r,r[1:]):
        if b<=c: v=x*(b/a)**(np.log(z/x)/np.log(c/a)); break
    return v*(22/45 if chip=='g22' else 1)
if __name__=='__main__':
    for c in ('study','g22'):
        f=fit(c); print(c,'plans',f['n'],'max residual t us',f['rt'],'E uJ',f['re']); print(' tp,tb',f['ct'][:2],' eP,ec,buf,pstat,ew',f['ce'][:5]); print(' t0',dict(zip(f['arch'],f['ct'][2:].round(3)))); print(' e0',dict(zip(f['arch'],f['ce'][5:].round(3))))
