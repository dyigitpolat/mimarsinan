""
import sys, json, multiprocessing as mp
from fastplan import *
from search import search
a,EV,NW,B=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); NS=[int(x) for x in sys.argv[5:]]
def one(N):
    n=Net(a,cores=N); wl=tuple(l for l in n.levels if all(n.keys[i] is not None for i in n.by[l])); own=[l for l in n.levels if l not in wl]; ot=sum(n.owned((l,))[0] for l in own); g=n.group(wl)
    out=[]
    for buf in (32768,None):
        base=n.tiles(wl,[1]*g['nk'])
        if base is None or base+ot>N: out.append(dict(arch=a,N=N,B=B,buf=buf,refused=f'one copy needs {base} + {ot} tiles')); continue
        r,c=search(n,wl,N-ot,buf,B,EV,lams=(0.0,))
        if not r: out.append(dict(arch=a,N=N,B=B,buf=buf,refused='buffer')); continue
        k=min(r,key=lambda c:(r[c][0],r[c][3])); P,pk,W,T=r[k]
        out.append(dict(arch=a,N=N,B=B,buf=buf,side='once',G=None,mode='copies',part=[list(wl)]+[[l] for l in own],copies={int(l):int(x) for l,x in zip(g['layer'],k) if l is not None},P=P+len(own),W=W,T=[T,ot],buf_need=pk,cross=0,written=0,wins=[('study',64,0,buf,0,0)]))
    return out
if __name__=='__main__':
    with mp.Pool(NW) as p: R=[x for o in p.imap(one,NS) for x in o]
    json.dump(R,open(B0/f'out/big_{a}_B{B}.json','w'),indent=0)
    for r in R: print({k:v for k,v in r.items() if k not in('part','wins')})
