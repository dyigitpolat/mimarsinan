""
import random, numpy as np
LAMS=(0.0,1e-5,4e-5,1.7e-4,7e-4,3.4e-3,1.1e-2)
def search(net,levels,room,buf,B,evals,seed=1,lams=LAMS):
    g=net.group(levels); n=[int(x) for x in g['n']]; cap=[x if l is not None else 1 for x,l in zip(n,g['layer'])]; cells=[int(x) for x in g['cells']]; L=len(n)
    idx=[i for i in range(L) if cap[i]>1]; ev={}; cnt=[0]; rnd=random.Random(seed)
    def E(c):
        cnt[0]+=1
        if c not in ev:
            P,pk=net.run(levels,c,B); ev[c]=(P/B,pk/2,sum(a*b for a,b in zip(cells,c))/2)
        return ev[c]
    area=lambda c:sum(a*b for a,b in zip(cells,c))/16384.
    def fits(c):
        if area(c)>room: return False
        t=net.tiles(levels,c); return t is not None and t<=room
    fam=[];seen=set()
    for T in sorted({-(-x//r) for x in n for r in range(1,x+1)},reverse=True):
        c=tuple(min(cp,-(-x//T)) for x,cp in zip(n,cap))
        if c not in seen: seen.add(c); fam.append(c)
    fam=[c for c in fam if area(c)<=room]; arch={}
    def keep(c): P,pk,W=E(c); arch[c]=(P,pk,W,net.tiles(levels,c))
    ok0=[c for c in fam if fits(c) and not (buf and E(c)[1]>buf)]
    for c in ok0: keep(c)
    if not ok0:
        return arch,cnt[0]
    for lam in lams:
        J=lambda c:E(c)[0]+lam*E(c)[2]; stop=cnt[0]+evals
        best=min(ok0,key=J); cur=best
        def descend(c):
            v=J(c)
            while cnt[0]<stop:
                mv=[c[:i]+(c[i]+d,)+c[i+1:] for i in idx for d in (1,-1) if 1<=c[i]+d<=cap[i]]
                pr=[(i,j) for i in idx for j in idx if i!=j and c[i]<cap[i] and c[j]>1]; rnd.shuffle(pr)
                for i,j in pr[:60]: y=list(c); y[i]+=1; y[j]-=1; mv.append(tuple(y))
                sc=[]
                for y in mv:
                    if cnt[0]>=stop: break
                    if area(y)>room: continue
                    e=E(y)
                    if buf and e[1]>buf: continue
                    w=e[0]+lam*e[2]
                    if w<v-1e-9: sc.append((w,y))
                sc.sort(); nx=None
                for w,y in sc[:12]:
                    if fits(y): nx=(w,y); break
                if nx is None: return c
                v,c=nx; keep(c)
            return c
        best=descend(best); keep(best); idle=0
        while cnt[0]<stop and idx:
            y=list(best)
            for _ in range(rnd.randint(2,5)):
                i=rnd.choice(idx); y[i]=max(1,min(cap[i],y[i]+rnd.choice((-2,-1,-1,1,1,2))))
            y=tuple(y); tries=0
            while (area(y)>room or not fits(y) or (buf and E(y)[1]>buf)) and tries<30:
                k=[i for i in idx if y[i]>1]
                if not k: break
                i=rnd.choice(k); y=y[:i]+(y[i]-1,)+y[i+1:]; tries+=1
            if area(y)>room or not fits(y) or (buf and E(y)[1]>buf): cnt[0]+=1; continue
            z=descend(y)
            if J(z)<J(best)-1e-9 and fits(z): best=z; keep(z)
    P=sorted(arch.items(),key=lambda kv:(kv[1][0],kv[1][2])); out={}; bw=1e99
    for c,v in P:
        if v[2]<bw-1e-9: out[c]=v; bw=v[2]
    return out,cnt[0]
