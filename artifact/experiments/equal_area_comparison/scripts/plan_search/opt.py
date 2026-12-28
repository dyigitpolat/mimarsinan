""
import sys, json, time, itertools, math
from fastplan import *
arch=sys.argv[1]; N=int(sys.argv[2]); EVALS=int(sys.argv[3]); TAG=sys.argv[4]; FREE='free' in sys.argv; STARTS=6
B=[int(a[2:]) for a in sys.argv if a.startswith('B=')]; B=B[0] if B else 1
BUFS=[32768,None]; net=Net(arch,cores=N); t0=time.time()
CH={'study':dict(tp=0.0879120879+0.465, tb=0.3434065934e-3, pw=17.3e-3, ew=0.3252e-3, eb=1.0e-3, ek=0.65e-3),
    'g22':dict(tp=1.465, tb=0.08, pw=17.1e-3, ew=0.1604e-3, eb=1.0e-3, ek=0.32e-3)}

DR=39.0e-3
KS=(1,16,64)
class G:
    def __init__(s,levels):
        s.levels=levels; s.g=g=net.group(levels); n=g['n']; s.cap=[int(x) if l is not None else 1 for x,l in zip(n,g['layer'])]; s.fam=[]; seen=set()
        for T in sorted({-(-int(x)//r) for x in n for r in range(1,int(x)+1)},reverse=True):
            c=tuple(min(cp,-(-int(x)//T)) for x,cp in zip(n,s.cap))
            if c not in seen: seen.add(c); s.fam.append(c)
        f=net.fill(levels); s.fillc=f
    def area(s,c): return float((s.g['cells']*np.array(c)).sum())
    def fits(s,c,room):
        if s.area(c)/(256*64)>room: return False
        t=net.tiles(s.levels,c); return t is not None and t<=room
    def e(s,c): P,pk=net.run(s.levels,c,B); return P/B,pk/2,s.area(c)/2
def cost(ch,K,obj,P,W,rw,cross=0.0):
    x=CH[ch]; t=P*x['tp']+(W/K*x['tb'] if rw else 0); e=P*x['eb']+t*(x['pw']+(DR if rw else 0))+(W/K*x['ew']+cross*x['ek'] if rw else 0)
    return t if obj=='t' else e if obj=='e' else t+10*e
def search(gr,room,ch,K,obj,buf,rw,cnt):
    def val(c):
        cnt[0]+=1; P,pk,W=gr.e(c); return None if buf and pk>buf else cost(ch,K,obj,P,W,rw)
    st=[]
    for c in gr.fam:
        if gr.area(c)/(256*64)>room: continue
        v=val(c)
        if v is not None and gr.fits(c,room): st.append((v,c))
    if not st: return None
    st.sort(); best=st[0]; L=len(best[1]); idx=[i for i in range(L) if gr.cap[i]>1]; each=EVALS//STARTS
    for v,c in st[:STARTS]:
        used=0
        while used<each:
            mv=[c[:i]+(c[i]+d,)+c[i+1:] for i in idx for d in (1,-1) if 1<=c[i]+d<=gr.cap[i]]
            for i in idx:
                for j in idx:
                    if i!=j and c[i]<gr.cap[i] and c[j]>1: y=list(c); y[i]+=1; y[j]-=1; mv.append(tuple(y))
            sc=[]
            for y in mv[:each-used]:
                if gr.area(y)/(256*64)>room: continue
                w=val(y); used+=1
                if w is not None and w<v-1e-9: sc.append((w,y))
            sc.sort(); ok=next(((w,y) for w,y in sc if gr.fits(y,room)),None)
            if ok is None: break
            v,c=ok
        if v<best[0]: best=(v,c)
    return best
GR={}
def grp(ls):
    if ls not in GR: GR[ls]=G(ls)
    return GR[ls]
def record(q,gc,side,ch,K,obj,buf,sel,waves,owned,ev,mode='copies'):
    ot=sum(net.owned(ls)[0] for ls in owned); W=sum(net.owned(ls)[1] for ls in owned)/2; op=len(owned); P=op; pk=0; T=[]; cop={}
    for x,c in zip(waves,sel):
        p_,k_,w_=x.e(c); P+=p_; W+=w_; pk=max(pk,k_); T.append(net.tiles(x.levels,c))
        for l,r in zip(x.g['layer'],c):
            if l is not None: cop[int(l)]=int(r)
    rw=side=='rewrite'; cross=net.crossing(q)/2
    if rw and sum(T)+ot<=N: return None
    if not rw and sum(T)+ot>N: return None
    x=CH[ch]
    return dict(arch=arch,N=N,B=B,side=side,chip=ch,K=K,obj=obj,buf=buf,mode=mode,G=gc,part=[list(ls) for w,ls in q],copies=cop,passes=P,written=(len(waves)+op) if rw else 0,tiles=T,owned=ot,W=W,peak=pk,cross=cross,
                t=P*x['tp']+(W/K*x['tb'] if rw else 0),score=cost(ch,K,obj,P,W,rw,cross),evals=ev)
out=[]; eff={}
parts={}
for g in [None]+list(range(1,N)):
    q=net.partition(g)
    if q is not None: parts.setdefault(q,g)
if not FREE:
  for q,gc in parts.items():
    waves=[grp(ls) for w,ls in q if w]; owned=[ls for w,ls in q if not w]; ot=sum(net.owned(ls)[0] for ls in owned)
    base=sum(net.tiles(x.levels,[1]*x.g['nk']) for x in waves)+ot
    sides=(['once'] if len(waves)==1 and base<=N else [])+(['rewrite'] if base>N or len(waves)>1 else [])
    for side in sides:
      rw=side=='rewrite'
      for ch in (('study','g22') if N==242 and B==1 else ('study',)):
        for K in KS:
          if (not rw and K!=64) or K%B: continue
          for obj in ('t','e','m'):
            for buf in BUFS:
              cnt=[0]; sel=[search(x,N if rw else N-ot,ch,K,obj,buf,rw,cnt) for x in waves]
              eff.setdefault(side,[]).append(cnt[0]/len(waves))
              if None in sel: continue
              r=record(q,gc,side,ch,K,obj,buf,[s[1] for s in sel],waves,owned,cnt[0]);
              if r: out.append(r)
              if rw:
                f=record(q,gc,side,ch,K,obj,buf,[x.fillc for x in waves],waves,owned,0,'fill')
                if f and not (buf and f['peak']>buf): out.append(f)
else:
  wl=[l for l in net.levels if all(net.keys[i] is not None for i in net.by[l])]; own=[l for l in net.levels if l not in wl]; n=len(wl)
  rng=[(a,b) for a in range(n) for b in range(a+1,n+1) if net.tiles(tuple(wl[a:b]),[1]*net.group(tuple(wl[a:b]))['nk']) is not None]
  for ch in ('study',):
    for K in KS:
      for obj in ('t','e'):
        for buf in BUFS:
          bst={}; cnt=[0]
          for a,b in rng:
            r=search(grp(tuple(wl[a:b])),N,ch,K,obj,buf,True,cnt)
            if r is None: continue
            c=r[0]
            if obj=='e':
              q=((True,tuple(wl[a:b])),(True,tuple(wl[b:]+own))); q=tuple((w,l) for w,l in q if l)
              gof=set(q[0][1]); later=set(l for l in net.levels if l>wl[b-1]); last=set()
              for i,pr in enumerate(net.prod):
                if net.lv[i] in later: last|={p_ for p_ in pr if net.lv[p_] in gof}
              c+=sum(int(net.specs[p_].output_count) for p_ in last)/2*CH[ch]['ek']
            bst[(a,b)]=(c,r[1])
          dp={0:(0.0,())}
          for b in range(1,n+1):
            o=[(dp[a][0]+bst[(a,b)][0],dp[a][1]+((a,b),)) for a in range(b) if a in dp and (a,b) in bst]
            if o: dp[b]=min(o)
          if n not in dp: continue
          cuts=dp[n][1]; q=tuple((True,tuple(wl[a:b])) for a,b in cuts)+tuple((False,(l,)) for l in own); waves=[grp(ls) for w,ls in q if w]
          eff.setdefault('rewrite',[]).append(cnt[0]/len(rng))
          r=record(q,None,'rewrite',ch,K,obj,buf,[bst[c][1] for c in cuts],waves,[ls for w,ls in q if not w],cnt[0],'free')
          if r: out.append(r)
key=lambda r:(r['side'],r['chip'],r['K'],r['obj'],str(r['buf'])); keep=[]
for k,gr in itertools.groupby(sorted(out,key=key),key=key): keep+=sorted(gr,key=lambda r:r['score'])[:3]
json.dump(dict(arch=arch,N=N,B=B,evals=EVALS,partitions=len(parts),effort={k:dict(searches=len(v),evals_per_group=sum(v)/len(v)) for k,v in eff.items()},cand=keep,wall=time.time()-t0),open(B0/f'out/cand_{TAG}_{arch}_{N}_B{B}.json','w'),indent=0)
print(arch,N,'B',B,'partitions',len(parts),'cands',len(out),'kept',len(keep),{k:round(sum(v)/len(v)) for k,v in eff.items()},'wall',round(time.time()-t0,1))
for k,gr in itertools.groupby(keep,key=key):
    r=min(gr,key=lambda r:r['score'])
    if r['chip']=='study' and r['obj'] in('t','e'): print('  ',r['side'],'K',r['K'],r['obj'],'buf',r['buf'],r['mode'],'G',r['G'],'P',round(r['passes'],1),'W',r['written'],round(r['W']/1e6,2),'MB peak',r['peak'],'t',round(r['t'],1),'score',round(r['score'],2),'T',r['tiles'],[len(l) for l in r['part']],list(r['copies'].values()))
