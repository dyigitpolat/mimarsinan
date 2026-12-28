""
import sys, pickle, json, itertools
from fastplan import *
import os
NC=int(os.environ.get('NC','242'))
OUT,TAG=sys.argv[1],sys.argv[2]; ARCHS=sys.argv[3:]
MUS_ENV=os.environ.get('MUS'); BUFS=(32768,) if os.environ.get('ONEBUF') else (32768,None); CHS=('study',) if os.environ.get('ONEBUF') else ('study','g22')
CH={'study':dict(tp=0.0879120879+0.465, tb=0.3434065934e-3, pw=5.2e-3+NC*50e-6, ew=0.3252e-3, eb=1.0e-3, ek=0.65e-3),
    'g22':dict(tp=1.465, tb=0.08, pw=5e-3+NC*50e-6, ew=0.1604e-3, eb=1.0e-3, ek=0.32e-3)}
DR=39.0e-3; MUS=tuple(map(float,MUS_ENV.split(','))) if MUS_ENV else (0,.03,.1,.3,1,3,10,1e6)
def te(ch,K,P,W,cross,rw):
    x=CH[ch]; t=P*x['tp']+(W/K*x['tb'] if rw else 0); e=P*x['eb']+t*(x['pw']+(DR if rw else 0))+(W/K*x['ew']+cross*x['ek'] if rw else 0); return t,e
plans={}
def add(r):
    k=json.dumps([r['arch'],r['B'],r['buf_need']>32768,r['part'],r['copies'],r['mode'],r['G']]);
    if k not in plans: plans[k]=r; r['wins']=[]
    plans[k]['wins'].append(r.pop('win') if r is not plans[k] else r.pop('win'))
for a in ARCHS:
    n=Net(a,cores=NC); wl=[l for l in n.levels if all(n.keys[i] is not None for i in n.by[l])]; own=[l for l in n.levels if l not in wl]
    ot=sum(n.owned((l,))[0] for l in own); ow=sum(n.owned((l,))[1] for l in own)/2; parts={}
    for g in [None]+list(range(1,NC)):
        q=n.partition(g)
        if q is not None and all(w or all(l in own for l in ls) for w,ls in q): parts.setdefault(tuple(ls for w,ls in q if w),g)
    lastread={}
    for i,pr in enumerate(n.prod):
        for q in pr: lastread[q]=max(lastread.get(q,-1),n.lv[i])
    def out_after(lo,hi):
        return sum(int(n.specs[q].output_count) for q,l in lastread.items() if lo<=n.lv[q]<=hi and l>hi)/2
    oa={}
    for B in (1,4,16):
        f=B0/f'out/arch_{OUT}_{a}_B{B}.pkl'
        if not f.exists(): continue
        A=pickle.load(open(f,'rb'))['groups']
        for buf in BUFS:
            for ch in CHS:
                for K in (1,16,64):
                    if K%B: continue
                    for mu in MUS:
                        J=lambda P,W,c,rw: (lambda x:x[0]+mu*x[1] if mu<1e5 else x[1])(te(ch,K,P,W,c,rw))

                        g=A.get((tuple(wl),'once'))
                        if g and g['arch'][buf]:
                            c=min(g['arch'][buf],key=lambda c:J(g['arch'][buf][c][0],0,0,False)); P,pk,W,T=g['arch'][buf][c]
                            add(dict(arch=a,side='once',B=B,G=None,mode='copies',part=[wl]+[[l] for l in own],copies={int(l):int(r) for l,r in zip(n.group(tuple(wl))['layer'],c) if l is not None},N=NC,P=P+len(own),W=W+ow,T=[T,ot],buf_need=pk,cross=out_after(wl[0],wl[-1]),written=0,win=(ch,K,mu,buf,*te(ch,K,P+len(own),0,0,False))))

                        def groupbest(ls,mode):
                            v=A.get((ls,'group'));
                            if v is None: return None
                            if ls not in oa: oa[ls]=out_after(ls[0],ls[-1])
                            if mode=='fill':
                                fc,(P,pk,W,T)=v['fill']
                                return None if T is None or (buf and pk>buf) else (J(P,W,oa[ls],True),fc,P,W,T,pk,oa[ls])
                            r=v['arch'][buf]
                            if not r: return None
                            c=min(r,key=lambda c:J(r[c][0],r[c][2],oa[ls],True)); P,pk,W,T=r[c]; return (J(P,W,oa[ls],True),c,P,W,T,pk,oa[ls])
                        cache={}
                        def gb(ls,mode='copies'):
                            if (ls,mode) not in cache: cache[(ls,mode)]=groupbest(ls,mode)
                            return cache[(ls,mode)]
                        def emit(q,G,mode,sel,label):
                            P=sum(s[2] for s in sel)+len(own); W=sum(s[3] for s in sel)+ow; T=[s[4] for s in sel]+[ot]; cr=sum(s[6] for s in sel)
                            if sum(T)<=NC: return None
                            t,e=te(ch,K,P,W,cr,True); cop={}
                            for ls,s in zip(q,sel):
                                for l,r in zip(n.group(ls)['layer'],s[1]):
                                    if l is not None: cop[int(l)]=int(r)
                            return (t+mu*e if mu<1e5 else e),dict(arch=a,side='rewrite',N=NC,B=B,G=G,mode=mode,label=label,part=[list(x) for x in q]+[[l] for l in own],copies=cop,P=P,W=W,T=T,buf_need=max(s[5] for s in sel),cross=cr,written=len(sel)+len(own),win=(ch,K,mu,buf,t,e))
                        cand=[]
                        for q,G in parts.items():
                            for mode in ('copies','fill'):
                                sel=[gb(ls,mode) for ls in q]
                                if None in sel: continue
                                r=emit(q,G,mode,sel,'key')
                                if r: cand.append(r)
                        if cand: add(min(cand,key=lambda r:r[0])[1])
                        if ch=='study' or mu in (0,1e6):
                            m=len(wl); dp={0:(0.0,())}
                            for j in range(1,m+1):
                                o=[(dp[i][0]+gb(tuple(wl[i:j]))[0],dp[i][1]+(tuple(wl[i:j]),)) for i in range(j) if i in dp and gb(tuple(wl[i:j])) is not None]
                                if o: dp[j]=min(o)
                            if m in dp:
                                r=emit(dp[m][1],None,'free',[gb(ls) for ls in dp[m][1]],'free')
                                if r: add(r[1])
L=list(plans.values()); json.dump(L,open(B0/f'out/plans_{TAG}.json','w'),indent=0); print(len(L),'plans')
best={}
for r in L:
    for w in r['wins']:
        ch,K,mu,buf,t,e=w; k=(ch,r['side']+('' if r['side']=='once' else ':'+r.get('label','')),K,buf,mu,r['arch']); v=t if mu<1e5 else e
        if k not in best or v<best[k][0]: best[k]=(v,r,w)
for k in sorted(best,key=str):
    if k[0]=='study' and k[4] in (0,1e6): v,r,w=best[k]; print(k,'B',r['B'],r['mode'],'G',r['G'],'P',round(r['P'],1),'W',r['written'],round(r['W']/1e6,2),'need',r['buf_need'],'cross',r['cross'],'t',round(w[4],1),'e+',round(w[5],1),'T',r['T'])
