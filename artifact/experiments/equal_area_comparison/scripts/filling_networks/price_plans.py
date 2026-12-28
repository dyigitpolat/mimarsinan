""
from lib import *
import multiprocessing as mp, contextlib, collections
SRC,OUT,NW=sys.argv[1],sys.argv[2],int(sys.argv[3]); FL=sys.argv[4] if len(sys.argv)>4 else ''
PR={}
def keys_of(r,buf):
    k={'layer_replication':True,'carry_buffer_bytes':buf}
    if r['mode']!='fill': k['layer_copies']={'allocation':'resident' if r['side']=='once' else 'group','copies':{str(a):int(b) for a,b in sorted(r['copies'].items(),key=lambda x:int(x[0]))}}
    if r['G']: k['wavefront_group_cores']=r['G']
    if r['B']>1: k['batch_pipeline_slots']=r['B']
    if r['P']*r['B']>8192: k['max_schedule_passes']=32768
    return k
def work(x):
    i,r=x; a=r['arch']
    if a not in PR: PR.clear(); PR[a]=Pricer(a)
    P=PR[a]; import mimarsinan.mapping.support.pipelined_multiplexing as PM
    if not hasattr(PM,'_level_plan_own'): PM._level_plan_own=PM._level_plan
    if r['mode']=='free':
        own={l for ls in r['part'][-1:] for l in ls}
        plan=[(ls[0] not in own,list(ls)) for ls in r['part']]
        PM._level_plan=lambda *a_,**k_: [(w,list(l)) for w,l in plan]
    else: PM._level_plan=PM._level_plan_own
    buf=32768 if r['buf_need']<=32768 else int(math.ceil(r['buf_need']/1024)*1024)
    chips=sorted({w[0] for w in r['wins']}); P.chips=('study','g22') if r['B']==1 else ('study',)
    ks=[k for k in KS if k%r['B']==0]; need=ks
    q=P.price(keys_of(r,buf),cores=r.get('N',242),ks=need); PM._level_plan=PM._level_plan_own
    s=q['k'].get(f"study|{ks[-1]}",{}); q['plan']=i; q['buf']=buf
    if s and 'passes' in s:
        W=(s['write'] or 0)*ks[-1]; q['check']=dict(P=s['passes']==round(r['P']*r['B']) if r['B']>1 else s['passes']==r['P'],written=s['written']==r['written'],need=abs(q['peak_B']-r['buf_need'])<1.01,W=abs(W-(r['W'] if r['side']=='rewrite' else 0))/max(r['W'],1)<0.05)
        q['seen']=dict(P=s['passes'],written=s['written'],need=q['peak_B'],W=W)
    return q
if __name__=='__main__':
    L=json.load(open(SRC)); T=[(i,r) for i,r in enumerate(L) if (not FL or eval(FL,{},dict(r=r)))]; SZ={'R34':3,'R18':2,'R10':1}; T.sort(key=lambda x:(-x[1]['B'],-SZ[x[1]['arch'][:3]],x[1]['arch'],x[0])); t0=time.time(); R=[]

    ch=1 if any(r['B']>1 for i,r in T) else max(1,min(8,len(T)//(2*NW)+1))
    with mp.Pool(NW) as pool:
        for n,q in enumerate(pool.imap_unordered(work,T,chunksize=ch)):
            R.append(q); open(OUT+'.part','a').write(json.dumps(q,default=str)+'\n')
            if n%40==0: print(n+1,len(T),round(time.time()-t0),flush=True)
    R.sort(key=lambda q:q['plan']); json.dump(R,open(OUT,'w'),default=str)
    bad=[(q['plan'],q.get('refusal') or q.get('error') or q.get('check'),q.get('seen')) for q in R if q.get('refusal') or q.get('error') or not all(q.get('check',{0:False}).values())]
    print('priced',len(R),'wall',round(time.time()-t0),'cpu',round(sum(q.get('wall') or 0 for q in R)),'mismatch or refused',len(bad)); [print(b) for b in bad[:20]]
