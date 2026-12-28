""
import json, sys, math, hashlib, time
from pathlib import Path
P=Path(__file__).resolve().parent; TH=Path('records/revision/replication_pricing'); PAIRS=Path('records/06_build/headline_v46_pairs')
sys.path[:0]=[str(P/'price/scripts'),str(PAIRS)]; import analyze as A; from pairs_stats import paired, pooled_sd
from widths import width_of, channels
f3=lambda x: None if x is None else float(f'{x:.4g}'); r2=lambda x: None if x is None else round(x,2); J=lambda p: json.loads(Path(p).read_text())

S0=J(P/'train/seed0.json')['rows']; FILL={r['arch']:r['dev_teacher'] for r in S0}; G=J(P/'train/gains_R10-s128_224_256_256.json'); PICK='R10-s128_224_256_256'
for a,c in FILL.items(): A.ACC[a]=c/50
WX=dict(A.WX,k097='x97/128',k044='x44/128'); N={'R10':'ResNet-10','R18':'ResNet-18','R34':'ResNet-34'}
name=lambda a: N[a[:3]]+' '+(WX[a[4:]] if a[4:] in WX else '('+', '.join(a[5:].split('_'))+')'); POOL=set(J(TH/'out/lanes.json'))
SEEDS={'with_teacher':dict(G['counts']['with_teacher']),'without_teacher':dict(G['counts']['without_teacher'])}
for a in ('R18-w035','R10-w050'): SEEDS['with_teacher'][a]=[J(PAIRS/f's{s}/runs/Q-{a}-b4444/result.json')['qat_val_correct'] for s in range(1,6)]
SAME=G['counts']['with_teacher_same_environment']; POOLED=pooled_sd(SEEDS['with_teacher'])
def noise(hi,lo):
    ""
    d=A.ACC[hi]-A.ACC[lo]
    if hi==lo: return dict(seed0_pp=0.0,same_network=True)
    T=SEEDS['with_teacher']; both=hi in T and lo in T; q=paired([x-y for x,y in zip(T[hi],T[lo])]) if both else None; se=q['sd_pp'] if both else math.sqrt(2)*POOLED['sd_images']/50
    o=dict(seed0_pp=r2(d),seed0_standard_error_pp=r2(se),seed0_below_its_standard_error=abs(d)<se)
    if both:
        o['five_seeds']=dict(mean_pp=r2(q['mean_pp']),sd_pp=r2(q['sd_pp']),standard_error_pp=r2(q['se_pp']),lower95_pp=r2(q['lower_pp']),below_its_standard_error=abs(q['mean_pp'])<q['se_pp'])
        for k,T2 in (('same_environment',SAME),('without_teacher',SEEDS['without_teacher'])):
            if hi in T2 and lo in T2: z=paired([x-y for x,y in zip(T2[hi],T2[lo])]); o['five_seeds'][k]=dict(mean_pp=r2(z['mean_pp']),sd_pp=r2(z['sd_pp']),lower95_pp=r2(z['lower_pp']),below_its_standard_error=abs(z['mean_pp'])<z['se_pp'])
    return o

A.LANES=dict(J(P/'price/out/lanes.json'),**J(TH/'out/lanes.json')); MY=P/'price'
def load(root,src,chip='study'): A.B0=root; return A.rows(chip,src)
def once(n,chip='study'): return [r for r in load(MY,((f'plans_o13n{n}',f'priced_o13n{n}'),),chip) if r['side']=='once']
RW=[r for r in load(TH,(('plans_B1','priced_B1'),('plans_BP','priced_BP')))+load(MY,(('plans_rwBP','priced_rwBP'),)) if r['side']=='rewrite']; ON=once(242)
RG=[r for r in load(TH,(('plans_B1','priced_B1'),),'g22') if r['side']=='rewrite']; OG=once(242,'g22')
assert {r['arch'] for r in RW}==POOL and len({r['arch'] for r in ON})==13
BATCH=(1,16,64); READ={'main':((1,),('key',)),'with the batch pipeline':((1,4,16),('key',)),'with a partition key (rewriting only)':((1,),('key','free')),'with the batch pipeline and a partition key':((1,4,16),('key','free'))}
STORE={'one':'one device','eight':'eight devices','one, never asleep':'one device, never asleep'}
def cost(r,x,store,wait=False):
    if x=='time': return r['t'] if not wait or r['side']=='once' else r['t']+r['C']/A.STORES[STORE[store]]['bw']*1e6
    e=A.E(r,STORE[store]); return e if not wait or r['side']=='once' else e+(r['stat']/r['t']+A.STORES[STORE[store]]['rest'])*r['C']/A.STORES[STORE[store]]['bw']*1e6
def best(R,K,Bs,parts,x,store,wait=False,buf=32768):
    ""
    o={}; y='energy' if x=='time' else 'time'
    for r in R:
        if r['K']!=K or r['B'] not in Bs or K%r['B'] or (r['side']=='rewrite' and r['part'] not in parts) or (buf and r['need']>buf): continue
        k=(round(cost(r,x,store,wait),3),cost(r,y,store,wait),r['written'])
        if r['arch'] not in o or k<o[r['arch']][0]: o[r['arch']]=(k,r)
    return {a:v[1] for a,v in o.items()}
def front(B,x,store,wait=False,acc=None):
    out=[]; b=-1; acc=acc or A.ACC
    for a,r in sorted(B.items(),key=lambda v:(round(cost(v[1],x,store,wait),3),-acc[v[0]])):
        if acc[a]>b+1e-9: out.append(r); b=acc[a]
    return out
def point(r,x,store,wait=False,acc=None):
    return dict(network=name(r['arch']),arch=r['arch'],accuracy=r2((acc or A.ACC)[r['arch']]),time_us=f3(cost(r,'time',store,wait)),energy_uJ=f3(cost(r,'energy',store,wait)),passes=f3(r['P']),writing_passes=r['written'] if r['side']=='rewrite' else 0,inputs_per_run=r['B'],buffer_need_B=round(r['need']),cores_per_group=r['tiles'],
        five_seed_mean=r2(sum(SEEDS['with_teacher'][r['arch']])/250) if r['arch'] in SEEDS['with_teacher'] else None,plan=[r['src'],r['plan']])
def read(o,w,x,store,wait=False,acc=None):
    ""
    ac=acc or A.ACC; c=lambda r: cost(r,x,store,wait); top=lambda F,lim: max([r for r in F if c(r)<=lim+1e-5],key=lambda r:ac[r['arch']],default=None); un='time_us' if x=='time' else 'energy_uJ'; d=dict(gain_at_equal_cost=[],loss_at_equal_cost=[],ratio_at_equal_accuracy=[],ratio_at_equal_accuracy_other_way=[],steps=[])
    for F,H,k in ((o,w,'gain_at_equal_cost'),(w,o,'loss_at_equal_cost')):
        for r in F:
            q=top(H,c(r)); d[k].append({un:f3(c(r)),'at':name(r['arch']),'accuracy':r2(ac[r['arch']]),'other_side':name(q['arch']) if q else 'none at this cost','difference':noise(q['arch'],r['arch']) if q else None})
    for F,H,k in ((o,w,'ratio_at_equal_accuracy'),(w,o,'ratio_at_equal_accuracy_other_way')):
        for r in F:
            q=min([z for z in H if ac[z['arch']]>=ac[r['arch']]-1e-9],key=c,default=None); s=noise(r['arch'],q['arch']) if q else None
            near=min([z for z in H if ac[z['arch']]>=ac[r['arch']]-(noise(r['arch'],z['arch']).get('seed0_standard_error_pp') or 0)-1e-9],key=c,default=None)
            d[k].append({'at':name(r['arch']),'accuracy':r2(ac[r['arch']]),un:f3(c(r)),'other_side':name(q['arch']) if q else 'none this accurate','other_'+un:f3(c(q)) if q else None,'ratio':f3(c(q)/c(r)) if q else None,'margin':noise(q['arch'],r['arch']) if q else None,'cheapest_within_one_standard_error':dict(network=name(near['arch']),ratio=f3(c(near)/c(r)),margin=noise(near['arch'],r['arch'])) if near else None})
    B=sorted({round(c(r),6) for r in o+w})
    for i,b in enumerate(B):
        p,q=top(o,b),top(w,b); g=None if not p or not q else ac[q['arch']]-ac[p['arch']]
        d['steps'].append(dict(from_=f3(b),to=f3(B[i+1]) if i+1<len(B) else None,load_once=name(p['arch']) if p else None,rewriting=name(q['arch']) if q else None,gap_pp=r2(g),
            leader='load-once' if not q or (g is not None and g<-1e-9) else 'rewriting' if not p or g>1e-9 else 'equal',within_noise=None if g is None else bool(noise(q['arch'],p['arch']).get('seed0_below_its_standard_error',True))))
    m=[]
    for s in d['steps']:
        if m and m[-1]['leader']==s['leader']: m[-1]['to']=s['to']; m[-1]['gaps_pp'].append(s['gap_pp']); m[-1]['all_within_noise']&=bool(s['within_noise'])
        else: m.append(dict(leader=s['leader'],from_=s['from_'],to=s['to'],gaps_pp=[s['gap_pp']],all_within_noise=bool(s['within_noise'])))
    d['dominance']=m; d['crossings']=[x_['from_'] for x_ in m[1:]]; return d
def study(R,O,Bs,parts,K,store,wait=False,buf=32768,full=True,acc=None,only=None):
    out={}
    for x in ('time','energy'):
        bo,bw=best(O,K,Bs,parts,x,store,wait,buf),best(R,K,Bs,parts,x,store,wait,buf)
        if only: bo={a:r for a,r in bo.items() if a in only}; bw={a:r for a,r in bw.items() if a in only}
        fo,fw=front(bo,x,store,wait,acc),front(bw,x,store,wait,acc); d=read(fo,fw,x,store,wait,acc)
        if full: out[x]=dict(load_once=dict(front=[point(r,x,store,wait,acc) for r in fo],off_the_front=[point(r,x,store,wait,acc) for r in bo.values() if r not in fo]),rewriting=dict(front=[point(r,x,store,wait,acc) for r in fw],off_the_front=[point(r,x,store,wait,acc) for r in bw.values() if r not in fw]),read_off=d)
        else: out[x]=dict(load_once=[(name(r['arch']),f3(cost(r,x,store,wait))) for r in fo],rewriting=[(name(r['arch']),f3(cost(r,x,store,wait))) for r in fw],dominance=d['dominance'],gain_at_equal_cost=[(g['at'],g['other_side'],g['difference'] and g['difference']['seed0_pp']) for g in d['gain_at_equal_cost']],ratio_at_equal_accuracy=[(g['at'],g['other_side'],g['ratio']) for g in d['ratio_at_equal_accuracy']])
    return out
TB=0.3434065934e-3
def port():
    ""
    pk=A.ACC[PICK]; out={}
    def lead(K,w,lim,acc): return any(r['arch'] and A.ACC[r['arch']]>acc+1e-9 and r['K']==K and r['part']=='key' and r['B']==1 and r['need']<=32768 and r['t']+r['W']*(w-TB)<=lim for r in RW)
    for K in (16,64):
        o=best(ON,K,(1,),('key',),'time','one'); d={}
        for n,a in (('ResNet-18 x1/2','R18-w050'),(name(PICK),PICK)):
            t=o[a]['t']; ac=A.ACC[a]
            if not lead(K,TB,t,ac): d[n]=None; continue
            lo,hi=TB,1.
            for _ in range(60):
                m=(lo*hi)**.5
                if lead(K,m,t,ac): lo=m
                else: hi=m
            d[n]=dict(load_once_time_us=f3(t),write_time_ns_per_byte=f3(lo*1e3),times_the_study_tile=f3(lo/TB))
        out[f'K{K}']=d
    return dict(study_tile_ns_per_byte=f3(TB*1e3),generic_22nm_ns_per_byte=80,generic_22nm_fast_end_ns_per_byte=4,largest_write_time_at_which_a_more_accurate_rewriting_network_is_no_slower_than=out)
def card(r): return dict(network=name(r['arch']),accuracy_seed0=r2(A.ACC[r['arch']]),time_us=f3(r['t']),energy_uJ=f3(A.E(r)),passes=f3(r['P']),writing_passes=r['written'] if r['side']=='rewrite' else 0)
def harder():
    b={r['arch']:r['P'] for r in J(MY/'out/plans_o13n242.json') if r['B']==1 and r['buf_need']<=32768}; h={r['arch']:r['P'] for r in J(MY/'out/plans_harder.json')}
    return {name(a):dict(main=b[a],harder=h[a]) for a in b if h[a]<b[a]}
def shapes():
    ""
    for r in J(MY/'out/plans_shapes.json'): A.ACC.setdefault(r['arch'],float('nan'))
    R=[r for r in load(MY,(('plans_shapes','priced_shapes'),)) if r['K']==64]; from tileform import weights; o=[]; best1=max(A.ACC[r['arch']] for r in ON)
    F={(K,x,s):front(best(RW,K,(1,),('key',),x,s),x,s) for K in (16,64) for x in ('time','energy') for s in ('one','eight')}
    for r in R:
        ch=channels(width_of(r['arch'][4:])); q=dict(network=name(r['arch']),channels=ch,share_of_weight_bits=round(weights(r['arch'][:3],ch)/(242*16384),3),cores=r['tiles'],copies=max(r['copies'].values()),passes=r['P'],time_us=f3(r['t']),energy_uJ=f3(A.E(r)),accuracy_needed={})
        for (K,x,s),f in F.items():
            t=[z for z in f if cost(z,x,s)<=cost(r,x,s)]; q['accuracy_needed'][f'K{K}, {x}, {s}']=r2(max((A.ACC[z['arch']] for z in t),default=None)) if t else None
        o.append(q)
    c={}
    for (K,x,s) in F: v=[q['accuracy_needed'][f'K{K}, {x}, {s}'] for q in o]; c[f'K{K}, {x}, {s}']=dict(shapes=len(v),need_more_than_the_best_trained_load_once_network=sum(z is not None and z>best1 for z in v),need_at_most_that=sum(z is not None and z<=best1 for z in v),rewriting_has_nothing_that_cheap=sum(z is None for z in v))
    return dict(note='per depth and per count of cores the shape with the most weights (scripts/shape_list.py), searched and priced like every other load-once design; no accuracy is known',best_trained_load_once_accuracy=r2(best1),summary=c,time_range_us=[f3(min(r['t'] for r in R)),f3(max(r['t'] for r in R))],energy_range_uJ=[f3(min(A.E(r) for r in R)),f3(max(A.E(r) for r in R))],shapes=sorted(o,key=lambda q:q['time_us']))
if __name__=='__main__':
    fr={rd:{f'K{K}':{s:study(RW,ON,Bs,parts,K,s) for s in ('one','eight')} for K in BATCH} for rd,(Bs,parts) in READ.items()}
    five={a:sum(v)/250 for a,v in SEEDS['with_teacher'].items()}; means={rd:{f'K{K}':{s:study(RW,ON,Bs,parts,K,s,acc=five,only=set(five)) for s in ('one','eight')} for K in BATCH} for rd,(Bs,parts) in list(READ.items())[:2]}
    at={}; V=lambda O,R=RW,**k: {f'K{K}':study(R,O,(1,),('key',),K,k.get('store','one'),k.get('wait',False),k.get('buf',32768),full=False) for K in BATCH}
    at['0 as printed']=V(ON); at['kept values wait for the DRAM, one device']=V(ON,wait=True); at['the DRAM never sleeps']=V(ON,store='one, never asleep')
    at['load-once chip larger by the DRAM interface: 260 cores (quarter port, one x16 device)']=V(once(260)); at['load-once chip larger by the DRAM interface: 314 cores (one x64 port, eight devices)']=V(once(314),store='eight')
    at['load-once layers may share cores (upper bound: 30 more cores, 272)']=V(once(272)); at['load-once buffer without a limit']=V(ON,buf=None)
    at['all of these together, one device: 314 cores (18 for the quarter port and 30 for core sharing make 290), kept values wait']=V(once(314),wait=True); at['all of these together, eight devices: 344 cores, kept values wait']=V(once(344),store='eight',wait=True)
    at['generic 22 nm chip (slow program port, 80 ns per byte)']=V(OG,RG); at['generic 22 nm chip, fast end of its program port (4 ns per byte), time only']={K:{'time':v['time']} for K,v in V(OG,[dict(r,t=r['t']-r['W']*(80e-3-4e-3)) for r in RG]).items()}
    X=J(MY/'out/attack_plans.json'); at['write port']=port(); at['load-once side searched harder (8 seeds, 8,000 evaluations)']=dict(changed_plans=harder()); SH=shapes()
    out=dict(package='filling_networks, fronts',made=time.strftime('%Y-%m-%d %H:%M:%S %Z'),rules=dict(file='AMENDMENT2.md',sha256=hashlib.sha256((P/'AMENDMENT2.md').read_bytes()).hexdigest(),sealed=(P/'AMENDMENT2.sha256').read_text().split('\n')[0]),
      status_of_prices='toolchain estimates of tree 967f6b31 on the 45 nm study tile, plus the DRAM idle term; accuracy: development split, seed 0, quantized with the teacher',sides=dict(load_once='13 networks that 242 cores hold at once, eight of them shaped or resized for this chip (filling_networks), five of the pool',rewriting='the 48-network pool only, at its 11 shapes with 4-bit weights; no shaped network is added, which favours the load-once side'),
      noise=dict(pooled_seed_SD_of_a_network_pp=r2(POOLED['sd_images']/50),degrees_of_freedom=POOLED['df'],standard_error_of_a_seed0_difference_without_paired_seeds_pp=r2(math.sqrt(2)*POOLED['sd_images']/50),networks_with_five_seeds=sorted(name(a) for a in SEEDS['with_teacher'])),
      fronts=fr,fronts_of_five_seed_means=means,attack=dict(priced=at,plans_the_search_cannot_express=X,untrained_shapes=SH))
    m=fr['main']['K64']; sd=lambda a: r2(math.sqrt(sum((x-sum(v)/len(v))**2 for x in v)/(len(v)-1))/50) if (v:=SEEDS['with_teacher'].get(a)) else None
    def pts(side,x,s): return [dict(network=q['network'],accuracy=q['accuracy'],x=q['time_us'] if x=='time' else q['energy_uJ'],on_front=k=='front',five_seed_mean=q['five_seed_mean'],five_seed_SD_pp=sd(q['arch'])) for k in ('front','off_the_front') for q in m[s][x][side][k]]
    out['figure_batch_64']=dict(note='two panels, batch 64, main reading; accuracy: development split, seed 0, teacher; draw the fronts as steps (a network holds from its cost upward)',units=dict(time='us per inference',energy='uJ per inference',accuracy='%'),panels=[dict(panel='a',axis='time',load_once=pts('load_once','time','one'),rewriting=pts('rewriting','time','one'),crossings_us=m['one']['time']['read_off']['crossings'],dominance=m['one']['time']['read_off']['dominance']),
        dict(panel='b',axis='energy',load_once=pts('load_once','energy','one'),rewriting_one_DRAM_device=pts('rewriting','energy','one'),rewriting_eight_DRAM_devices=pts('rewriting','energy','eight'),crossings_uJ=dict(one_device=m['one']['energy']['read_off']['crossings'],eight_devices=m['eight']['energy']['read_off']['crossings']))])
    pt=lambda R,a,x: best(R,64,(1,),('key',),x,'one')[a]; o=pt(ON,PICK,'time'); f=pt(RW,'R18-w100','time'); e=pt(RW,'R18-w071','energy'); q1,q2=noise('R18-w100',PICK)['five_seeds'],noise('R18-w071',PICK)['five_seeds']; lead=[z for z in means['main']['K64']['one']['time']['read_off']['dominance'] if z['leader']=='rewriting'][-1]['from_']; eb=[z for z in m['one']['energy']['read_off']['dominance'] if z['leader']=='rewriting'][0]['from_']; H=pt(ON,'R18-w050','time')
    g22=[z for z in at['generic 22 nm chip (slow program port, 80 ns per byte)']['K64']['time']['dominance'] if z['leader']=='rewriting'][0]['from_']/1e3
    nums=dict(once=card(o),x1=card(f),x07=card(e),x1_time_ratio=f3(f['t']/o['t']),x1_energy_ratio=f3(A.E(f)/A.E(o)),x07_time_ratio=f3(e['t']/o['t']),x07_energy_ratio=f3(A.E(e)/A.E(o)),x1_gain=q1,x07_gain=q2,rewriting_leads_in_time_from_us=lead,load_once_leads_in_energy_below_uJ=eb,write_port=at['write port'])
    out['abstract']=dict(sentence=f"On the same 242 cores (256 x 64, 4-bit weights), rewriting the weights once per batch of 64 images makes networks usable that are more accurate, at every time budget from {lead:.0f} us per inference upward, than every one of 13 trained networks that the chip can hold at once, eight of them resized or shaped to fill it: against the most accurate of these, full-width ResNet-18 gains {q1['mean_pp']:.1f} pp (five seeds, one-sided 95% lower bound {q1['lower95_pp']:.1f} pp) in {f['t']/o['t']:.2f} times the time at {A.E(f)/A.E(o):.1f} times the energy, and ResNet-18 x1/sqrt2 is equally accurate ({q2['mean_pp']:+.2f} pp, standard error {q2['standard_error_pp']:.2f} pp) in {e['t']/o['t']:.2f} times the time with {A.E(e)/A.E(o):.2f} times the energy.",
        must_stand_beside=f"Below about {eb:.0f} uJ per inference (one DRAM device; {[z for z in m['eight']['energy']['read_off']['dominance'] if z['leader']=='rewriting'][0]['from_']:.0f} uJ with eight) the network that is loaded once wins, at batch 1 it wins up to {[z for z in fr['main']['K1']['one']['time']['read_off']['dominance'] if z['leader']=='rewriting'][0]['from_']/1e3:.1f} ms per inference, and the time advantage rests on the study tile's write port ({at['write port']['study_tile_ns_per_byte']:.2f} ns per byte): on the generic 22 nm chip with its slow port (80 ns per byte) loading once leads up to {g22:.1f} ms per inference.",numbers=nums,basis='development split; the five-seed gains use the records with the teacher; time and energy are toolchain estimates')
    json.dump(out,open(P/'price/out/fronts_core.json','w'),indent=1)
    print('written',P/'price/out/fronts_core.json')
