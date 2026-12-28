import sys, json, collections, time, torch
torch.set_num_threads(1)
from mimarsinan.certification.randomized import runner as R
from mimarsinan.certification.randomized.instance import *
arm, sem, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized import program as PR
ins=[0]; bal=PR.balance_cycle_windows
def counted(*a,**k): ins[0]=bal(*a,**k); return ins[0]
PR.balance_cycle_windows=counted
c=collections.Counter(); t=time.time(); seed=start-1; ks=collections.Counter(); det=collections.Counter()
while c['accepted']<N and seed-start<20*N:
    seed+=1
    if sem!='any' and R.semantics_for(seed, ARMS[arm])!=sem: continue
    v=R.run_instance(seed,arm); c[v.outcome]+=1
    if v.outcome in ('equal','counterexample','vacuous'):
        c['accepted']+=1; c['with_relays']+=ins[0]>0; ks[str(v.leak)]+=1
        for k in ('multipass','carried','coalesced','split'): c[k]+=getattr(v,k)
        c['windows']+=v.windows; c['mismatches']+=v.mismatches; c['net_windows']+=v.network_windows; c['net_mismatch']+=v.network_mismatches>0
        if v.outcome=='counterexample' and ARMS[arm].changes_a_field: c['control_'+R.run_instance(seed,arm,control=True).outcome]+=1
    else: det[v.detail[:150]]+=1
print(json.dumps(dict(arm=arm,semantics=sem,seeds=seed+1-start,**c,leaks=dict(ks),wall=round(time.time()-t,1))))
if '-v' in sys.argv: print(det.most_common(6))
