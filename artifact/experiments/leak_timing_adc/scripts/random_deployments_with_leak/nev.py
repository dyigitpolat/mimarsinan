import sys, tempfile, json, time, collections, torch, os
torch.set_num_threads(1)
from mimarsinan.certification.randomized import runner as R, executors as ex
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized.cost_draws import platform_constraints
from mimarsinan.certification.randomized.leaking.declared import drawn_leak
from mimarsinan.common.refusal import ToolchainRefusal
def main():
    arm=ARMS[sys.argv[1]]; N=int(sys.argv[2]); seed=int(sys.argv[3])-1; c=collections.Counter(); t=time.time(); L=collections.Counter()
    while c['programs']<N:
        seed+=1
        if R.semantics_for(seed,arm)!='streamed_lif': continue
        inst=R.instance_for(seed,arm); leak=drawn_leak(arm.leak,R.stratum_seed(seed,arm))
        cons=platform_constraints(R.targeted_declaration(seed,arm),hardware_bias=inst.hardware_bias)
        try: ir,m=R.deployment(inst,cons,seed,arm,leak=leak)
        except ToolchainRefusal: c['refused']+=1; continue
        with tempfile.TemporaryDirectory() as d:
            so=os.dup(1); nul=os.open('/dev/null',1); os.dup2(nul,1)
            try: nev,_=ex.run_nevresim_nodes(m,inst,d,leak=leak)
            finally: os.dup2(so,1)
        hcm=ex.run_nodes(m,inst,leak=leak)
        c['programs']+=1; L[str((leak.form,leak.amount)) if leak else None]+=1
        c['stages']+=sum(s.kind=='neural' for s in m.stages)
        bad=0
        for k,v in nev.items(): c['windows']+=v.numel(); bad+=int((v!=hcm[k]).sum())
        c['differing_windows']+=bad; c['differing_programs']+=bad>0
    print(json.dumps(dict(arm=arm.id,first=int(sys.argv[3]),next=seed+1,**c,leaks=dict(L),wall=round(time.time()-t,1))))
if __name__=='__main__': main()
