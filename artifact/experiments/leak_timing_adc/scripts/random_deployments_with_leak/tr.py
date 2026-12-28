import sys, torch, traceback; torch.set_num_threads(1)
from dataclasses import replace
from mimarsinan.certification.randomized import runner as R, executors as ex
from mimarsinan.certification.randomized.arms import ARMS
from mimarsinan.certification.randomized.cost_draws import platform_constraints
from mimarsinan.certification.randomized.leaking.declared import drawn_leak
arm=ARMS['on_leak_step']; s=2216
inst=R.instance_for(s,arm); cons=platform_constraints(R.targeted_declaration(s,arm),hardware_bias=inst.hardware_bias)
for leak in (drawn_leak(arm.leak,R.stratum_seed(s,arm)),None):
    ref=R.reference(inst,arm,leak); ir,m=R.deployment(inst,cons,s,arm,leak=leak)
    print('leak',leak,[ (l.name,l.width,l.sources) for l in inst.network.layers])
    try:
        nodes=ex.run_nodes(m,inst,leak=leak); print(R.compare(ref.ir,ref.nodes,ir,nodes))
    except Exception: traceback.print_exc()
