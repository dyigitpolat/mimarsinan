""
import json, pickle, shutil, sys, time
from pathlib import Path
import numpy as np, torch
P=Path("records/revision/multiplier_width"); E2E=Path("records/e2e"); D=E2E/"driver"; sys.path.insert(0,str(D)); sys.path.insert(0,str(D/'harness_copy')); torch.set_num_threads(1)
m,cfgp,fused,mult,n=sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); tag=f"{m}_{mult}"
import mimarsinan, common, e01_provider, e2e_members, harvest, inventory
print('tree',Path(mimarsinan.__file__).parents[2],flush=True)
from mimarsinan.pipelining.session import PipelineSession
from mimarsinan.torch_mapping.value_parity.value_program import fp64_identity_program
cfg=json.loads(cfgp.read_text()); cfg['platform_constraints']['readout_law']['mult_bits']=mult
w=P/'tmp'/f'derive_{tag}'; shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); cfg.update(generated_files_path=str(w),experiment_name=tag); (w/'config.json').write_text(json.dumps(cfg,indent=1))
t=time.time(); pipe=PipelineSession.from_config(cfg).pipeline; pipe.run(stop_step="Model Configuration")
pc=pipe.cache.get('Model Configuration.platform_constraints_resolved'); assert pc['readout_law']['mult_bits']==mult
step=next(s for k,s in pipe.steps if k=="Soft Core Mapping"); o=torch.load(fused,map_location='cpu',weights_only=False); model=o[0] if isinstance(o,tuple) else o
g=step.derive_law_ir(model,pc); print('derived',round(time.time()-t),flush=True)
pickle.dump(g,open(P/'out'/f'ir_{tag}.pickle','wb'),protocol=5)
from mimarsinan.mapping.ir import NeuralCore
L=[c.readout_law for c in g.nodes if isinstance(c,NeuralCore) and c.readout_law is not None]; add=[l for l in L if hasattr(l,'operand_m') and (l.operand_m!=0).any()]
print('cores',len(L),'with a sum',len(add),'fewest bits of M0 there',min((int(l.m0.max()).bit_length() for l in add),default=None),'elsewhere',min(int(l.m0.max()).bit_length() for l in L if not (hasattr(l,'operand_m') and (l.operand_m!=0).any())),flush=True)
x,_=harvest.e01_inputs(inventory.member(m)); x=x[:n].double(); f=fp64_identity_program(g)
with torch.no_grad(): out=torch.cat([f(x[i:i+32]) for i in range(0,n,32)]).numpy()
np.save(P/'out'/f'derive_{tag}_{n}.npy',out)
r=E2E/f'records/wi2/{m}/harness_logits_fp64.npy'; rec=dict(member=m,mult=mult,images=n)
if r.exists():
    ref=np.load(r)[:n]; d=np.abs(out-ref); rec.update(classes_equal=int((out.argmax(1)==ref.argmax(1)).sum()),median=float(np.median(d)),max=float(d.max()),images_within_1e6=int((d.max(1)<1e-6).sum()),outputs_over_1e6=int((d>1e-6).sum()),classes_over=sorted({int(j) for j in np.nonzero(d>1e-6)[1]})[:12])
old=sys.argv[6] if len(sys.argv)>6 else None
if old: b=np.load(old)[:n]; rec['against_the_row']=dict(outputs_differ=int((out!=b).sum()),max=float(np.abs(out-b).max()))
print(json.dumps(rec),flush=True)
