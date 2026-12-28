""
import pickle,re,sys,collections
from pathlib import Path
import numpy as np, torch
D=Path("records/e2e/driver"); sys.path.insert(0,str(D)); torch.set_num_threads(1)
import common,e01_provider,e2e_members,harvest,inventory
from mimarsinan.mapping.ir import NeuralCore
from mimarsinan.torch_mapping.value_parity.value_program import fp64_identity_program
m,ir,tr,n=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]); g=pickle.load(open(ir,'rb')); cores=[c for c in g.nodes if isinstance(c,NeuralCore)]
x,_=harvest.e01_inputs(inventory.member(m)); f=fp64_identity_program(g,exposed=[int(c.id) for c in cores])
with torch.no_grad(): _,state,_=f.run_retaining_state(x[:n].double())
z=np.load(tr); by=collections.OrderedDict()
for c in cores:
    k=re.match(r'(.*?)_pos(\d+)_(\d+)',c.name); by.setdefault(k.group(1) if k else re.sub(r'_(lane|col)\d+.*$','',c.name),[]).append((c,k))
used=set()
for name,cs in by.items():
    l=cs[0][0].readout_law; step,off=float(l.output_step[0]),float(getattr(l,'output_offset',np.zeros(1))[0]); hit=None
    if cs[0][1] is None and 'pool' not in name: print(name,'not compared'); continue
    ch=max((c.perceptron_output_slice or (0,0))[1] for c,_ in cs)
    for t in [q.split('|')[0] for q in z.files if q.endswith('|out')]:
        O=z[t+'|out'][:n]
        if t in used: continue
        v=np.unique(O); d=np.diff(v); s=d[d>1e-9].min() if (d>1e-9).any() else 0
        if abs(s-step)<1e-5*step and (cs[0][1] is None or O.shape[1]==ch): hit=t; break
    if hit is None: print(name,'no grid of step',step,'channels',ch); continue
    used.add(hit); O=z[hit+'|out'][:n]; got=np.full(O.shape,np.nan)
    if cs[0][1] is None:
        got=np.concatenate([state[int(c.id)].numpy() for c,_ in cs],1); print(name,hit,'pool sizes',got.shape,O.shape)
        if got.size!=O.size: continue
        got=got.reshape(O.shape)
    else:
        for c,k in cs: s=c.perceptron_output_slice; got[:,s[0]:s[1],int(k.group(2)),int(k.group(3))]=state[int(c.id)].numpy()
    bad=np.abs(got-O)>step/2; w=z[hit+'|in'][:n]; r=(w+off)/step; tie=np.abs(r-np.floor(r)-.5)
    print(name,hit,'elements',bad.size,'differ',int(bad.sum()),'images',int(bad.reshape(n,-1).any(1).sum()),'largest distance to the threshold among them %.2g'%(tie[bad].max() if bad.any() else 0),'smallest %.2g'%(tie[bad].min() if bad.any() else 0),flush=True)
