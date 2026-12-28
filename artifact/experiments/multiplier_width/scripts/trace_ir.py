""
import json, pickle, re, sys, time, collections
from pathlib import Path
import numpy as np, torch
S4=Path("records/revision/multiplier_width_24_bits"); D=Path("records/e2e/driver"); sys.path.insert(0,str(D)); torch.set_num_threads(1)
import common, e01_provider, e2e_members, harvest, inventory
from mimarsinan.mapping.ir import NeuralCore
from mimarsinan.torch_mapping.value_parity.value_program import fp64_identity_program
g=pickle.load(open(sys.argv[1],'rb')); g=g['ir'] if isinstance(g,dict) else g; n=int(sys.argv[2])
import os, dataclasses
if os.environ.get("MULT"):
    u=pickle.load(open(sys.argv[1].replace('ir_graph.pickle','ir_graph_unbounded.pickle'),'rb')); li=u['law_inputs']; del u
    a=dict(li.arguments); base=li.solver(g,**a) if os.environ.get("SELF") else None
    if base is not None: print('solved again as recorded, laws equal:', all(base[int(c.id)].digest()==c.readout_law.digest() for c in list(g.nodes)[::97] if isinstance(c,NeuralCore)))
    a['spec']=dataclasses.replace(a['spec'],mult_bits=int(os.environ["MULT"])); laws=li.solver(g,**a)
    for c in g.nodes:
        if isinstance(c,NeuralCore): c.readout_law=laws[int(c.id)]
    print('laws at mult_bits',os.environ["MULT"],flush=True)
x,y=harvest.e01_inputs(inventory.member("S4")); x=x[:n].double()
t=time.time(); f=fp64_identity_program(g, exposed=[int(c.id) for c in g.nodes if isinstance(c,NeuralCore)]); print('built',round(time.time()-t,1),flush=True)
with torch.no_grad(): out,state,_=f.run_retaining_state(x)
out=out.numpy(); np.save(sys.argv[3]+'.out.npy',out); print('ran',round(time.time()-t,1),flush=True)
z=np.load(S4/'ref/train_trace_w32.npz'); want=np.load(S4/'ref/train_fp64w32_00000_00064.npy')[:n]
d=np.abs(out-want); print('outputs max',d.max(),'median',np.median(d),'classes',int((out.argmax(1)==want.argmax(1)).sum()),'of',n)
G=json.load(open(S4/'plan/S4.T-INT.b.B0.256x256/lane_state.json')); Q=json.load(open(S4/'plan/S4.T-INT.b.B0.256x256/quantizer_state.json'))['trained']
by=collections.defaultdict(list)
for c in g.nodes:
    if isinstance(c,NeuralCore):
        m=re.match(r'(.*?)_pos(\d+)_(\d+)(?:_g(\d+))?',c.name); by[m.group(1) if m else c.name].append((c,m))
odd=[k for k in by if k not in {v[0].split(':')[1] for v in Q.values()}]; print('names without a trained grid',odd[:4],len(odd))
rep=[]
for t_ in [k.split('|')[0] for k in z.files if k.endswith('|out')]:
    kind,name=Q[t_][0].split(':',1)
    if kind=='entry' or kind=='host': continue
    W=z[f'{t_}|in'][:n]; O=z[f'{t_}|out'][:n]
    q=G[t_]; r=15*(W+(q['shift'] if q['signed'] else 0.))/q['theta']; code=np.clip(np.floor(r+.5),0,15); tie=np.abs(r-np.floor(r)-.5)
    got=np.full(O.shape,np.nan)
    if name not in by: rep.append((t_,'missing')); continue
    for c,m in by[name]:
        v=state[int(c.id)].numpy()
        if m is None: got=got.reshape(n,-1); got[:,:v.shape[1]]=v; got=got.reshape(O.shape); continue
        s=c.perceptron_output_slice or (0,v.shape[1]); got[:,s[0]:s[1],int(m.group(2)),int(m.group(3))]=v

    pc=np.floor(15*(got+(q['shift'] if q['signed'] else 0.))/q['theta']+.5); bad=pc!=code
    per=bad.reshape(n,-1).sum(1)
    rep.append(dict(grid=t_,node=name,shape=list(O.shape),nan=int(np.isnan(got).sum()),differ=int(bad.sum()),per=per.tolist(),step=int(np.nanmax(np.abs(pc-code))),tie_max=float(tie[bad].max()) if bad.any() else 0.0))
json.dump(rep,open(sys.argv[3]+'.json','w'),indent=0)
k=0
for r in rep:
    if isinstance(r,tuple) or r['differ'] or r['nan']:
        print(r); k+=1
        if k>40: break
