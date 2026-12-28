import pickle, sys, numpy as np, collections
from mimarsinan.mapping.ir import NeuralCore
g=pickle.load(open(sys.argv[1],'rb'))
if isinstance(g,dict): g=g['ir']
seen=set(); rows=collections.OrderedDict()
cores=[n for n in g.nodes if isinstance(n,NeuralCore)]
print(len(g.nodes),len(cores));
for n in g.nodes[:3]: print(type(n).__name__, n.name, {k:(v if not hasattr(v,'shape') else v.shape) for k,v in vars(n).items() if k not in ('input_sources',)} if len(str(vars(n)))<200000 else '')
for n in cores:
    key=n.name.split('_pos')[0].split('[')[0]
    import re
    key=re.sub(r'_(g|h|w|pos|c|core|tile|\d+)*$','',n.name) if False else (n.perceptron_index, getattr(n,'lane_owner',None))
    l=n.readout_law
    if l is None: print('no law',n.name); continue
    s=n.threshold
    m0=int(l.m0.max()); q=l.input_step/(s*l.output_step); ex=np.ldexp(l.m0.astype(float),-l.shift)
    rel=np.abs(ex/q-1).max() if (l.m0>0).any() else None
    m1=int(np.abs(l.operand_m).max()) if hasattr(l,'operand_m') else 0
    r=rows.setdefault(key,dict(name=n.name,cores=0,m0=m0,m0bits=m0.bit_length(),m1bits=m1.bit_length(),shift=int(l.shift.max()),rel=0,adc=int(l.adc_levels.max()),adcs=int(l.adc_shift.max()),B=int(np.abs(l.bias).max())))
    r['cores']+=1; r['rel']=max(r['rel'],rel or 0)
for k,r in rows.items(): print(k,r)
