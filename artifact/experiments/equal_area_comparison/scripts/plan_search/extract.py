""
from lib import *
import pickle, collections
arch=sys.argv[1]; depth,w=arch.split('-'); width={'w100':1.0,'w071':2**-0.5,'w050':0.5,'w035':2**-1.5,'w025':0.25}[w]
W=load_w48(); tc=W.Toolchain(TREE)
C=[{"count":242,"has_bias":True,"max_axons":256,"max_neurons":64}]
base=tc.platform(ROW,cores=C,declare={"carry_input_slots":16})
net=tc.network(depth,width); cen=tc.LD.shape_census(net,base); tiles=tc.LD.packed_tiles(cen,base)
from mimarsinan.mapping.support.pipelined_multiplexing import census_producers
from mimarsinan.mapping.support.position_multiplexing import copy_keys
specs=list(cen.softcores); prod=census_producers(cen.wire_census,len(specs)); keys=copy_keys(specs,None)
d=dict(arch=arch,specs=specs,prod=prod,keys=keys,runs=list(cen.runs),tiles_unrolled=tiles,params=net.total_params,host_census=net.host_census,lane_ops=cen.lane_ops,segments=cen.segments,logical=cen.logical_cells)
pickle.dump(d,open(B0/f'out/struct_{arch}.pkl','wb'))
lv=collections.OrderedDict()
for i,s in enumerate(specs): lv.setdefault((s.latency_tag,s.perceptron_index),collections.Counter())[(s.input_count,s.output_count,keys[i][0] if keys[i] else None)]+=1
print(arch,len(specs),'specs',len(set(keys)),'keys',sum(k is None for k in keys),'owned','runs',len(set(cen.runs)),'unrolled tiles',tiles,'params',net.total_params)
for (l,p),c in lv.items(): print('  level',l,'layer',p,[(a,b,'bank%s'%k,n) for (a,b,k),n in c.items()][:6],len(c))
