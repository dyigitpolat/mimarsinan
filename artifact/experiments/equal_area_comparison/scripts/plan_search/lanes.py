""
import sys; sys.path.insert(0,'scripts')
import pickle,json
from pathlib import Path
B0=Path('records/revision/replication_pricing'); o={}
for f in sorted((B0/'out').glob('struct_*.pkl')):
    from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec
    d=pickle.load(open(f,'rb')); lo=d['lane_ops']; n=float(sum(lo.values()) if isinstance(lo,dict) else lo); o[d['arch']]=dict(lane_ops=n,lane_us=n*1.1876e-3/242)
json.dump(o,open(B0/'out/lanes.json','w'))
