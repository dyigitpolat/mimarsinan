""
import sys, json
from fastplan import *
from widths import *
for a in sys.argv[1:]:
    n=Net(a,cores=2000); wl=tuple(l for l in n.levels if all(n.keys[i] is not None for i in n.by[l])); own=[l for l in n.levels if l not in wl]
    g=n.group(wl); one=[1]*g['nk']; t=n.tiles(wl,one); o=sum(n.owned((l,))[0] for l in own); P,pk=n.run(wl,one)
    d,w=a.split('-'); cells=float((g['cells']).sum())+sum(n.owned((l,))[1] for l in own)
    print(json.dumps(dict(arch=a,width=width_of(w),channels=channels(width_of(w)),tiles=t+o,group=t,classifier=o,cells=int(cells),fill_share=round(cells/(242*16384),4),passes=P+len(own),peak_B=pk/2)),flush=True)
