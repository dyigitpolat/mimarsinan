from lib import *
import sys
arch=sys.argv[1]; P=Pricer(arch);
from fastplan import Net
n=Net(arch)
def two(copies,G=None,buf=32768):
    q=n.partition(G); tot=0; T=[]; pk=0
    for w,ls in q:
        if not w: tot+=1; T.append(n.owned(ls)[0]); continue
        g=n.group(ls); c=[max(1,min(copies.get(l,1),int(m))) for l,m in zip(g['layer'],g['n'])]; r=n.run(ls,c); tot+=r[0]; pk=max(pk,r[1]); T.append(n.tiles(ls,c))
    k={'layer_replication':True,'layer_copies':{'allocation':'group','copies':{str(a):b for a,b in copies.items()}},'carry_buffer_bytes':buf}
    if G: k['wavefront_group_cores']=G
    r=P.price(k); s=r['k'].get('study|64',{}); gg=r['k'].get('g22|64',{})
    print(arch,G,copies,'fast',tot,T,pk/2,'| toolchain',r.get('refusal'),r.get('error'),s.get('passes'),s.get('written'),r.get('peak_B'),'t',s.get('t') and s['t'][1]*1e6,'e',s.get('e') and s['e'][1]*1e3,str(s.get('eref'))[:80],'g22',gg.get('t') and gg['t'][1]*1e6,gg.get('e') and gg['e'][1]*1e3,str(gg.get('eref'))[:200],str(gg.get('tref'))[:200],'wall',r['wall'],flush=True)
    return r
R=[]
R.append(two({}))
R.append(two({0:2,1:2,2:2,3:2,4:2}))
R.append(two({0:3,1:3,2:3,3:3,4:3},buf=65536))
R.append(two({0:2,1:2,2:2,3:2,4:2},G=191,buf=40960))
json.dump(R,open(B0/f'out/cal_{arch}.json','w'),indent=1,default=str)
