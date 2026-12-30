import json,sys; sys.argv=['x','none']; sys.path.insert(0,'records/refinement/best_schedules/scripts')
src=open('records/refinement/best_schedules/scripts/buffer_join.py').read(); exec(src[:src.index('if sys.argv[1] == "jobs"')])
T={}
for k,b0,kind,s,x in found():
    if s=="ours" and kind=="ov":
        for b in BARS: T.setdefault((k,b),{})[h([k,kk(x,k)])]=line(x,b0,b)
o=[]
for r in range(3):
    for key,q in T.items():
        z=sorted(q.items(),key=lambda v:v[1])
        if r<len(z) and (i:=f"buf{key[0]}_{z[r][0]}") not in o and not (PB/f"out/buf/price_ov/{i}.json").exists(): o.append(i)
print(" ".join(o))
