import json,sys
from pathlib import Path
J=json.load(open('jobs.json')); D=Path(sys.argv[1]); done=[j for j in J if (D/f"{j['id']}.json").exists()]
w=sum(json.load(open(D/f"{j['id']}.json"))['wall_s'] for j in done); e=sum(j['est_s'] for j in done) or 1; l=sum(j['est_s'] for j in J if j not in done)
print(sys.argv[1], len(done),'done',round(w/e,2),'wall/est; left',round(l*w/e/3600,2),'CPU-h')
