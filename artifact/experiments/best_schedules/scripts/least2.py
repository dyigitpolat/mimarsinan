""
from plib import *
from eng import *
import subprocess
from eng import _tiles
F = PB_ / "out/least.json"
for a in sys.argv[1].split(","):
    m = json.loads(F.read_text()) if F.exists() else {}
    if a in m: continue
    subprocess.run([sys.executable, "-B", str(PB_ / "scripts/extract2.py"), a, "242"], check=True, stdout=subprocess.DEVNULL); n = Net2(a, 242); N = max(-(-(int(x.input_count) - int(x.operand_axons)) // 256) for x in n.specs)
    while True:
        subprocess.run([sys.executable, "-B", str(PB_ / "scripts/extract2.py"), a, str(N)], check=True, stdout=subprocess.DEVNULL); n = Net2(a, N); need = 0
        for l in range(n.nl):
            if n.level_tiles[l] > N: need = max(need, max(_tiles([n.specs[t]], BIG, True, True) for t in n.group(l, l + 1)["tpl"]))
        if need <= N: break
        N += 1
    P = PX(a); k = {"split_wide_layers": True, "max_schedule_passes": 131072, "layer_replication": True, "layer_copies": {"allocation": "group", "copies": {"0": 1}}}; r = {M: P.one(k, M, (64,)) for M in (N, N - 1) if M > 0}; full = sum(n.layer_tiles(0, n.nl, x, 1) for x in range(len(n.group(0, n.nl)["cap"]))) if n.seg[0] == n.seg[-1] else None
    big = Net2(a, 242); hold = big.tiles(0, big.nl, None); w = int(sum(big.group(0, big.nl)["kcells"])); m = json.loads(F.read_text()) if F.exists() else {}; m[a] = dict(least=N, refused_below=bool(r.get(N - 1, {}).get("refusal")), plans_at=not r[N].get("refusal"), holds_all=hold, weights=w); F.write_text(json.dumps(m)); print(a, m[a], str(r[N].get("refusal"))[:200], flush=True)
