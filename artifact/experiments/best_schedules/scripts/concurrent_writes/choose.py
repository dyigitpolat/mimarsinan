""
import json, sys
from pathlib import Path
TOL = 0.005
def rule(rows):
    ""
    least = min(rows, key=lambda r: (r["time_us"], r["energy_uJ"])); near = [r for r in rows if r["time_us"] <= (1 + TOL) * least["time_us"]]; return min(near, key=lambda r: (r["energy_uJ"], r["time_us"])), least
def rows(jobs, D):
    out = {}
    for j in jobs:
        f = Path(D) / f"{j['id']}.json"
        if not f.exists(): continue
        q = json.loads(f.read_text())
        for k, v in (q.get("k") or {}).items():
            if v.get("t_us") and v.get("e_uJ") and not v.get("refused"): out.setdefault(int(k.split("|")[2]), []).append(dict(plan=j["id"], time_us=v["t_us"][1], energy_uJ=v["e_uJ"][1], B=j["B"], D=j["D"]))
    return out
if __name__ == "__main__":
    J = json.load(open(sys.argv[1])); R = rows(J, sys.argv[2]); out = {}
    for K, r in sorted(R.items()):
        a, b = rule(r); out[K] = dict(chosen=a, least_time=b, plans=len(r)); print(f"batch {K:3d}  chosen {a['time_us']:7.2f} us {a['energy_uJ']:7.2f} uJ B {a['B']} D {a['D']} {a['plan']} | least time {b['time_us']:7.2f} us {b['energy_uJ']:7.2f} uJ {b['plan']} | {len(r)} plans")
    json.dump(dict(rule="least energy among the plans within 0.5% of the least time", batches=out), open(sys.argv[3], "w"), indent=1)
