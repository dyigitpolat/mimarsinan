""
import json, sys, glob, hashlib; from pathlib import Path
PB = Path("records/refinement/best_schedules"); J = {}
def pid(a, N, k, b=465): return f"{a}_N{N}_b{b}_" + hashlib.sha256(json.dumps([a, N, k, b], sort_keys=True).encode()).hexdigest()[:10]
def add(a, N, K, x, b=465):
    if not x or "keys" not in x or x.get("D", 1) < 2: return
    i = pid(a, N, x["keys"], b); j = J.setdefault(i, dict(id=i, arch=a, N=N, keys=x["keys"], ks=[], bar=b)); j["ks"] = sorted(set(j["ks"]) | {K})
if __name__ == "__main__":
    w = sys.argv[1]
    if w == "p1":
        for r in json.load(open(PB / "out/ov/p1.json"))["rows"]:
            for K, q in r["K"].items():
                for s, v in q.items():
                    if s == "ours" or (s.startswith("ours") and r["N"] in (19, 20, 24, 40, 80, 160, 242, 740)):
                        for x in v.values(): add("R18-w100", r["N"], int(K), x)
    if w == "nets":
        for f in glob.glob(str(PB / "out/ov/nets3/*.json")): d = json.load(open(f)); b = int(round(d["barrier_ns"])); [add(d["arch"], 242, 64, x, b) for k, x in d["rows"][0]["K"]["64"]["ours"].items() if k in ("time", "strict")]
    if w == "bar":
        for f in glob.glob(str(PB / "out/ov/bar/w100_*.json")):
            d = json.load(open(f)); b = int(round(d["barrier_ns"]))
            for r in d["rows"]:
                if r["N"] in (242, 740): [add("R18-w100", r["N"], 64, x, b) for x in r["K"]["64"]["ours"].values()]
    json.dump(list(J.values()), open(PB / f"out/ov/jobs_{w}.json", "w")); print(w, len(J))
