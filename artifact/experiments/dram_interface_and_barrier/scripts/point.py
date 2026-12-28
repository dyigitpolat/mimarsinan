""
import barrier as b
from barrier import *
J = {j["id"]: j for j in json.load(open("out/jobs_barrier.json"))}; o = {}
for i in ("k137", "s_R10-s128_224_256_256_N242_B16"):
    j = J[i]; st = "none" if j["side"] == "once" else "one"; q = PB(j["arch"]).price(j["keys"], [("study", f"{st}@{n}") for n in sys.argv[1:]], cores=242, ks=[16, 64], budget=3000.0); assert not q.get("error"), q
    o[i] = {k: dict(t_us=v["t_us"][1], e_uJ=v["e_uJ"][1]) for k, v in q["k"].items()}; print(i, o[i], flush=True)
json.dump(o, open("out/barrier_points.json", "w"), indent=0)
