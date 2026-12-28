""
from price40 import *
keys = {j["id"]: j["keys"] for j in json.load(open("out/jobs_n160.json"))}; P = P40("R18-w100"); R = []
base = dict(layer_replication=True, carry_buffer_bytes=40960)
for N in map(int, sys.argv[2:]):
    T = {"default groups, copies by the fill rule": dict(base), "no replication": dict(carry_buffer_bytes=40960)}
    for i, k in keys.items():
        if "wavefront_group_ends" in k: T[f"groups and copies of {i}"] = k
    for n, k in list(T.items())[:4 if N < 160 else 2]:
        q = P.price(k, [("study", "one")], cores=N, ks=[16, 64], budget=600.0); v = q["k"].get("study|one|64", {})
        o = dict(N=N, plan=n, keys=k, refusal=q.get("refusal") or q.get("error") or v.get("refusal") or v.get("refused"), passes=v.get("passes"), written=v.get("written"), write_B=v.get("write_B"), t_us=v.get("t_us"), e_uJ=v.get("e_uJ"), peak_B=q.get("peak_B"), k=q["k"], wall=q.get("wall")); R.append(o)
        print(N, n, o["refusal"], o["passes"], o["written"], o["write_B"], o["t_us"] and o["t_us"][1], o["e_uJ"] and o["e_uJ"][1], o["peak_B"], o["wall"], flush=True)
        json.dump(R, open(sys.argv[1], "w"), indent=0)
