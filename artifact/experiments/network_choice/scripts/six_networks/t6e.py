""
import sys; from t6lib import *; import plan as PLN
A = json.load(open(T6 / "a.json"))
if sys.argv[1] == "ids": print(" ".join(f"{A[a]['batches'][K]['chosen']['plan']}:{K}" for a, s in SIX if s == "reload" for K in ("64", "16", "4", "1"))); sys.exit()
SIM = json.load(open(T6 / "sim.json")); PR = {}
P = read(T6 / "price_a"); O = {}; S, W, T = 8 / 91, 1 / 2912, 2 / 9 * 1e-3
for a, s in SIX:
    for K in ("64", "16", "4", "1"):
        c = A[a]["batches"][K]["chosen"]; r = next(x for x in P[a, "once" if s == "single" else "rewrite"] if x["plan"] == c["plan"] and x["K"] == int(K)); q = r["cell"]["quantities"]; k = r["keys"]; k_ = int(K); steps = q["pass_count"] * S; bar = q["sync_count"] * .465; host = PLN.LINK; lane = PLN.lane(a[:3], chan(a))
        L = __import__("shape"); d = dict(network=name(a), execution="single load" if s == "single" else "with reloading", weights_million=round(L.weights(a[:3], chan(a)) / 1e6, 3), macs_million=round(L.macs(a[:3], chan(a)) / 1e6, 1), passes_per_inference=q["pass_count"], barriers_per_inference=q["sync_count"], overlapping_inputs=r["B"], products_per_barrier=k.get("products_per_barrier", 1), time_us=r["time_us"], energy_uJ=r["energy_uJ"], buffer_B=r["peak"])
        if s == "single":
            from net import Net
            n = Net(a); g = n.group(n.wl); cp = k["layer_copies"]["copies"]; d.update(loads_per_batch=1, cores_used=n.tiles(n.wl, tuple(1 if l is None else int(cp[str(l)]) for l in g["layer"])), time_split_us=dict(barriers=bar, weight_writes=0.0, transfers=0.0, passes=steps, output_stage=lane, host_link=host)); rest = r["time_us"] - bar
        else:
            z = SIM[f"{c['plan']}:{K}"]; tr = sum(n_ * max(0.0, x * T - p * S) for p, w, x, n_ in z["intervals"]) + z["moved_alone_B"] * T; wr = sum(n_ * (max(p * S, w * W + x * T) - max(p * S, x * T)) for p, w, x, n_ in z["intervals"]) + z["write_alone_B"] * W; d.update(loads_per_batch=z["loads"], cores_used=max(z["cores"]), cores_per_load=z["cores"], weights_written_per_batch_B=sum(n_ * w for p, w, x, n_ in z["intervals"]) + z["write_alone_B"], share_written_beside=sum(n_ * w for p, w, x, n_ in z["intervals"]) / max(1, sum(n_ * w for p, w, x, n_ in z["intervals"]) + z["write_alone_B"]), moved_per_inference_B=q["carry_in_bytes"] + q["carry_out_bytes"], time_split_us=dict(barriers=bar, weight_writes=wr / k_, transfers=tr / k_, passes=steps, output_stage=lane, host_link=host))
        t = d["time_split_us"]; t["rest"] = t["passes"] + t["output_stage"] + t["host_link"]; e = t["barriers"] + t["weight_writes"] + t["transfers"] + t["rest"] - d["time_us"]; O[f"{a}|{K}"] = d; print(d["network"], K, "sum minus toolchain %.4f" % e, {x: round(v, 2) for x, v in t.items()}, "loads", d["loads_per_batch"], "cores", d["cores_used"], d.get("cores_per_load"), "passes", round(d["passes_per_inference"], 1), "barriers", round(d["barriers_per_inference"], 1), "beside", d.get("share_written_beside") and round(d["share_written_beside"], 2))
json.dump(O, open(T6 / "e.json", "w"), indent=1)
