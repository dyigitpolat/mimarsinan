""
import json, glob, hashlib
PB = "records/refinement/best_schedules/"
def unrolled(N, K):
    f = PB + f"out/price1/R18-w100_N{N}_" + hashlib.sha256(json.dumps(["R18-w100", N, {}, "unrolled"], sort_keys=True).encode()).hexdigest()[:10] + ".json"
    try: c = json.load(open(f))["k"][str(K)]
    except (FileNotFoundError, KeyError): return None
    nb = c["writing"] / K; t = c["time_us"] - (c["barriers"] - nb) * .465 - c["steps"] * 8 / 91; return dict(t=t, e=c["energy_uJ"] - c["watts"] * (c["time_us"] - t) - (c["barriers"] - nb) * .989e-3, area=c["area_mm2"], N=N, passes=c["passes"], barriers=nb, priced=False, t_toolchain=c["time_us"], e_toolchain=c["energy_uJ"])
