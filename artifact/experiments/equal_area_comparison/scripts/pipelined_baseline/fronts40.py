""
import glob, hashlib, json, math, os, sys, time
from pathlib import Path
R = Path("records/revision"); PB = R / "equal_area"; sys.path[:0] = [str(R / "filling_networks"), str(R / "filling_networks/price/scripts")]
import fronts as Q
J = lambda p: json.loads(Path(p).read_text()); D = Path(sys.argv[1]); LIM = 40960; TB = 0.3434065934065934e-3
jobs = {str(j["id"]): j for f in ("jobs_single", "jobs_multi", "jobs_multi40") if (PB / f"out/{f}.json").exists() for j in J(PB / f"out/{f}.json")}; rows, bad = [], []
for i, j in jobs.items():
    f = PB / f"out/price/{i}.json"
    if not f.exists(): bad.append((i, "not priced")); continue
    q = J(f)
    if q.get("error") or q.get("refusal"): bad.append((i, q.get("error") or q.get("refusal"))); continue
    once = j["side"] == "once"; live = math.ceil(q["carry"].get("peak_live_bytes", 0) * 4 / 8)
    if not all((q.get("check") or {}).values()): bad.append((i, q.get("check")))
    for K in (1, 16, 64):
        k = q["k"]; p = {s: k.get(f"study|{s}|{K}") for s in ("one", "eight", "none")}; g = k.get(f"g22|host|{K}"); a = p["none"] if once else p["one"]
        if a is None: continue
        if not a.get("t_us") or not a.get("e_uJ"): bad.append((i, K, a.get("refused") or a.get("refusal"))); continue
        if once: assert a["written"] == 0; p = {"one": a, "eight": a}
        rows.append(dict(id=i, arch=j["arch"], N=j["N"], side=j["side"], part="once" if once else "free" if "wavefront_group_ends" in j["keys"] else "key", B=j["B"], K=K, P=a["passes"] / j["B"], written=a["written"], need=q["peak_B"] if not once else max(q["peak_B"], live), group_need=q["peak_B"], tiles=None, src=j.get("src"), plan=None,
                         p=p, g=g, C=(a["carry_in"] or 0) + (a["carry_out"] or 0), W=(a["write_B"] or 0) / 1.0))
RW = [r for r in rows if r["side"] == "rewrite" and r["N"] == 242 and r["arch"] in Q.POOL]; ON = [r for r in rows if r["side"] == "once" and r["N"] == 242]; assert len({r["arch"] for r in ON}) == 13
def cost(r, x, store, wait=False): v = r["g"] if store == "g22" else r["p"][store]; return v["t_us" if x == "time" else "e_uJ"][1]
def ok(r, store): v = r["g"] if store == "g22" else r["p"].get(store); return bool(v and v.get("t_us") and v.get("e_uJ"))
Q.cost = cost; ALLB = (1, 2, 4, 8, 16)
def study(Rw, On, K, store): return Q.study([r for r in Rw if ok(r, store)], [r for r in On if ok(r, store)], ALLB, ("key", "free"), K, store, buf=LIM)
READ = {"main": ([r for r in RW if r["B"] == 1], ON), "neither side uses the pipeline": ([r for r in RW if r["B"] == 1], [r for r in ON if r["B"] == 1]), "both sides may use the pipeline": (RW, ON)}
fr = {rd: {f"K{K}": {s: study(a, b, K, s) for s in ("one", "eight")} for K in (64, 16, 1)} for rd, (a, b) in READ.items()}; g22 = {f"K{K}": study(*READ["main"], K, "g22") for K in (64, 16, 1)}

pick = lambda arch, B, N=242: next(r_ for r_ in jobs.values() if r_["side"] == "once" and r_["arch"] == arch and r_["B"] == B and r_["N"] == N and r_["id"].startswith("s_"))["id"]
FILL = "R10-s128_224_256_256"; T6 = {"half": {1: pick("R18-w050", 1), 16: pick("R18-w050", 16)}, "fill": {1: pick(FILL, 1), 16: pick(FILL, 16)}, "x07": {1: "k113"}, "x1": {1: "k137"}, "big": {1: pick("R18-w100", 1, 740), 16: pick("R18-w100", 16, 740)}}
at = lambda i, K: next((r for r in rows if r["id"] == i and r["K"] == K), None)
def card(r, store="one"):
    v = r["g"] if store == "g22" else r["p"][store]; u = v["parts_uJ"]; idle = (u.get("host_idle") or [0, 0, 0])[1]
    return dict(job=r["id"], network=Q.name(r["arch"]), cores=r["N"], inputs_in_flight=r["B"], passes_per_inference=r["P"], passes_per_run=r["P"] * r["B"], writing_passes=r["written"], time_us=v["t_us"][1], energy_uJ=v["e_uJ"][1], time_band=v["t_us"], energy_band=v["e_uJ"], host_idle_uJ=idle, energy_with_host_idle_uJ=v["e_uJ"][1] + idle,
                parts_us=v["parts_us"], parts_uJ=u, buffer_used_B=r["need"], buffer_used_inside_a_group_B=r["group_need"], in_DRAM_per_input_B=r["C"] if r["side"] == "rewrite" else 0, crossing_the_chip_boundary_B=r["C"], written_B_per_inference=r["W"], core_area_mm2=(v["area_mm2"][1] - (v["fixed_mm2"] or [0, 0, 0])[1]) if v.get("area_mm2") else None)
tab = {}
for K in (64, 16, 1):
    tab[K] = {}
    for n, v in T6.items():
        c = {B: card(at(i, K)) for B, i in v.items() if at(i, K)}; b = min(c, key=lambda B: (c[B]["time_us"], c[B]["energy_uJ"])); tab[K][n] = dict(c[b], every_schedule={B: dict(time_us=x["time_us"], energy_uJ=x["energy_uJ"]) for B, x in c.items()})
        r = at(v[b], K); e = r["p"].get("eight")
        if r["side"] == "rewrite": tab[K][n].update(energy_eight_uJ=e["e_uJ"][1], time_eight_us=e["t_us"][1])
        tab[K][n]["generic_22nm"] = card(r, "g22")
ratio = {K: {n: dict(time=tab[K][n]["time_us"] / tab[K]["fill"]["time_us"], energy=tab[K][n]["energy_uJ"] / tab[K]["fill"]["energy_uJ"], energy_with_host_idle=tab[K][n]["energy_with_host_idle_uJ"] / tab[K]["fill"]["energy_with_host_idle_uJ"],
    time_over_the_unpipelined_schedule=tab[K][n]["time_us"] / tab[K]["fill"]["every_schedule"][1]["time_us"], energy_eight=tab[K][n]["energy_eight_uJ"] / tab[K]["fill"]["energy_uJ"], generic_22nm_time=tab[K][n]["generic_22nm"]["time_us"] / tab[K]["fill"]["generic_22nm"]["time_us"], generic_22nm_energy=tab[K][n]["generic_22nm"]["energy_uJ"] / tab[K]["fill"]["generic_22nm"]["energy_uJ"], over_half_time=tab[K][n]["time_us"] / tab[K]["half"]["time_us"], over_half_energy=tab[K][n]["energy_uJ"] / tab[K]["half"]["energy_uJ"]) for n in ("x07", "x1")} for K in tab}
big = {K: dict(area_ratio=tab[K]["big"]["core_area_mm2"] / tab[K]["x1"]["core_area_mm2"], energy_ratio=tab[K]["big"]["energy_uJ"] / tab[K]["x1"]["energy_uJ"], time_ratio=tab[K]["big"]["time_us"] / tab[K]["x1"]["time_us"]) for K in tab}

ACC = Q.A.ACC
def points(K, dev, S, M):
    o = ({}, {})
    for side, Rr in enumerate((S, M)):
        for r in Rr:
            if r["K"] != K or not ok(r, dev) or r["need"] > LIM: continue
            for x in ("energy", "time"):
                c = cost(r, x, dev)
                if (r["arch"], x) not in o[side] or c < o[side][r["arch"], x][0]: o[side][r["arch"], x] = (c, r["id"])
    return o
def intervals(S, M, x):
    ev = sorted([(u[0], "S", a) for (a, y), u in S.items() if y == x] + [(u[0], "M", a) for (a, y), u in M.items() if y == x]); best = {"S": None, "M": None}; out = []
    for u, side, a in ev:
        if best[side] is None or ACC[a] > ACC[best[side]] + 1e-9: best[side] = a
        else: continue
        s, m = best["S"], best["M"]; out.append(dict(from_=u, single=s and Q.name(s), single_acc=s and ACC[s], multi=m and Q.name(m), multi_acc=m and ACC[m], multi_minus_single=None if None in (s, m) else round(ACC[m] - ACC[s], 2)))
    for a, b in zip(out, out[1:]): a["to"] = b["from_"]
    out[-1]["to"] = None; return out
def merged(iv):
    r = []
    for i in iv:
        d = i["multi_minus_single"]; w = "multi" if i["single"] is None else "single" if d is None or d < 0 else "equal" if d == 0 else "multi"
        if r and r[-1]["leader"] == w: r[-1]["to"] = i["to"]; r[-1]["lead_pp"].append(d); r[-1]["networks"].append((i["single"], i["multi"]))
        else: r.append(dict(leader=w, from_=i["from_"], to=i["to"], lead_pp=[d], networks=[(i["single"], i["multi"])]))
    return r
eq = {}
for rd, (a, b) in READ.items():
    for K in (64, 16, 1):
        for dev in ("one", "eight", "g22"):
            S, M = points(K, dev, b, a)
            for x in ("energy", "time"): iv = intervals(S, M, x); eq[f"{rd} | batch {K} | {dev} | {x}"] = dict(steps=iv, intervals=merged(iv), full_width_from=M["R18-w100", x][0], filling_from=S[FILL, x][0])

def port(t0, Rr): return max((TB + (t0 - r["p"]["one"]["t_us"][1]) / r["W"]) * 1e3 for r in Rr if r["W"])
ports = {}
for K in (64, 16):
    for b in ("fill", "half"):
        t0 = tab[K][b]["time_us"]
        for a, arch, i in (("x1", "R18-w100", "k137"), ("x07", "R18-w071", "k113")):
            L = [r for r in READ["main"][0] if r["arch"] == arch and r["K"] == K and ok(r, "one") and r["need"] <= LIM]; ports[f"batch {K} | {a} against {b}"] = dict(plan_of_Table_VI=port(t0, [r for r in L if r["id"] == i]), any_plan=port(t0, L))
larger = {K: [dict(card(r), job=r["id"]) for r in sorted((r for r in rows if r["side"] == "once" and r["N"] != 242 and r["K"] == K), key=lambda r: (r["N"], r["B"]))] for K in (64, 1)}
out = dict(package="equal_area", made=time.strftime("%Y-%m-%d %H:%M:%S %z"), commits=sorted({J(f).get("commit", "") for f in glob.glob(str(PB / "out/price/*.json"))}), chip="COMPASS-geometry study, 242 cores of 256 x 64, 40,960 B inter-pass buffer", refused_or_open=bad, designs=T6, table6=tab, ratios=ratio, big=big, write_port_ns_per_byte=ports, study_chip_write_ns_per_byte=TB * 1e3, larger_chips=larger)
(D / "table6.json").write_text(json.dumps(out, indent=1)); (D / "intervals.json").write_text(json.dumps(eq, indent=1)); (D / "FRONTS.json").write_text(json.dumps(dict(out["designs"] and {k: out[k] for k in ("package", "made", "commits", "chip")}, fronts=fr, generic_22nm=g22), indent=1))
if __name__ == "__main__":
    print("rows", len(rows), "problems", len(bad), bad[:6])
    for K in (64, 16, 1): print(K, {n: (round(v["time_us"], 1), round(v["energy_uJ"], 1), v["passes_per_run"], v["writing_passes"], v["buffer_used_B"], round(v["core_area_mm2"], 2), round(v["host_idle_uJ"])) for n, v in tab[K].items()}); print("  ratios", {n: {a: round(b, 3) for a, b in v.items()} for n, v in ratio[K].items()}); print("  740 cores", {a: round(b, 3) for a, b in big[K].items()})
    for k, v in eq.items():
        if k.startswith("main"): print(k, [(m["leader"], round(m["from_"], 2), m["to"] and round(m["to"], 2), m["lead_pp"]) for m in v["intervals"]])
    print(json.dumps(ports, indent=0))
