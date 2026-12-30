""
import json, sys; SFX = sys.argv[1] if len(sys.argv) > 1 else ""; sys.argv = ["x", "none", "none", "0"]; exec(open("records/refinement/concurrent_writes/scripts/estimate.py").read().split('if __name__ == "__main__":')[0])
REST = json.load(open(OV / "out/rest.json")); EW, WATT = .3479e-3, 56.35e-3; P2 = json.load(open(OV / "out/fix.json")); T = json.load(open("records/refinement/barrier_elimination/table.json"))["designs"]; OUT = {}
def simulate(a, v, K, opt):
    n = Net(a); B, D = v["B"], v["D"]; R = K // B; L = []
    for ls, c in v["sel"]:
        ls, c = tuple(ls), tuple(c); q = profile(n, ls, c, D, B); g = n.group(ls); it = [dict(k=k, cores=g["cells"][k] / 16384, bytes=g["cells"][k] / 2, f=int(q[7][k]), l=int(q[8][k])) for k in range(len(c)) for _ in range(c[k])]; t = n.tiles(ls, c); s = t / sum(x["cores"] for x in it)
        for x in it: x["cores"] *= s; x["left"] = x["bytes"]
        L.append(dict(P=q[4] * STEP, I=q[5] * TS, O=q[6] * TS, E=q[1], it=it, t=t))
    w, tr = "W" in opt, "T" in opt; time = 0.0; alone = 0.0
    for i, g in enumerate(L):
        nxt = L[i + 1]["it"] if w and i + 1 < len(L) else []; free = NCORE - g["t"]; mine = sorted((x for x in g["it"] if x["left"] > 1e-9), key=lambda x: x["f"]); take = sorted(nxt, key=lambda x: (x["f"], -x["bytes"])); ready = []; early = []
        for x in take:
            if x["cores"] <= free + 1e-9: free -= x["cores"]; early.append(x)
        late = [x for x in take if x not in early]; rel = sorted(g["it"], key=lambda x: x["l"]); ri = 0; pool = free
        if not w: d = sum(x["left"] for x in mine) * WR; time += d; alone += d; [x.update(left=0.0) for x in mine]; mine = []
        for r in range(R):
            for e in range(g["E"]):
                need = [x for x in mine if x["left"] > 1e-9 and x["f"] <= e] if r == 0 else [x for x in mine if x["left"] > 1e-9]
                if need: d = sum(x["left"] for x in need) * WR; time += d; alone += d; [x.update(left=0.0) for x in need]
                if r == R - 1:
                    while ri < len(rel) and rel[ri]["l"] < e: pool += rel[ri]["cores"]; ri += 1
                    while late and late[0]["cores"] <= pool + 1e-9: pool -= late[0]["cores"]; early.append(late.pop(0))
                step = g["P"][e]; mv = 0.0
                if tr: mv = (g["I"][e + 1] if e + 1 < g["E"] else g["I"][0] if r + 1 < R else 0) + (g["O"][e - 1] if e else g["O"][-1] if r else 0); time += g["I"][0] if (r, e) == (0, 0) else 0
                else: time += g["I"][e] + g["O"][e]
                room = max(step - mv, 0)
                for x in mine + early:
                    if room <= 0: break
                    if x["left"] > 1e-9: z = min(room, x["left"] * WR); x["left"] -= z / WR; room -= z
                time += max(step, mv) + BAR
        if tr: time += g["O"][-1]
        for x in nxt:
            pass
    return time / K + REST[a] - BAR / B, alone / K
for a, name, m in (("R18-w071", "width 1/sqrt2", "x07"), ("R18-w100", "full width", "x1"), ("R10-w100", "ResNet-10 x1", None)):
    est = json.load(open(OV / f"out/estimate_{a}{SFX}.json"))
    for k, v in est.items():
        K, opt = int(k.split("|")[0].split()[1]), k.split("|")[1].replace("none", "")
        if "Z" in opt: continue
        t, al = simulate(a, v, K, opt); e = P2[a] + (v["written_B"] + v["moved_B"]) * EW + v["barriers"] * 1e-3 + WATT * t; f, q = T["fill"]["batches"][str(K)], T["near"]["batches"][str(K)]; OUT[f"{name}|batch {K}|{opt or 'none'}"] = dict(time_us=t, estimate_us=v["time_us"], energy_uJ=e, written_alone_us=al, B=v["B"], D=v["D"], cores=v["cores"], passes=v["passes"], barriers=v["barriers"], to_ResNet10=[t / f["time_us"], e / f["energy_uJ"]], to_near=[t / q["time_us"], e / q["energy_uJ"]], writes_us=v["write_us"], transfers_us=v["transfer_us"], steps_us=v["steps_us"], barriers_us=v["barriers_us"])
        o = OUT[f"{name}|batch {K}|{opt or 'none'}"]; b = OUT[f"{name}|batch {K}|none"]; print(f"{name:14s} K{K} {opt or 'none':5s} estimate {v['time_us']:6.1f} interval by interval {t:6.1f} saving {100 * (1 - t / b['time_us']):4.1f}% energy {e:6.1f} | to ResNet-10 {o['to_ResNet10'][0]:.2f} {o['to_ResNet10'][1]:.2f} near {o['to_near'][0]:.2f} {o['to_near'][1]:.2f} | written alone {al:.1f} of {v['write_us']:.1f} cores {v['cores']} B {v['B']} D {v['D']} P {v['passes']:.0f}")
json.dump(OUT, open(OV / f"out/step1{SFX}.json", "w"), indent=1, default=float)
