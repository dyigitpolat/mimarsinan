""
import json, sys; sys.path.insert(0, "records/refinement/barrier_elimination/scripts"); import model as M
P, bad, chk = M.load(); print(len(P), "prices,", len(bad), "refused", chk); B0, W0, SH = M.B0, M.W0, M.SH; ACC = json.load(open(SH + "/out/accuracy.json"))
D = {"half": ("ResNet-18 x1/2, single load", "R18-w050", 242, "none"), "near": ("ResNet-18 (64, 128, 128, 256), single load", "R18-s64_128_128_256", 242, "none"), "fill": ("ResNet-10 (128, 224, 256, 256), single load", "R10-s128_224_256_256", 242, "none"), "x07": ("ResNet-18 x1/sqrt2, multi-pass", "R18-w071", 242, "one"), "x1": ("ResNet-18 x1, multi-pass", "R18-w100", 242, "one"), "big": ("ResNet-18 x1 on 740 cores, single load", "R18-w100", 740, "none")}
def cell(p):
    q = p.q; J = {j["id"]: j for f in FILES for j in json.load(open(f))}[p.id]; t = dict(barriers=p.barriers * B0 * 1e-3, weight_writes=p.WB * max(W0, M.TS) * 1e-3); t["other"] = p.t0 - sum(t.values()); fine = dict(compute_steps=p.steps, output_stage=p.lane, kept_values_over_DRAM=p.kept, host_link=p.link)
    e = dict(barriers=p.barriers * 1e-3 + p.watts * t["barriers"], weight_writes=p.wr + p.watts * t["weight_writes"]); e["other"] = p.e0 - sum(e.values())
    return dict(plan=p.id, time_us=p.t0, energy_uJ=p.e0, inputs_in_flight=p.B, products_per_barrier=J["keys"].get("products_per_barrier", 1), passes=p.passes, barriers=p.barriers, passes_per_run=round(p.passes * p.B), barriers_per_run=round(p.barriers * p.B), writing_passes_per_batch=p.written, buffer_used_B=q["carry_peak_live_value_bytes"] if p.store == "none" else PEAK[p.id], kept_in_DRAM_per_input_B=q["carry_out_bytes"] if p.store == "one" else 0,
        written_bytes_per_inference=p.WB, time_split=t, time_fine=fine, energy_split=e, host_idle_uJ=5.687 * p.t0 if False else IDLE[p.id, p.K])
import glob; FILES = [f for f in glob.glob(M.PD + "/j_*.json")]; PEAK, IDLE = {}, {}
for f in glob.glob(M.PD + "/price/*.json"):
    q = json.load(open(f)); PEAK[q["id"]] = q.get("peak_B")
    for k, v in q["k"].items():
        if "@" not in k and v.get("parts_uJ"): IDLE[q["id"], int(k.split("|")[2])] = v["parts_uJ"]["host_idle"][1]
best = lambda a, N, st, K: min((p for p in P if p.arch == a and p.N == N and p.store == st and p.K == K), key=lambda p: (p.t0, p.e0), default=None)
T = {}; COMMIT = sorted({json.load(open(f))["commit"] for f in glob.glob(M.PD + "/price/*.json")}); assert len(COMMIT) == 1, COMMIT; COMMIT = COMMIT[0]
for K in (1, 16, 64, 128, 256):
    f = best("R10-s128_224_256_256", 242, "none", K)
    for n, (name, a, N, st) in D.items():
        p = best(a, N, st, K) or (best(a, N, st, 64) if st == "none" and K > 64 else None)
        if p is None: continue
        fk = f or best("R10-s128_224_256_256", 242, "none", 64); c = cell(p); c["ratio_to_ResNet10"] = dict(time=p.t0 / fk.t0, energy=p.e0 / fk.e0, energy_with_host_idle=(p.e0 + IDLE[p.id, p.K]) / (fk.e0 + IDLE[fk.id, fk.K])); nr = best("R18-s64_128_128_256", 242, "none", min(K, 64)); c["ratio_to_near"] = dict(time=p.t0 / nr.t0, energy=p.e0 / nr.e0); T.setdefault(n, dict(name=name, accuracy_development_seed0=ACC.get(a), cores=N, batches={}))["batches"][str(K)] = c
for n in ("x07", "x1"):
    i = T[n]["batches"]["64"]["plan"]; T[n]["plan_of_batch_64_at"] = {}
    for p in P:
        if p.id == i: fk = best("R10-s128_224_256_256", 242, "none", p.K) or best("R10-s128_224_256_256", 242, "none", 64); T[n]["plan_of_batch_64_at"][str(p.K)] = dict(time_us=p.t0, energy_uJ=p.e0, ratio_time=p.t0 / fk.t0, ratio_energy=p.e0 / fk.e0)
json.dump(dict(rule="least time at the batch, ties by energy; both sides from one search", tree=COMMIT, buffer_bytes=int(M.KB) * 1024, designs=T), open(SH + f"/table{M.SFX}.json", "w"), indent=1)
json.dump(dict(units="us and uJ per inference", what="time and energy in barriers, weight writes and other work, with shared barriers", designs={n: dict(name=d["name"], batches={K: {k: c[k] for k in ("plan", "time_us", "energy_uJ", "time_split", "time_fine", "energy_split", "passes", "barriers", "writing_passes_per_batch")} for K, c in d["batches"].items()}) for n, d in T.items()}), open(SH + f"/breakdown{M.SFX}.json", "w"), indent=1)
for n, d in T.items():
    for K, c in d["batches"].items(): print(f"{n:5s} K{K:>3s} t {c['time_us']:8.2f} e {c['energy_uJ']:8.1f} | B {c['inputs_in_flight']:2d} D {c['products_per_barrier']:2d} passes {c['passes']:7.1f} barriers {c['barriers']:6.1f} writing {c['writing_passes_per_batch']} buffer {c['buffer_used_B']:.0f} | {c['time_split']['barriers']:6.1f} + {c['time_split']['weight_writes']:7.1f} + {c['time_split']['other']:6.1f} | ratio {c['ratio_to_ResNet10']['time']:.3f} {c['ratio_to_ResNet10']['energy']:.3f} idle {c['ratio_to_ResNet10']['energy_with_host_idle']:.3f}")
