""
import json, glob, os
BR = "records/refinement/barrier_time"; TC = 8 / 91e6 * 1e9; TS = 2 / 9; B0, W0 = 465.0, 1e3 / (32 * 91); ES = 1e-3
class Plan:
    def __init__(s, q, K, c):
        Q, T = c["quantities"], c["terms"]; s.id, s.arch, s.B, s.K, s.store, s.N = q["id"], q["arch"], q["B"], K, q["store"], q["N"]; g = lambda k: Q.get(k, 0.0) or 0.0
        s.passes, s.barriers, s.written = g("pass_count"), g("sync_count"), c["written"]; s.watts = c["watts"]
        s.t0, s.e0 = c["t_us"][1], c["e_uJ"][1]; s.link = (T.get("latency_host_link_s") or {"nominal": 0})["nominal"] * 1e6
        s.steps = g("latency_steps") * TC * 1e-3; s.WB = (T.get("latency_write_exposed_s") or {"nominal": 0})["nominal"] * 1e9 / max(W0, TS);
        s.kept = (g("carry_in_bytes") + g("carry_out_bytes")) * TS * 1e-3 if s.store == "one" else 0.0
        s.lane = s.t0 - s.steps - s.barriers * B0 * 1e-3 - s.WB * max(W0, TS) * 1e-3 - s.kept - s.link
        s.lane_expected = g("lane_ops") / (g("lanes_per_tile") * g("tiles")) / 842e6 * 1e6 if g("lanes_per_tile") else 0.0
        s.wr = (T.get("energy_write_mj") or {"nominal": 0})["nominal"] * 1e3; s.host = (T.get("energy_host_mj") or {"nominal": 0})["nominal"] * 1e3; s.dyn = T["energy_dynamic_mj"]["nominal"] * 1e3 - s.barriers * ES
        s.q = Q
    def time(s, b, w): return s.steps + s.lane + s.kept + s.link + s.barriers * b * 1e-3 + s.WB * max(w, TS) * 1e-3
    def energy(s, b, w): return s.dyn + s.barriers * ES + s.wr + s.host + s.watts * s.time(b, w)
def load(folder=BR + "/out/price"):
    P = []; bad = []; chk = [0, 0.0, 0.0]
    for f in sorted(glob.glob(folder + "/*.json")):
        q = json.load(open(f))
        if q.get("refusal") or q.get("error"): bad.append((q["id"], str(q.get("refusal") or q.get("error"))[:120])); continue
        for key, c in q["k"].items():
            chip, st, K = key.split("|")
            if "@" in st: continue
            if not c.get("t_us") or not c.get("e_uJ"): bad.append((q["id"], key, str(c.get("refusal") or c.get("refused"))[:160])); continue
            p = Plan(q, int(K), c); P.append(p)
            for k2, d in q["k"].items():
                a = k2.split("|")
                if a[2] == K and "@" in a[1] and d.get("t_us"):
                    _, b, w = a[1].split("@"); chk[0] += 1; chk[1] = max(chk[1], abs(p.time(float(b), float(w)) / d["t_us"][1] - 1)); chk[2] = max(chk[2], abs(p.energy(float(b), float(w)) / d["e_uJ"][1] - 1))
    return P, bad, chk
if __name__ == "__main__":
    P, bad, chk = load(); print(len(P), "plan-batch pairs;", "off-nominal checks", chk); print("refused", bad[:10])
    print("lane term vs census", max(abs(p.lane - p.lane_expected) for p in P))
