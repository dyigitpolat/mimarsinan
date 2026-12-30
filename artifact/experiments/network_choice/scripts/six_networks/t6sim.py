""
import sys, json; JB, OUTF, IDS = sys.argv[1], sys.argv[2], [x.rsplit(":", 1) for x in sys.argv[3:]]; J_ = {j["id"]: j for j in json.load(open(JB))}; O_ = {}; SRC0 = open("records/refinement/network_choice/scripts/ov_plan.py").read().split('if __name__ == "__main__":')[0]
for i, K in IDS:
    j = J_[i]; K = int(K); g = {"__name__": "sim"}; sys.argv = ["x", "plan", j["arch"], str(j["N"]), "1", "records/refinement/network_choice/out/t6"]; exec(SRC0, g); n = g["net"](); k = j["keys"]; B, D = j["B"], k["products_per_barrier"]; ends = k["wavefront_group_ends"] + [len(n.levels) - 1]; cop = k["layer_copies"]["copies"]; sel, a = [], 0
    for e in ends: ls = tuple(l for l in n.wl if n.levels.index(l) >= a and n.levels.index(l) <= e); a = e + 1; sel.append((ls, tuple(1 if l is None else int(cop[str(l)]) for l in n.group(ls)["layer"])))
    L = [g["load_of"](n, ls, c, D, B) for ls, c in sel]; R_ = K // B; b = g["OverlapBudget"](g["WB"], g["TBY"], R_, j["N"], 32, 4, 4, g["LIM"]); _c, W = g["plan_overlap"](L, b); at, alone = {}, 0
    for w in W:
        if w.beside: at[w.at_load, w.run, w.interval] = at.get((w.at_load, w.run, w.interval), 0) + w.size
        else: alone += w.size
    rows = {}; ma = 0
    for q, x in enumerate(L):
        ma += g["moved_alone"](x.intervals)
        for r in range(R_):
            for e, p in enumerate(x.intervals): z = (int(p.passes), int(at.get((q, r, e), 0)), int(g["moved_beside"](x.intervals, R_, r, e))); rows[z] = rows.get(z, 0) + 1
    t, e = g["timed"](sel, B, D, K); O_[f"{i}:{K}"] = dict(arch=j["arch"], B=B, D=D, K=K, loads=len(sel), intervals=[[*z, c] for z, c in sorted(rows.items())], write_alone_B=alone, moved_alone_B=int(ma), barriers_per_batch=sum(len(x.intervals) for x in L) * R_, time_us=t, cores=[g["net"]().tiles(ls, c) for ls, c in sel])
json.dump(O_, open(OUTF, "w"))
