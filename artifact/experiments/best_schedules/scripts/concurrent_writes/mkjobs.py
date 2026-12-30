""
import sys, json; sys.path[:0] = ["records/refinement/concurrent_writes/scripts", "records/refinement/barrier_elimination/scripts"]; from net import *
OV, SH = Path("records/refinement/concurrent_writes"), Path("records/refinement/barrier_elimination"); W, T = 256, 395; J = []
KEY = lambda o: {**({"write_bytes_beside_pass": W} if "W" in o else {}), **({"transfer_bytes_beside_pass": T} if "T" in o else {})}
def keys(n, sel, B, D, o):
    cop = {int(l): int(r) for ls, c in sel for l, r in zip(n.group(tuple(ls))["layer"], c) if l is not None}
    for l in [n.specs[i].perceptron_index for q in n.own for i in n.by[q]]:
        if l is not None: cop.setdefault(int(l), 1)
    return dict(layer_replication=True, carry_buffer_bytes=40960, layer_copies=dict(allocation="group", copies={str(l): cop[l] for l in sorted(cop)}), wavefront_group_ends=[n.levels.index(ls[-1]) for ls, _c in sel][: len(sel) - (0 if n.own else 1)], unshared_layers_share_passes=True, group_serves_batch=True, batch_pipeline_slots=B, products_per_barrier=D, max_schedule_passes=32768, **KEY(o))
if __name__ == "__main__":
    P = json.load(open(SH / "deploy/plans.json"))
    for a, m in (("R18-w071", "x07"), ("R18-w100", "x1"), ("R10-w100", None)):
        n = Net(a); E = json.load(open(OV / f"out/estimate_{a}.json"))
        for k, v in E.items():
            K, o = int(k.split("|")[0].split()[1]), k.split("|")[1].replace("none", "")
            if "Z" in o: continue
            J.append(dict(id=f"e_{a}_K{K}_{o or 'none'}", arch=a, N=242, B=v["B"], D=v["D"], side="rewrite", keys=keys(n, v["sel"], v["B"], v["D"], o), src=[], estimate=v["time_us"], at=K))
        if m:
            old = next(j for f in (SH / "out/b40").glob("j_rewrite*.json") for j in json.load(open(f)) if j["id"] == P[m]["id"])
            for o in ("", "W", "T", "WT"): J.append({**old, "id": f"p_{a}_{o or 'none'}", "keys": {**old["keys"], **KEY(o)}, "at": 64})
    json.dump(J, open(sys.argv[1], "w")); print(len(J), [j["id"] for j in J])
