""
import json, hashlib, time, collections
W = "records/revision/published_compilers"; P = "artifact/figures/data/fig_compare.json"
R = json.load(open(W + "/results.json")); D = json.load(open(P)); sha = hashlib.sha256(open(W + "/results.json", "rb").read()).hexdigest(); T = R["counts"]
KIND = [
    ("Computes the network", "Correct", "done", ["computes the network"]),
    ("Operators without instructions", None, "partial", ["compiled, operators without instructions", "compiled, outputs differ"]),
    ("Unlisted operator", "Unlisted operator", "stop", ["unlisted operator"]),
    ("Exceeds its largest chip", "Capacity", "stop", ["capacity"]),
    ("Graph step without end", "Never ends", "stop", ["path walk", "endless loop"]),
    ("Graph structure", None, "stop", ["graph structure"]), ("Grouped convolution", None, "stop", ["grouped convolution"]),
    ("Not defined at its fixed input", "Input size", "stop", ["not defined at its fixed 32 x 32 input"]),
    ("Crash", None, "stop", ["crash", "abort at an element-wise product", "crash after a pool size mismatch", "model file above 2 GB"]),
    ("Limit of our scripts", "Export", "script", ["limit of our scripts"])]


def ref(ptr): return {"source": f"{W}/results.json#{ptr}", "sha256": sha, "class": "MEASURED", "adopted": False, "in_ledger": False}


def tool(name, col, mode, version):
    c = T["C"][col]; left = dict(c["classes"]); seg = []
    for lab, short, kind, cls in KIND:
        d = {k: left.pop(k) for k in cls if k in left}
        if d: seg.append({"label": lab, "count": sum(d.values()), "kind": kind, **({"short": short} if short else {}), "classes": d, **ref(f"counts/C/{col}/classes")})
    assert not left, (col, left); assert sum(s["count"] for s in seg) == 80
    return {"tool": name, "role": "prior", "mode": mode, "version": version, "segments": seg, "done": {"value": c["compiled"], "of": 80, "word": "compiled", **ref(f"counts/C/{col}/compiled")},
            "stages": {s: {k: T[s][col][k] for k in ("accepted", "compiled", "computes", "of")} for s in ("A", "B", "C") if col in T[s]}}


ours = next(t for t in D["coverage"]["tools"] if t["role"] == "ours"); ours = dict(ours)
ours["pending"] = "stages 'compiled' and 'computes the network' are open: a later package fills them on the generic 22 nm SRAM chip, 1,000 cores of 256 x 256 (PROTOCOL.md, section 9). The counts here are stage 1 only (converted, before mapping) and must not stand beside the compiled counts of the other tools."
ours["stages"] = {s: {"accepted": None, "compiled": None, "computes": None, "of": n} for s, n in (("A", 15), ("B", 30), ("C", 80))}; ours["stages"]["C"]["accepted"] = 78
D["coverage"] = {"members": D["coverage"]["members"], "tools": [ours, tool("PIMCOMP-NN element", "pimcomp_element", "-p=element, with the last-node entry that its README asks for", "0cfbfa55"),
                 tool("PIMCOMP-NN batch", "pimcomp_batch", "-p=batch, its default", "0cfbfa55"), tool("CIMFlow", "cimflow", "cimflow run pipeline, its tutorial configuration, 32 x 32 (its fixed input)", "67f3da07")],
                 "separate_line_repaired_path_walk": {"what": "PIMCOMP-NN with our one-line repair of its path walk. Not the released tool", "element": tool("PIMCOMP-NN element, repaired", "pimcomp_element_with_repaired_path_walk", "-p=element", "0cfbfa55 and one repair"), "batch": tool("PIMCOMP-NN batch, repaired", "pimcomp_batch_with_repaired_path_walk", "-p=batch", "0cfbfa55 and one repair")},
                 "like_for_like": {"A": "15 networks at 32 x 32 whose operators all three tools list", "B": "30 networks at 224 x 224 on PIMCOMP-NN's list", "C": "all 80, each tool at its own input size (PIMCOMP-NN 224 or 256, CIMFlow 32)"},
                 "note": "Three stages: accepted, compiled for its own cores, computes the network. 'Computes the network' means instructions for every computing operator and, in PIMCOMP-NN's element mode, 200 of 200 inputs within 1e-5 of ONNX Runtime. CIMFlow has no path that executes a compiled network on data, so its instruction count decides. No failure is a limit of our scripts."}
D["name"] = "fig_compare"; D["built"] = time.strftime("%Y-%m-%dT%H:%M:%S%z"); D["corrected_by"] = "package C1, " + W
json.dump(D, open(W + "/fig_compare.corrected.json", "w"), indent=1, ensure_ascii=False)
for t in D["coverage"]["tools"]: print(t["tool"], t["done"]["value"], [(s["label"], s["count"], s["kind"]) for s in t["segments"]])
