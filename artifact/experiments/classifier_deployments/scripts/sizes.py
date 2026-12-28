""
import json, sys, time
import lib as L


def plain(model, side):
    ""
    import torch
    from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING
    from mimarsinan.torch_mapping.converter import trace_and_convert
    return L.quiet(lambda: trace_and_convert(model, (3, side, side), torch.device("cpu"), encoding_layer_placement="subsume", packaging=MVM_PACKAGING, witness=False, decompose_leaf_modules=False)).flow.eval()


name = sys.argv[1]; row = next(m for m in json.loads((L.HERE / "roster.json").read_text()) if m["network"] == name); out = {"network": name}
sides = {}
for kind, side in (("integer", row["side"]), ("real", row["full"]), *((("real", 32),) if name in json.loads((L.COMPILERS / "results.json").read_text())["sets"]["A"] else ())): sides.setdefault(side, []).append(kind)
for side, kinds in sides.items():
    model, facts = L.load_network(name, side); t = time.time(); flow = plain(model, side); convert = time.time() - t; network = L.ladder_network(name, flow, side)
    for kind in kinds:
        p = L.chip(L.CHIP, **({"activation_bits": 8, "readout_law": dict(L.LAW)} if kind == "integer" else {})); t = time.time()
        c = L.LD.shape_census(network, p, wire_census=False)
        out[f"{kind}:{side}"] = {"convert_s": round(convert, 1), "layout_s": round(time.time() - t, 1), "softcores": len(c.softcores), "axons": sum(int(s.input_count) for s in c.softcores), "neurons": sum(int(s.output_count) for s in c.softcores),
                                 "cells": c.as_mapped_cells, "weights": c.logical_cells, "macs": network.host_census["onchip_macs"] + network.host_census["host_macs"], "peak_gib": L.rss()}
L.write = (L.HERE / "sizes").mkdir(exist_ok=True); (L.HERE / "sizes" / f"{name}.json").write_text(json.dumps(out, indent=1)); print(name, round(time.time() - L.T0), "s", L.rss(), "GiB", flush=True)
