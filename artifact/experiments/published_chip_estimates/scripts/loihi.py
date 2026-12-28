""
import json, sys, os
from dataclasses import replace
from pathlib import Path
from mimarsinan.deployment_record.schema import DeploymentRecord
from mimarsinan.deployment_record.platform_physics.resolve import resolve_platform_physics
from mimarsinan.deployment_record.platform_physics.hosts.description import host_description_block
from mimarsinan.deployment_record.cost.absolute.report import absolute_pricing_for_record, report_with_absolute_terms
from mimarsinan.deployment_record.cost.terms import DeploymentCostReport
RUNS = Path("/scratch/earlier_study/loihi_published/runs"); REC = Path("/work/research/earlier_study/experiments/loihi_published/records")
PUB = {"energy_mj": 0.66, "latency_s": 6.65e-3, "steps": 100}; out = dict(published=PUB, seeds=[])
for s in (0, 1, 2):
    r = DeploymentRecord.from_dict(json.loads((RUNS / f"t96_s{s}_phased_deployment_run/deployment_record.json").read_text())); pl = dict(r.identity.platform)
    pl["platform_physics_resolved"] = resolve_platform_physics("loihi", host_description_block("jetson_orin_nano_8gb")).to_dict(); r = replace(r, identity=replace(r.identity, platform=pl))
    rep = report_with_absolute_terms(DeploymentCostReport(segments=(), energy=(), latency=(), area=(), throughput=(), notes=()), absolute_pricing_for_record(r)).to_dict()
    old = json.loads((REC / f"reprice_t96_s{s}.json").read_text()); pick = lambda d, g, n: next(([t["band"][e] for e in ("low", "nominal", "high")] for t in d[g] if t["name"] == n and t.get("band")), None)
    out["seeds"].append(dict(seed=s, energy_mj=pick(rep, "energy", "energy_per_inference_mj"), latency_s=pick(rep, "latency", "e2e_latency_s"), stored_energy_mj=pick(old, "energy", "energy_per_inference_mj"), stored_latency_s=pick(old, "latency", "e2e_latency_s"), names=[t["name"] for g in ("energy", "latency") for t in rep[g]] if s == 0 else None, refused=[n[:200] for n in rep.get("notes", []) if n.startswith("refused")][:6]))
m = lambda k: [sum(q[k][e] for q in out["seeds"]) / 3 for e in range(3)] if all(q[k] for q in out["seeds"]) else None
for k, p in (("energy_mj", PUB["energy_mj"]), ("latency_s", PUB["latency_s"])):
    out[k] = m(k); out[k + "_over_measured"] = out[k] and [v / p for v in out[k]]; o = m("stored_" + k); out["stored_" + k + "_over_measured"] = o and [v / p for v in o]
Path(sys.argv[1]).write_text(json.dumps(out, indent=1)); print({k: v for k, v in out.items() if k != "seeds"}); print(out["seeds"][0])
