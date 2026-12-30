""
import price as M, json, sys
from pathlib import Path
from mimarsinan.deployment_record.platform_physics.profile import PlatformPhysics
from mimarsinan.deployment_record.cost.host_terms import chip_store_table
from mimarsinan.deployment_record.cost.absolute.formulas import ENERGY_COMPONENTS
J = {j["id"]: j for j in json.loads(Path(M.KDIR.parent.parent / "refinement/barrier_time/out/jobs.json").read_text())}; out = {}
for i in ("k137", "k113", "s_R10-s128_224_256_256_N242_B16", "s_R18-w050_N242_B16", "s_R18-w100_N740_B16"):
    j = J[i]; P = M.PB(j["arch"]); st = json.loads(Path(M.KDIR.parent.parent / f"refinement/barrier_time/out/price/{i}.json").read_text())["store"]; decl = dict(j["keys"]); decl.setdefault("carry_input_slots", 16)
    pl = P.platform("study", st, [{"count": j["N"], "has_bias": True, "max_axons": 256, "max_neurons": 64}], 64, decl, 40960); ph = PlatformPhysics.from_dict(pl["platform_physics_resolved"]); ph, _ = ph.at_carry_buffer(40960)
    names = {c for c, _f, _l in ENERGY_COMPONENTS} | {"e_mac", "t_cycle", "t_sync_barrier", "t_lane_op", "t_store_per_byte", "t_program_per_byte", "p_static_per_core", "p_static_global", "p_store_idle", "p_carry_buffer_static_per_byte", "e_store_active_per_byte", "e_write_per_cell", "e_core_program", "e_dma_per_byte", "e_readout_per_byte"}
    out[i] = dict(store=st, constants={n: ph.band(n).nominal for n in sorted(names) if ph.has(n)}, table=[(c, [str(x) for x in f], l) for c, f, l in chip_store_table(ph, ENERGY_COMPONENTS) if ph.has(c)])
json.dump(out, open(sys.argv[1], "w"), indent=0); print(json.dumps(out["k137"], indent=0)[:3500]); print(out["s_R10-s128_224_256_256_N242_B16"]["constants"])
