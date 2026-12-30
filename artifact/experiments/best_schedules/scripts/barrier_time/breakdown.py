""
import json, sys; sys.path.insert(0, "records/refinement/barrier_time/scripts"); from model import *
P, bad, chk = load(); D = {(p.id, p.K): p for p in P}; T6 = json.load(open("records/revision/equal_area/out/table6.json"))["table6"]; C = json.load(open(BR + "/out/constants.json")); OWNER = {"R18-w100": "k137", "R18-w071": "k113", "R10-s128_224_256_256": "s_R10-s128_224_256_256_N242_B16", "R18-w050": "s_R18-w050_N242_B16"}
out = dict(units="time us, energy uJ, per inference (batch time over batch size)", tree="frozen-rc3 0ed6a390", chip="COMPASS-geometry study chip, 256 x 64 cores, 40 KB buffer, one DDR4-2400 device where weights are rewritten",
    parts_time=dict(barriers="passes minus one per run, times 465 ns", weight_writes="rewritten weight bytes per inference at the write port, 0.343 ns per byte (the DRAM delivers a byte in 0.222 ns, so the port is the slower)",
        compute_steps="one step of 87.9 ns per pass", output_stage="ReLU, residual additions and pooling at the cores' outputs", kept_values_over_DRAM="values kept between two weight loads, written to and read from the DRAM at 0.222 ns per byte",
        host_link="network input and output over the host link", on_chip_buffer="0: the estimate gives no time to the on-chip buffer or the on-chip network, the step and the barrier have to cover them", host_work="0: no operation of these networks runs on the host"),
    parts_energy=dict(barriers="1 nJ per barrier (our estimate, no chip publishes one) plus static power over the barriers' time", weight_writes="DRAM transfer, cell writes and core programming plus static power over the write time", other="everything else"),
    closed_form_check=dict(off_nominal_points=chk[0], largest_relative_time_error=chk[1], largest_relative_energy_error=chk[2]), designs={})
NAMES = {"fill": "ResNet-10 128-224-256-256, single load", "x1": "ResNet-18 x1, multi-pass", "x07": "ResNet-18 x1/sqrt2, multi-pass", "half": "ResNet-18 x1/2, single load", "big": "ResNet-18 x1 on 740 cores, single load"}; worst = 0
for a, nm in NAMES.items():
    for K in (1, 16, 64):
        d = T6[str(K)][a]; p = D[d["job"], K]; q = p.q; own = "s_R18-w100_N740_B16" if a == "big" else OWNER[p.arch]; c = C[own]["constants"]; g = lambda k: q.get(k, 0.0) or 0.0; u = 1e6
        tt = dict(barriers=p.barriers * B0 * 1e-3, weight_writes=p.WB * W0 * 1e-3, compute_steps=p.steps, output_stage=p.lane, kept_values_over_DRAM=p.kept, host_link=p.link, on_chip_buffer=0.0, host_work=0.0)
        carry = (g("carry_in_bytes") + g("carry_out_bytes")) * (p.store == "one"); act = c.get("e_store_active_per_byte", 0.0)
        en = dict(barrier_signal=p.barriers * c["e_sync_barrier"] * u, multiply_accumulate=g("synaptic_events") * c["e_mac"] * u, output_stage=g("lane_ops") * c["e_lane_op"] * u, on_chip_buffer=g("carry_onchip_bytes") * c["e_carry_buffer_per_byte"] * u, kept_values_over_DRAM=carry * (c["e_dma_per_byte"] + act) * u,
            write_DRAM_transfer=p.WB * (c["e_dma_per_byte"] + act) * u, write_cells_and_cores=p.wr - p.WB * (c["e_dma_per_byte"] + act) * u, host_and_link=p.host); dyn = p.dyn + p.barriers * ES; rest = dyn - sum(en[k] for k in ("barrier_signal", "multiply_accumulate", "output_stage", "on_chip_buffer", "kept_values_over_DRAM"))
        st = {"static_during_" + k: p.watts * v for k, v in tt.items() if v}; e3 = dict(barriers=en["barrier_signal"] + p.watts * tt["barriers"], weight_writes=p.wr + p.watts * tt["weight_writes"]); e3["other"] = p.e0 - e3["barriers"] - e3["weight_writes"]
        t3 = dict(barriers=tt["barriers"], weight_writes=tt["weight_writes"]); t3["other"] = sum(v for k, v in tt.items() if k not in t3)
        err = max(abs(sum(tt.values()) / d["time_us"] - 1), abs((sum(en.values()) + sum(st.values())) / d["energy_uJ"] - 1), abs(sum(t3.values()) / d["time_us"] - 1), abs(rest) / d["energy_uJ"]); worst = max(worst, err)
        out["designs"].setdefault(a, dict(name=nm, batches={}))["batches"][str(K)] = dict(plan=p.id, inputs_in_flight=p.B, passes_per_inference=p.passes, barriers_per_inference=p.barriers, writing_passes_per_batch=p.written, written_bytes_per_inference=p.WB, kept_bytes_over_DRAM=carry if p.store == "one" else 0,
            time=dict(total=d["time_us"], split=t3, fine=tt, share_of_barriers=tt["barriers"] / d["time_us"]), energy=dict(total=d["energy_uJ"], split=e3, fine={**en, **st}), static_power_mW=p.watts * 1e3, host_idle_uJ_not_included=d["host_idle_uJ"])
        print(f"{a:5s} K{K:3d} total {d['time_us']:8.1f} = bar {t3['barriers']:6.1f} + wr {t3['weight_writes']:7.1f} + other {t3['other']:5.1f} | E {d['energy_uJ']:7.1f} = {e3['barriers']:5.2f} + {e3['weight_writes']:7.1f} + {e3['other']:6.1f} | fine", {k: round(v, 2) for k, v in tt.items() if v}, {k: round(v, 2) for k, v in en.items() if v > .005})
out["largest_relative_distance_of_the_sums_from_the_printed_totals"] = worst; print("worst", worst)
f, x = (out["designs"][a]["batches"]["64"]["time"] for a in ("fill", "x1")); out["gap_at_batch_64"] = {k: f["split"][k] - x["split"][k] for k in f["split"]} | {"total": f["total"] - x["total"]}; print("gap", out["gap_at_batch_64"])
json.dump(out, open(sys.argv[1], "w"), indent=1)
