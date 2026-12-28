""
import base64
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model


def main():
    host, bundle_path, capture_path, chip, neurons = sys.argv[1:6]
    pairs = [tuple(int(x) for x in a.split(",")) for a in sys.argv[6:]]
    sys.path.insert(0, host)
    import odin_board_driver as driver
    import odin_deployment_bundle as bundle
    import odin_deployment_encoding as encoding
    import odin_deployment_executor as executor
    from mimarsinan.chip_simulation.odin_fpga.chip_configs import chip_config_named
    from mimarsinan.chip_simulation.odin_fpga.kernel_sim import KERNEL_TB, SHIPPED_FIFO_WORDS
    from mimarsinan.chip_simulation.odin_fpga.kernel_registers import SHIPPED_CAPTURE_WORDS
    from mimarsinan.chip_simulation.odin_rtl.capture import parse_capture
    from mimarsinan.chip_simulation.odin_rtl.stimulus import write_stimulus
    from mimarsinan.chip_simulation.odin_rtl.toolchain import build_testbench, run_testbench
    import math
    import tempfile
    from pathlib import Path

    def run_kernel_program(ops, *, n_cores, sources):


        with tempfile.TemporaryDirectory() as scratch:
            stim = Path(scratch) / "odin_kernel_stim.hex"
            count = write_stimulus(stim, list(ops))
            build = build_testbench(n_cores=n_cores, token_count=count, engine=None, tb_name=KERNEL_TB,
                                    rtl_sources=list(sources),
                                    extra_params={"CAPWORDS": SHIPPED_CAPTURE_WORDS, "FIFOWORDS": SHIPPED_FIFO_WORDS,
                                                  "N": int(neurons), "M": int(math.log2(int(neurons)))})
            run = run_testbench(build, stim, timeout_s=3600.0)
        return parse_capture(run.stdout), build, run
    from mimarsinan.chip_simulation.odin_rtl.stimulus import decode_ops
    import struct

    doc = json.load(open(bundle_path))
    cap = json.load(open(capture_path))
    answers = {(int(r["core"]), int(r["sample"])): r["events"] for r in cap["runs"]}
    enc = encoding.encoding_of_bundle(doc)
    cycles = int(doc["cycles_per_sample"])
    length = int(doc["chip_config"]["simulation_length"])
    rasters = {int(e["index"]): e["entry_raster"] for e in doc["samples"]}
    plans = {int(p["core"]): p for p in bundle.pass_plans(doc)}
    order = [int(c) for c in doc["pass_order"]]
    sources = list(chip_config_named(chip).rtl_sources())
    out = []
    for core, sample in pairs:
        outputs = {}
        for c in order:
            p = plans[c]
            if c == core:
                break
            ev = [tuple(e) for e in answers[(c, sample)]]
            run = executor._run_dict(p, cycles, length)
            counts = driver.fold_events(ev, run)
            outputs[c] = [tuple(counts.get((0, cy, bundle.PASS_CORE, n), 0) for n in range(int(p["neurons"])))
                          for cy in range(cycles)]
        plan = plans[core]
        slots = executor.transcode_slots(doc, plan, outputs, rasters[sample])
        tokens = list(bundle.pass_stimulus_tokens(plan, slots, encoding=enc, sample=0, cycles_per_sample=cycles))
        census = executor.token_census(tokens, plan, enc)
        cdoc = next(cc for cc in doc["cores"] if int(cc["core"]) == core)
        raw = zlib.decompress(base64.b64decode(cdoc["program"]["data"]))
        prog = list(struct.unpack(f"<{len(raw) // 4}I", raw))
        assert prog[-1] == bundle.OP_END and tokens[-1] == bundle.OP_END
        ops = decode_ops(prog[:-1] + tokens)
        capture, build, _run = run_kernel_program(list(ops), n_cores=1, sources=sources)
        events = len(answers[(core, sample)])
        law = model.pass_cycles("gen", int(neurons), census, events) + 1.4 * (len(prog))
        row = {"core": core, "sample": sample, "census": census, "frozen_output_spikes": events,
               "rtl_events": len(capture.events), "rtl_enabled_cycles": int(capture.cycles),
               "law_cycles_program_plus_pass": law, "difference": int(capture.cycles) - law,
               "program_words": len(prog), "engine": build.engine}
        out.append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "census"}), flush=True)
    json.dump(out, open(os.environ.get("COSIM_OUT", "cosim_law_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
