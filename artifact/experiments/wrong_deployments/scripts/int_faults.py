""
from deploy import *
import faults
from mimarsinan.chip_simulation.value_run import ValueHybridCoreFlow
from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC as VA
STEP = 250 if DEV == "cpu" else 2500
RUNS = Path("/archive/runs/tcad_deployed_20261227/routeb_runs_r20"); ROWS = RA / "routeb/rows_r20"


def law(m, rng):
    import dataclasses
    cores = [(s, i) for s in faults.neural(m) for i in range(len(s.hard_core_mapping.cores))]; at = rng.randrange(len(cores)); stage, i = cores[at]; core = stage.hard_core_mapping.cores[i]; mine = core.readout_law
    n = int(core.neurons_per_core - core.available_neurons); pair = lambda l: (int(l.m0[0]), int(l.shift[0]))
    for step in range(1, len(cores)):
        for other in rng.sample((at - step, at + step), 2):
            if 0 <= other < len(cores):
                s, j = cores[other]; theirs = s.hard_core_mapping.cores[j].readout_law
                if theirs is not None and pair(theirs) != pair(mine):
                    core.readout_law = dataclasses.replace(mine, m0=np.resize(theirs.m0[:1], mine.columns), shift=np.resize(theirs.shift[:1], mine.columns))
                    return f"stage {stage.name}, core {i} ({n} neurons): multiplier and shift {pair(theirs)} of core {j} of stage {s.name} instead of {pair(mine)}"
    return None


if __name__ == "__main__":
    net, kind, seeds, out = sys.argv[1:5]; name = f"{net}.T-INT.b.B3.256x256"; run = next((RUNS / name).glob("*_run")); row_ = ROWS / name
    x, y = harvest.e01_inputs(inventory.member(net)); y = np.asarray(y); W = np.load(row_ / "packed_fp64.npy"); folder = Path(tempfile.mkdtemp(prefix="int_", dir=D / "tmp"))
    with contextlib.redirect_stdout(io.StringIO()): pipe = harvest.pipeline_shim(json.loads((row_ / "config.json").read_text()), folder)
    pipe.config["device"] = "cpu"; ir = entry(run, "Soft Core Mapping.ir_graph"); un = entry(run, "Soft Core Mapping.ir_graph_unbounded"); cores = entry(run, "Model Configuration.platform_constraints_resolved")["cores"]
    lo, hi = map(int, seeds.split("-"))
    for seed in range(lo, hi):
        path = Path(out) / f"fault-{kind}_int-{net}_{seed:03d}.json"; t0 = time.time()
        if path.exists(): continue
        m = entry(run, "Hard Core Mapping.hard_core_mapping") if "Hard Core Mapping.hard_core_mapping" in json.loads((run / "metadata.json").read_text()) else harvest._ProgramUnpickler(open(run / "Hard Core Mapping.hard_core_mapping.pickle", "rb")).load()
        if kind == "none": place = "no fault"
        else: place = (law if kind == "law" else faults.PLANT[kind])(m, random.Random(f"silent:int:{kind}:{net}:{seed}"))
        with contextlib.redirect_stdout(io.StringIO()): rep, _ = run_static_program_check(pipe, ir, m, cores=cores, unbounded_ir=un.get("ir"), law_inputs=un.get("law_inputs"))
        v = verdict(rep); del rep; t1 = time.time()
        with gpu_slot() as dev:
            flow = ValueHybridCoreFlow(m, device=torch.device(dev), dtype=VA.core_dtype)
            with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()): O = torch.cat([flow(x[i:i + STEP].to(dev, VA.input_dtype)).double().cpu() for i in range(0, len(x), STEP)]).numpy()
            del flow
        p, q = O.argmax(1), W.argmax(1); n = len(O)
        rec = {"kind": "fault", "network": f"int-{net}", "rule": f"fault-{kind}", "seed": seed, "place": place, "commit": (WT / "COMMIT").read_text().strip()[:8], "draw": {"semantics": "value", "cores": [[c["max_axons"], c["max_neurons"], c["count"]] for c in cores]},
               "off": {"passes": sum(s.kind == "neural" for s in m.stages), "static": v, "images": n, "class_outputs": int(O.size), "class_outputs_differ": int((O != W).sum()), "codes": int(O.size), "codes_differ": int((O != W).sum()), "images_with_a_difference": int((O != W).any(1).sum()), "classes_differ": int((p != q).sum()),
                       "correct": int((p == y).sum()), "correct_reference": int((q == y).sum()), "lost": int(((q == y) & (p != y)).sum()), "gained": int(((q != y) & (p == y)).sum()), "outputs_digest": asha(O), "check_s": round(t1 - t0, 1), "run_s": round(time.time() - t1, 1)}, "wall_s": round(time.time() - t0, 1), "rss_gb": rss()}
        write_json(path, rec); f = rec["off"]; print(path.stem, place, {k: f[k] for k in ("passes", "codes_differ", "images_with_a_difference", "classes_differ", "correct", "correct_reference", "check_s", "run_s")}, v, flush=True); del m; release()
