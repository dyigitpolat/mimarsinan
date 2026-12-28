""
from lib import *
import pickle, r18s, b_net, b_params
from mimarsinan.models.spiking.hybrid.stage_io import HybridStageIOMixin
from mimarsinan.pipelining.core.simulation_factory import build_hybrid_mapping_for_pipeline, build_spiking_hybrid_flow
mode, name = sys.argv[1:3]; base = D / "b_runs" / name; prog = base / "programs"; prog.mkdir(exist_ok=True, parents=True)


def pipeline(k):
    ""
    p = shim(json.loads((base / "map/config.json").read_text()), "b"); p.config["membrane_leak"], p.config["membrane_leak_amount"] = "arithmetic_shift", int(k); p.config["lif_membrane_readout"] = False; return p


def structure(m):
    neural = [s for s in m.stages if s.kind == "neural"]; seg = {}
    for s in neural: seg.setdefault(s.schedule_segment_index or 0, []).append(s)
    from mimarsinan.mapping.weight_programming import weight_programming_report
    w = weight_programming_report(m); return dict(stages=len(m.stages), segments=len(seg), passes=len(neural), host_operations=sum(s.kind == "compute" for s in m.stages), programming={k: getattr(w, k) for k in ("neural_stages", "programming_events", "params_programmed", "params_unique", "reuse_factor")}, most_cores_in_a_pass=max(harvest._physical(hc) and sum(harvest._physical(c) for c in s.hard_core_mapping.cores) for s in neural for hc in s.hard_core_mapping.cores[:1]))


if mode == "build":
    par, plan, count = torch.load(sys.argv[3]), sys.argv[4], int(sys.argv[5]); run = run_folder(base / "map"); t0 = time.time()
    ir, ref, pc = entry(run, "Soft Core Mapping.ir_graph"), entry(run, "Soft Core Mapping.ir_graph_unbounded"), entry(run, "Model Configuration.platform_constraints_resolved"); topo = par["topo"]
    b_params.patch(ir, topo, par["params"]); b_params.patch(ref["ir"], topo, par["params"]); got = b_params.params(ir, topo); assert all(torch.equal(a[0], b[0]) and torch.equal(a[1], b[1]) and a[2] == b[2] for a, b in zip(got, par["params"]))
    pipe = pipeline(par["k"]); assert int(pipe.config["simulation_steps"]) == par["T"], "the window of the session is not the fine-tuned network's"
    core = dict(pc["cores"][0]); core["count"] = count or 200000; pc.update(cores=[core], allow_scheduling=plan != "single", max_schedule_passes=65536)
    if plan == "half": pc["position_multiplexing"] = False
    for k in ("cores", "allow_scheduling", "max_schedule_passes", "position_multiplexing"):
        if k in pc: pipe.config[k] = pc[k]
    m = build_hybrid_mapping_for_pipeline(ir, dict(pc), pipeline_config=pipe.config); t1 = time.time(); s = structure(m)
    if plan == "single" and not count: core["count"] = s["most_cores_in_a_pass"]
    from mimarsinan.pipelining.core.gates.static_program_gate import run_static_program_check
    os.makedirs(prog / plan, exist_ok=True); pipe.working_directory = str(prog / plan); pickle.dump(m, open(prog / plan / "program.pickle", "wb"))
    rep, certs = run_static_program_check(pipe, ir, m, cores=pc["cores"], compile_wall_s=t1 - t0, unbounded_ir=ref["ir"], unbounded_note=ref.get("note"), law_inputs=ref.get("law_inputs"))
    cells = {b: v.core_matrix.size for b, v in ir.weight_banks.items()}; relays = [c for c in ir.get_neural_cores() if getattr(c, "_depth_relay", False)]; one = {id(c.core_matrix): c.core_matrix.size for c in relays}
    write_json(prog / plan / "build.json", dict(name=name, plan=plan, params=sys.argv[3], params_sha256=sha(sys.argv[3]), cores_declared=core, T=par["T"], leak=["arithmetic_shift", par["k"]], structure=s, bank_cells=int(sum(cells.values())), banks=len(cells), relay_cores=len(relays), relay_cells=int(sum(c.core_matrix.size for c in relays)), neural_cores=len(ir.get_neural_cores()),
        thresholds=[p[2] for p in par["params"]], certificates=certs, program_sha256=sha(prog / plan / "program.pickle"), tree=tree_state(), build_s=round(t1 - t0, 1), check_s=round(time.time() - t1, 1), rss_gb=rss()))
    print(json.dumps(json.loads((prog / plan / "build.json").read_text()), indent=1)[:6000])
elif mode in ("run", "sim"):
    def per_layer(ir, nodes, n):
        ""
        out = {}
        for c in ir.get_neural_cores():
            if c.perceptron_index is None or int(c.id) not in nodes: continue
            ch, pos = shapes[int(c.perceptron_index)]; b = out.setdefault(int(c.perceptron_index), torch.full((n, pos * ch), float("nan"), dtype=torch.float64)); l, h = c.perceptron_output_slice; at_ = int(c.perceptron_output_column) * ch; assert torch.isnan(b[:, at_ + l:at_ + h]).all(); b[:, at_ + l:at_ + h] = nodes[int(c.id)]
        return out
    plan = sys.argv[3]; a = sys.argv[4:]; lo, hi, out = int(a[0]), int(a[1]), Path(a[2]); shuffle = "shuffle" in a; out.mkdir(parents=True, exist_ok=True)
    b = json.loads((prog / plan / "build.json").read_text()); assert b["program_sha256"] == sha(prog / plan / "program.pickle"); m = harvest._ProgramUnpickler(open(prog / plan / "program.pickle", "rb")).load(); par = torch.load(b["params"]); ir = b_params.patch(entry(run_folder(base / "map"), "Soft Core Mapping.ir_graph"), par["topo"], par["params"])
    pipe = pipeline(par["k"]); flow = build_spiking_hybrid_flow(pipe, m).eval(); T = par["T"]; x, y = development(name.split("_")[0]); x, y = x[lo:hi], y[lo:hi]; encode, trains = HybridStageIOMixin._encode_segment_input, []
    def encoded(self, stage, rates, spikes, **k):
        t = encode(self, stage, rates, spikes, **k)
        if shuffle:
            n = t.sum(0).clone(); g = torch.Generator().manual_seed(7000000 + at); t = torch.gather(t, 0, torch.argsort(torch.rand(t.shape, generator=g), dim=0)); assert torch.equal(t.sum(0), n)

        for sl in stage.input_map:
            if int(sl.node_id) == 0 and (not trains or sl.size > trains[0].shape[-1]): trains[:] = [t[..., sl.offset:sl.offset + sl.size].detach().clone()]
        return t
    HybridStageIOMixin._encode_segment_input = encoded; B = int(os.environ.get("BATCH", "25")); O, L, layers, diff, bad, total, active, t0 = [], [], {}, 0, 0, 0, 0.0, time.time(); shapes = {}
    for c in ir.get_neural_cores():
        if c.perceptron_index is not None: v = shapes.get(int(c.perceptron_index), (0, 0)); shapes[int(c.perceptron_index)] = (max(v[0], c.perceptron_output_slice[1]), max(v[1], int(c.perceptron_output_column) + 1))
    order = sorted(shapes); last = order[-1]
    for i in range(0, len(x), B):
        s = x[i:i + B]; at = lo + i; nodes = {}; trains.clear()
        def recorder(stage, counts):
            for sl in stage.output_map: nodes[int(sl.node_id)] = counts[:, sl.offset:sl.offset + sl.size].detach().cpu().double().clone()
        flow.stage_count_recorder = recorder
        with torch.no_grad(): o = flow(s).double().numpy()
        on = per_layer(ir, nodes, len(s)); assert not torch.isnan(on[last]).any(); O.append(o); L.append(on[last].numpy().astype(np.uint8))
        if mode == "sim":
            c = par["topo"][0][5]; w = trains[0].float(); e = torch.zeros(T, len(s), c * 1024); e[..., :w.shape[-1]] = w; e = e.reshape(T, len(s), c, 32, 32); P = par["params"]
            mine = b_net.run(e, par["topo"], [p[0] for p in P], [p[1] for p in P], [p[2] for p in P], par["k"], keep=True)
            for k, v in zip(order, mine):
                if k not in on: continue
                v = v.reshape(len(s), v.shape[1], -1).permute(0, 2, 1).reshape(len(s), -1).double(); assert v.shape == on[k].shape; seen = ~torch.isnan(on[k]); n = par["topo"][order.index(k)][0]; l = layers.setdefault(n, [0, 0]); l[0] += int(seen.sum()); l[1] += int((v[seen] != on[k][seen]).sum()); active += float((v[seen] > 0).sum())
            total, diff = (sum(l[z] for l in layers.values()) for z in (0, 1))
        print(i + len(s), round(time.time() - t0, 1), flush=True)
    O, L = np.concatenate(O), np.concatenate(L); tag = f"{mode}_{plan}{'_shuffle' if shuffle else ''}_{lo:05d}_{hi:05d}"; np.savez(out / f"{tag}.npz", outputs=O, last=L)
    write_json(out / f"{tag}.json", dict(name=name, plan=plan, shuffle=shuffle, images=[lo, hi], correct=int((O.argmax(1) == y).sum()), layers=layers, counts_compared=total, counts_differ=diff, active_share=round(active / max(total, 1), 4), program_sha256=b["program_sha256"], leak=b["leak"], T=T, tree=tree_state(), s=round(time.time() - t0, 1), rss_gb=rss())); print(open(out / f"{tag}.json").read())
else:
    out = Path(sys.argv[3]); y = development(name.split("_")[0])[1]; R = {}
    def joined(tag):
        ps = sorted(out.glob(f"{tag}_[0-9]*.npz")); at = 0; Z = []
        for p in ps: l, h = map(int, p.stem.split("_")[-2:]); assert l == at, (p, at); at = h; Z.append(np.load(p))
        return {k: np.concatenate([z[k] for z in Z]) for k in ("outputs", "last")} if Z else None
    A = joined("run_single")
    for tag in ("run_single", "run_half", "run_single_shuffle"):
        Z = joined(tag)
        if Z is None: continue
        n = min(len(Z["outputs"]), len(A["outputs"])); o, a = Z["outputs"][:n], A["outputs"][:n]
        R[tag] = dict(images=n, correct=int((Z["outputs"].argmax(1) == y[:len(Z["outputs"])]).sum()), accuracy=round(100 * float((o.argmax(1) == y[:n]).mean()), 2), class_outputs=int(o.size), class_outputs_differ=int((o != a).sum()), images_differ=int((o != a).any(1).sum()), last_layer_counts=int(Z["last"][:n].size), last_layer_counts_differ=int((Z["last"][:n] != A["last"][:n]).sum()), classes_differ=int((o.argmax(1) != a.argmax(1)).sum()))
    sims = [json.loads(p.read_text()) for p in sorted(out.glob("sim_*.json"))]
    if sims: R["network_step_by_step"] = dict(images=sum(s["images"][1] - s["images"][0] for s in sims), counts_compared=sum(s["counts_compared"] for s in sims), counts_differ=sum(s["counts_differ"] for s in sims))
    for p in ("single", "half"):
        b = json.loads((prog / p / "build.json").read_text()); R["build_" + p] = {k: b[k] for k in ("cores_declared", "structure", "bank_cells", "relay_cores", "relay_cells", "T", "leak", "certificates")}
    write_json(out / "B.json", R); print(json.dumps(R, indent=1)[:5000])
