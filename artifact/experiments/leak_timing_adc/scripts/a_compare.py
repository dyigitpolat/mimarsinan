""
import contextlib
from lib import *
if sys.argv[1] == "sum":
    out = Path(sys.argv[2]); res = {}
    for key in ("C1.T-LIF.a.B0.256x256", "C1.T-LIF.at.B0.256x256"):
        parts = sorted(out.glob(f"{key}_*.json")); r = {}; at = 0
        for p in parts:
            d = json.loads(p.read_text()); assert d["images"][0] == at, (p, at); at = d["images"][1]
            for k in ("neuron_windows", "count_mismatches", "entries", "entry_mismatches", "count_mismatches_with_equal_entries", "classes_differ", "classes_differ_with_equal_entries", "correct_network", "correct_deployed"): r[k] = r.get(k, 0) + d[k]
            r.setdefault("images_with_mismatch", []).extend(d["images_with_mismatch"]); r.setdefault("images_with_entry_mismatch", []).extend(d["images_with_entry_mismatch"]); r.setdefault("edges", []).extend(d["entry_edges"])
            for k in ("max_abs_delta_class_outputs_images_with_equal_counts", "largest_count_delta"): r[k] = max(r.get(k, 0), d[k])
            r["equals_record"] = r.get("equals_record", True) and d["equals_record"]; r["T"] = d["T"]
        if parts: r.update(images=at, images_without_any_difference=at - len(r["images_with_mismatch"]), largest_distance_to_the_rounding_edge=max([e["distance"] for e in r["edges"]], default=0)); r["edges"] = r["edges"][:20]; res[key] = r
    write_json(out / "A.json", res); print(json.dumps({k: {a: (b if not isinstance(b, list) else len(b)) for a, b in v.items()} for k, v in res.items()}, indent=1)); sys.exit()
from mimarsinan.certification.randomized.executors import per_neuron
from mimarsinan.chip_simulation.hybrid_run.output_decode import executor_output_values
from mimarsinan.mapping.support.host_kernel_evaluation import twin_as_program
from mimarsinan.models.nn.activations.ttfs_spiking import _channel_broadcast_view
from mimarsinan.models.nn.lif_kernels import measurement_plane
from mimarsinan.models.spiking.hybrid.stage_io import HybridStageIOMixin
from mimarsinan.pipelining.core.deployment_plan import DeploymentPlan
from mimarsinan.spiking import segment_policies as SP
from mimarsinan.spiking.lif_utils import arm_integer_membrane_lattice
key, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
rowdir = {"a": RA / "routeb/rows_r20", "at": RA / "tlif_tuned/rows_r20"}[key.split(".")[2]] / key
src = run_folder(Path("/scratch/tcad/cut/tread_lock/programs") / key)
cfg = json.loads((rowdir / "config.json").read_text()); cfg["datasets_path"] = str(common.DATASETS_PATH)
x, y = development(key.split(".")[0]); x, y = x[lo:hi], y[lo:hi]
pipe = shim(cfg, "a"); plan = DeploymentPlan.of(pipe); T = int(pipe.config["simulation_steps"])
ir = entry(src, "Soft Core Mapping.ir_graph"); program = harvest.load_mapping({"working_directory": str(src)})
fused = entry(src, "Normalization Fusion.fused_model"); pc = entry(src, "Model Configuration.platform_constraints_resolved")
step = next(s for n, s in pipe.steps if n == "Soft Core Mapping"); before = {k: v.clone() for k, v in fused.state_dict().items()}
step._apply_negative_boundary_policy = lambda _m: None
step._prepare_mapping(fused, pc, plan, phase=lambda _n: contextlib.nullcontext(), report=False)
after = fused.state_dict(); changed = [k for k in after if k not in before or before[k].shape != after[k].shape or not torch.equal(before[k], after[k])]
model = fused.eval(); arm_integer_membrane_lattice(model)
flow, dtype, kind, arithmetic = harvest.executor(harvest._row(key), cfg, program, D / "tmp" / f"shim_{key}_{lo}_{os.getpid()}")
perceptrons = list(model.get_perceptrons()); own = SP.RoundedStaircaseFunction


class Entry:
    ""
    seen, given = [], None
    @classmethod
    def apply(cls, rate, levels):
        r = own.apply(rate, levels); cls.seen.append((rate.detach().double() * levels, torch.round(r.detach().double() * levels)))
        return r if cls.given is None else (cls.given[len(cls.seen) - 1].to(rate.dtype) / levels).reshape(rate.shape)


SP.RoundedStaircaseFunction = Entry; stage_entries = []; encode = HybridStageIOMixin._encode_segment_input
def encoded(self, stage, rates, spikes, **k):
    t = encode(self, stage, rates, spikes, **k); stage_entries.append((rates.detach().double() * T, t.detach().double().sum(0) if t.shape[0] == T and t.dim() == 3 else None)); return t
HybridStageIOMixin._encode_segment_input = encoded


def capture(m, s):
    held = {}
    def hook(i, p):
        def f(_m, _i, o):
            scale = torch.as_tensor(p.activation_scale, dtype=o.dtype); held[i] = ((o / scale if scale.dim() == 0 else o / _channel_broadcast_view(scale, o)) * T).detach().double().clone()
        return f
    hs = [p.activation.register_forward_hook(hook(i, p)) for i, p in enumerate(perceptrons)]
    try:
        with torch.no_grad(): held[-1] = m(s).detach().double()
    finally:
        for h in hs: h.remove()
    return held


def differing(held, on, n):
    miss = {}
    for pi, c in on.items():
        v = held[pi]; v = v.reshape(n, v.shape[1], -1).permute(0, 2, 1).reshape(n, -1) if v.dim() > 2 else v; assert v.shape == c.shape, (pi, v.shape, c.shape)
        r = torch.round(v); rec["off_integer"] = max(rec["off_integer"], float((v - r).abs().max())); rec["largest_count_delta"] = max(rec["largest_count_delta"], float((r - c).abs().max())); miss[pi] = (r != c).sum(1)
    return miss


rec = dict(row=key, images=[lo, hi], T=T, executor=kind, arithmetic=arithmetic.line(), tree=tree_state(), changed_by_preparation=changed[:20], model_sha=sha(src / "Normalization Fusion.fused_model.pt"), program_sha=sha(src / "hybrid_mapping.pickle"),
           layers={}, neuron_windows=0, count_mismatches=0, off_integer=0.0, largest_count_delta=0.0, images_with_mismatch=[], entries=0, entry_mismatches=0, images_with_entry_mismatch=[], entry_edges=[], count_mismatches_with_equal_entries=0, images_with_mismatch_with_equal_entries=[])
N, Nq, Dv, raw, t_n, t_d = [], [], [], [], 0.0, 0.0; recorded = np.load(rowdir / "packed_fp64.npy")[lo:hi]; B = int(os.environ.get("BATCH", "50"))
for i in range(0, len(x), B):
    s = x[i:i + B]; nodes = {}; stage_entries.clear(); n = len(s)
    def recorder(stage, counts):
        for sl in stage.output_map: nodes[int(sl.node_id)] = counts[:, sl.offset:sl.offset + sl.size].detach().cpu().double().clone()
    flow.stage_count_recorder = recorder; t = time.time()
    with torch.no_grad(): d = flow(s.to(dtype))
    raw.append(d.double().numpy()); Dv.append(executor_output_values(flow, d).double()); t_d += time.time() - t; t = time.time(); on = per_neuron(ir, nodes); K = len(stage_entries)
    for j in range(n):
        Entry.seen.clear(); Entry.given = None
        with measurement_plane(): held = capture(model, s[j:j + 1])
        assert len(Entry.seen) == K, (len(Entry.seen), K); first = None
        for k in range(K):
            v, c = Entry.seen[k]; dv, dc = stage_entries[k]; dc = torch.floor(dv[j] + 0.5) if dc is None else dc[j]; rec["entries"] += dc.numel(); bad = torch.nonzero(c.reshape(-1) != dc).reshape(-1)
            if len(bad):
                rec["entry_mismatches"] += len(bad)
                if first is None:
                    first = k; rec["images_with_entry_mismatch"].append(lo + i + j)
                    for b in bad[:4].tolist(): a = float(v.reshape(-1)[b]); rec["entry_edges"].append(dict(image=lo + i + j, segment=k, element=b, times_T_network=a, times_T_deployed=float(dv[j][b]), count_network=float(c.reshape(-1)[b]), count_deployed=float(dc[b]), distance=abs(a - np.floor(a) - 0.5)))
        mine = {p: c[j:j + 1] for p, c in on.items()}; miss = differing(held, mine, 1); total = int(sum(m.sum() for m in miss.values())); rec["count_mismatches"] += total; rec["neuron_windows"] += sum(c.numel() for c in mine.values())
        for p, m in miss.items(): l = rec["layers"].setdefault(perceptrons[p].name, dict(neurons=int(mine[p].shape[1]), mismatches=0)); l["mismatches"] += int(m.sum())
        if total: rec["images_with_mismatch"].append(lo + i + j)
        N.append(held[-1]); Entry.seen.clear(); Entry.given = [torch.floor(dv[j] + 0.5) if dc is None else dc[j] for dv, dc in stage_entries]
        with measurement_plane(): held = capture(model, s[j:j + 1])
        miss = differing(held, mine, 1); total = int(sum(m.sum() for m in miss.values())); rec["count_mismatches_with_equal_entries"] += total; Nq.append(held[-1])
        if total: rec["images_with_mismatch_with_equal_entries"].append(lo + i + j)
    t_n += time.time() - t
N, Nq, Dv, raw = torch.cat(N).numpy(), torch.cat(Nq).numpy(), torch.cat(Dv).numpy(), np.concatenate(raw); ok = np.ones(len(N), bool); ok[[v - lo for v in rec["images_with_mismatch"]]] = False
rec.update(max_abs_delta_class_outputs_images_with_equal_counts=float(np.abs(N - Dv)[ok].max()) if ok.any() else 0.0, max_abs_delta_class_outputs=float(np.abs(N - Dv).max()), max_abs_class_output=float(np.abs(Dv).max()), classes_differ=int((N.argmax(1) != Dv.argmax(1)).sum()), classes_differ_with_equal_entries=int((Nq.argmax(1) != Dv.argmax(1)).sum()),
           correct_network=int((N.argmax(1) == y).sum()), correct_deployed=int((Dv.argmax(1) == y).sum()), equals_record=bool(np.array_equal(raw, recorded)), s_network=round(t_n, 1), s_deployed=round(t_d, 1), rss_gb=rss())
out.mkdir(parents=True, exist_ok=True); np.savez(out / f"{key}_{lo:05d}_{hi:05d}.npz", network=N, network_with_equal_entries=Nq, deployed=Dv); write_json(out / f"{key}_{lo:05d}_{hi:05d}.json", rec); print(json.dumps(rec, indent=1))
