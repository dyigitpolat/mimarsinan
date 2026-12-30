""
from silent import *
from silent import _patched, SCRATCH
import fcntl, traceback
from mimarsinan.certification.randomized.cost_draws import RESIDENCY_STEP_RULES, STEP_INDEX
DEV = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"
GPUS = os.environ.get("GPU_POOL", "1,2,3").split(",")
if DEV == "cuda": os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(GPUS)
RULES = ("H0", "H1-theta", "H5-collapse", "H8", "R1", "R2", "R4", "R6")

VARIANTS = {"H0": ((WINDOWED,), False), "H1-theta": ((STREAMED, WINDOWED, INTEGRATING), False), "H5-collapse": ((STREAMED,), False), "H8": ((STREAMED, WINDOWED, INTEGRATING), False),
            "R1": ((STREAMED,), False), "R2": ((STREAMED,), False), "R4": ((WINDOWED,), True), "R6": ((INTEGRATING,), False)}
WITH_RELAYS = lambda rule, sem: sem == STREAMED and rule not in ("R1", "R2")
WIDEST = {"lenet5": 784, "cnn4": 1024, "cnn8": 1152, "mlp4": 128, "mlp8": 64, "res8": 432, "res10": 576, "dense7": 504, "dense13": 3456, "resnet18q": 2304}
SMALL = {"mlp4": ((64, 96, 128, 256, 512), (32, 64, 128, 256)), "mlp8": ((32, 48, 64, 128, 256), (16, 32, 64, 128))}
GEOMETRY = ((64, 128, 256, 512, 1024), (16, 32, 64, 128, 256))
BIG = ((256, 64), (512, 128), (1024, 256))
BIG_WHOLE = ((2304, 64), (2304, 256))


def geometries(net, whole):
    if net == "dense13": return tuple((a, n) for a in ((3456,) if whole else (128, 256, 512, 1024)) for n in (32, 64, 128, 256))
    if net == "resnet18q": return BIG_WHOLE if whole else BIG
    ax, ne = SMALL.get(net, GEOMETRY)
    if whole: ax = tuple(a for a in ax if a >= WIDEST[net]) or (WIDEST[net],)
    return tuple((a, n) for a in ax for n in ne)


tag = lambda net, sem, relays, dither: f"{net}_{sem}{'' if relays else '_norelay'}{'_dither' if dither else ''}"


NO_GAP_REFUSAL = lambda: _patched(lif_step, "require_cycle_windows", lambda *_a, **_k: None)


@contextlib.contextmanager
def lock(path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)


@contextlib.contextmanager
def gpu_slot(slots=int(os.environ.get("GPU_SLOTS") or 5)):
    if DEV == "cpu": yield "cpu"; return
    f = None
    while f is None:
        for i in range(slots):
            for q in random.sample(range(len(GPUS)), len(GPUS)):
                g = open(D / f"tmp/gpu{GPUS[q]}_{i}.lock", "w")
                try: fcntl.flock(g, fcntl.LOCK_EX | fcntl.LOCK_NB); f, dev = g, f"cuda:{q}"; break
                except BlockingIOError: g.close()
            if f is not None: break
        else: time.sleep(0.5)
    try: yield dev
    finally: gc.collect(); torch.cuda.empty_cache(); f.close()


@contextlib.contextmanager
def arithmetic(single):
    ""
    held = [(m, a) for n, m in list(sys.modules.items()) if n.startswith("mimarsinan") for a in ("COMPUTE_DTYPE", "_COMPUTE_DTYPE") if getattr(m, a, None) is torch.float64] if single else []
    for m, a in held: setattr(m, a, torch.float32)
    try: yield
    finally:
        for m, a in held: setattr(m, a, torch.float64)


@contextlib.contextmanager
def assembled_on_host():
    ""
    import mimarsinan.models.spiking.hybrid.stage_io as SI, mimarsinan.models.spiking.hybrid.executors.packed_cycle as PCY, mimarsinan.models.spiking.hybrid.executors.gated_window as GW
    segment, pack = SI.build_segment_tensors, PCY.build_packed_stage; cpu = torch.device("cpu")
    def tensors(mapping, device): out = segment(mapping, cpu); out["device"] = device; return out
    def packed(seg, device, *a, **k):
        out = pack(seg, cpu, *a, **k); move = lambda t: t.to(device) if isinstance(t, torch.Tensor) else t; out.theta_flat = move(out.theta_flat)
        for b in out.buckets:
            for name in ("weights", "bias", "on_dst", "inp_dst", "inp_src", "buf_dst", "buf_src"): setattr(b, name, move(getattr(b, name)))
        return out
    with _patched(SI, "build_segment_tensors", tensors), _patched(PCY, "build_packed_stage", packed), _patched(GW, "build_packed_stage", packed): yield


def base(net, sem, relays, dither, axons, neurons):
    ""
    whole = dither; path = D / "bases" / f"{tag(net, sem, relays, dither)}_{axons}x{neurons}.pickle"
    with lock(path.with_suffix(".lock")):
        if not path.exists():
            t = time.time(); pipe = pipeline(net, sem, relays, dither=dither); ir, un, pcs = derive(pipe, net, axons, neurons, coalescing=not whole, relays=relays, semantics=sem)
            tmp = path.with_suffix(f".{os.getpid()}.tmp"); pickle.dump((ir, un, pcs), open(tmp, "wb"), protocol=4); os.replace(tmp, path); print("base", path.name, round(time.time() - t, 1), "s", len(ir.get_neural_cores()), "soft cores", flush=True)
    return pickle.load(open(path, "rb"))


def reference(net, sem, relays, dither, n=None):
    path = D / "refs" / f"{tag(net, sem, relays, dither)}.npz"
    with lock(path.with_suffix(".lock")):
        if not path.exists():
            a, b = geometries(net, dither)[0]; _ir, un, _p = base(net, sem, relays, dither, a, b); pipe = pipeline(net, sem, relays, dither=dither); x, y = development(net); t = time.time()
            m = SF.build_identity_mapping_for_pipeline(un, pipeline_config=pipe.config)
            with gpu_slot() as dev, (contextlib.nullcontext() if relays else NO_GAP_REFUSAL()): O, L = outputs(flow_of(pipe, m, dev), m, x, dev)
            last = last_layer(un, L); tmp = path.with_suffix(f".{os.getpid()}.npz"); np.savez(tmp, outputs=O, labels=y, **{f"last{k}": v.astype(np.int16) for k, v in last.items()}); os.replace(tmp, path)
            print("reference", path.name, int((O.argmax(1) == y).sum()), "of", len(y), "correct", round(time.time() - t, 1), "s", flush=True)
    return dict(np.load(path))


def scaled(ir):
    ""
    cores = [c for c in ir.get_neural_cores() if not getattr(c, "_depth_relay", False)]; big = max([float(np.abs(b.core_matrix).max()) for b in (ir.weight_banks or {}).values()] + [float(np.abs(c.core_matrix).max()) for c in cores if c.core_matrix is not None])
    k = min(49, 52 - int(np.ceil(np.log2(big + 1)))); f = float((1 << k) + 1)
    used = {c.weight_bank_id for c in cores if c.weight_bank_id is not None}
    for i, b in (ir.weight_banks or {}).items():
        if i in used: b.core_matrix = np.asarray(b.core_matrix, dtype=np.float64) * f
    for c in cores:
        if c.core_matrix is not None: c.core_matrix = np.asarray(c.core_matrix, dtype=np.float64) * f
        if c.hardware_bias is not None: c.hardware_bias = np.asarray(c.hardware_bias, dtype=np.float64) * f
        c.threshold = float(c.threshold) * f
    return k


def draw(rule, net, seed, attempt):
    rng = random.Random(f"silent:{rule}:{net}:{seed}:{attempt}"); sems, dither = VARIANTS[rule]; sem = rng.choice(sems); relays = WITH_RELAYS(rule, sem); a, n = rng.choice(geometries(net, dither))
    d = {"semantics": sem, "relays": relays, "dither": dither, "axons": a, "neurons": n, "share": 2 ** -rng.uniform(0.5, 7), "budget": 2 ** rng.randint(4, 14), "neuron_splitting": rng.random() < 0.5, "relabel": rng.randrange(1 << 30)}
    if rng.random() < (0.7 if rule in ("R6", "H0") else 0.2): d["share"], d["scheduling"] = 4.0, rng.random() < 0.5
    ax, ne = [v for v in (32, 64, 128, 256, 512, 1024) if v <= a], [v for v in (16, 32, 64, 128, 256) if v <= n]
    d["more_types"] = [[rng.choice(ax or [a]), rng.choice(ne or [n]), 2 ** -rng.uniform(0.5, 7)] for _ in range(rng.randint(0, 2))]
    if rng.random() < 0.5:
        step = rng.choice(RESIDENCY_STEP_RULES); d["residency"] = {"step": step, **({"index": rng.randint(0, 1)} if step == STEP_INDEX else {})}
    return d


def constraints(pcs, d):
    p = copy.deepcopy(pcs); p["cores"] = [{"max_axons": a, "max_neurons": n, "count": int(c), "has_bias": True} for a, n, c in d["cores"]]
    p.update(allow_scheduling=d.get("scheduling", True), max_schedule_passes=d["budget"], allow_neuron_splitting=d["neuron_splitting"]); p.pop("position_multiplexing", None)
    if d.get("residency") and p["allow_scheduling"]: p["residency_plan"] = d["residency"]
    return p


def least_and_single(ir, d):
    ""
    need = max((int(np.ceil(np.asarray(c.input_sources).size / d["axons"])) for c in ir.get_neural_cores()), default=1)
    total = sum(int(np.ceil(np.asarray(c.input_sources).size / d["axons"])) for c in ir.get_neural_cores()); return need, max(total, need + 1)


def fast_relabel(ir, seed):
    ""
    rng = random.Random(int(seed)); ids = [int(n.id) for n in ir.nodes]; shuffled = list(ids); rng.shuffle(shuffled); idm = dict(zip(ids, shuffled)); at = {j: i for i, j in enumerate(ids)}
    reads = [{at[int(s.node_id)] for s in np.asarray(n.input_sources, dtype=object).ravel() if getattr(s, "node_id", -1) in at} for n in ir.nodes]; readers = [[] for _ in ids]
    for i, r in enumerate(reads):
        for j in r: readers[j].append(i)
    left = [len(r) for r in reads]; ready = [i for i, k in enumerate(left) if k == 0]; order = []
    while ready:
        j = rng.randrange(len(ready)); ready[j], ready[-1] = ready[-1], ready[j]; i = ready.pop(); order.append(i)
        for r in readers[i]:
            left[r] -= 1
            if left[r] == 0: ready.append(r)
    assert len(order) == len(ids)
    for n in ir.nodes: n.input_sources = RP._remap_sources(n.input_sources, idm); n.id = idm[int(n.id)]
    ir.output_sources = RP._remap_sources(ir.output_sources, idm); ir.nodes = [ir.nodes[i] for i in order]


WITH_THRESHOLD = ("threshold", "activation_scale", "parameter_scale", "input_activation_scale")


@contextlib.contextmanager
def _threshold_and_scales_unconstrained():
    from mimarsinan.certification.randomized.arms.switches import _values_classes
    from mimarsinan.mapping.platform import core_residency as CR
    free = tuple(CR.SingletonProperty(q.name, (lambda _a, _b: True) if q.name in WITH_THRESHOLD else q.compare) for q in CR.CORE_SINGLETON_PROPERTIES)
    with _values_classes(frozenset(CR.ALL_SINGLETON_NAMES) - set(WITH_THRESHOLD)), _patched(CR, "CORE_SINGLETON_PROPERTIES", free): yield


@contextlib.contextmanager
def rule_off(arm):
    if arm.hypothesis == "H1-theta": arm = __import__("dataclasses").replace(arm, switch=_threshold_and_scales_unconstrained)
    with arm.engaged():
        if arm.transfer is None: yield; return
        with _patched(SF, "run_pass_transfer", lambda *_a, **_k: arm.transfer), _patched(pc_declaration, "run_pass_transfer", lambda *_a, **_k: arm.transfer): yield


def verdict(rep):
    if rep is None: return {"check": "did not run"}
    r = pc.theorem1_refusal(rep); specs = {s.condition: s.theorem for s in rep.specs}
    return {"check": "ran", "rejected": r is not None, "verified": bool(rep.verified_for_every_input("theorem1")), "violated": sorted(c for c in rep.violated("theorem1") if specs[c] == "theorem1"), "open": list(rep.open_reasons("theorem1")),
            "first": None if r is None else r.violations[0].text()[:240]}


def against(O, last, ref, y):
    n = len(O); W = ref["outputs"][:n]; keys = [k for k in ref if k.startswith("last")]; total = sum(ref[k][:n].size for k in keys); differ = sum(int((ref[k][:n] != last[k]).sum()) for k in keys)
    image = np.zeros(n, bool)
    for k in keys: image |= (ref[k][:n] != last[k]).any(1)
    p, q = O.argmax(1), W.argmax(1)
    return {"images": n, "class_outputs": int(O.size), "class_outputs_differ": int((O != W).sum()), "codes": int(total), "codes_differ": differ, "images_with_a_difference": int((image | (O != W).any(1)).sum()), "classes_differ": int((p != q).sum()),
            "correct": int((p == y[:n]).sum()), "correct_reference": int((q == y[:n]).sum()), "lost": int(((q == y[:n]) & (p != y[:n])).sum()), "gained": int(((q != y[:n]) & (p == y[:n])).sum())}


def build(arm, d, net, off, fault=None):
    ""
    ir, un, pcs = base(net, d["semantics"], d["relays"], d["dither"], d["axons"], d["neurons"]); pipe = pipeline(net, d["semantics"], d["relays"], dither=d["dither"]); need, total = least_and_single(ir, d)
    if off and arm is not None and arm.scale != 1: d["scale_bits"] = scaled(ir); scaled(un)
    fast_relabel(ir, d["relabel"]); d.setdefault("cores", [[d["axons"], d["neurons"], max(need, int(round(total * d["share"])))]] + [[a, n, max(1, int(round(total * f)))] for a, n, f in d["more_types"]]); p = constraints(pcs, d)
    m = SF.build_hybrid_mapping_for_pipeline(ir, p, pipeline_config=pipe.config); return m, ir, un, pipe, p


def measure(m, ir, un, pipe, p, net, ref, n, check=True, single=True):
    x, y = development(net); x = x[:n]; t = time.time(); neural = [s for s in m.stages if s.kind == "neural"]
    out = {"passes": len(neural), "most_cores_in_a_pass": max(len(s.hard_core_mapping.cores) for s in neural), "structure": {k: bool(v) for k, v in RP.structure(m).items()}}
    if check:
        with contextlib.redirect_stdout(io.StringIO()): rep, _ = run_static_program_check(pipe, ir, m, cores=p["cores"], unbounded_ir=un)
        out["static"] = verdict(rep); out["check_s"] = round(time.time() - t, 1); del rep; release()
    t = time.time()
    with gpu_slot() as dev, arithmetic(single and dev != "cpu"), (assembled_on_host() if dev != "cpu" else contextlib.nullcontext()): O, L = outputs(flow_of(pipe, m, dev), m, x, dev, batch=500 if single and dev != "cpu" else 250)
    out["float_bits"] = 32 if single and dev != "cpu" else 64; last = {f"last{k}": v for k, v in last_layer(ir, L).items()}; out.update(against(O, last, ref, y)); out["outputs_digest"] = asha(np.concatenate([last[k].astype(np.int32).ravel() for k in sorted(last)])); out["_pred"] = O.argmax(1).astype(np.uint8); out["run_s"] = round(time.time() - t, 1); return out


def row(rule, net, seed, out, n=None, n_control=None):
    arm = ARMS[f"only/{rule}"]; path = Path(out) / f"{rule}_{net}_{seed:03d}.json"; rec = {"kind": "rule", "network": net, "rule": rule, "seed": seed, "refused": [], "device": DEV, "commit": (WT / "COMMIT").read_text().strip()[:8]}; t0 = time.time()
    if path.exists(): return
    for attempt in range(12):
        d = draw(rule, net, seed, attempt); ref = reference(net, d["semantics"], d["relays"], d["dither"])
        try:
            with arm.mapped(), rule_off(arm):
                built = build(arm, d, net, True); rec["off"] = measure(*built, net, ref, n, single=rule != "H8")
        except (ToolchainRefusal,) + UNNAMED as e:
            if "out of memory" in str(e): raise
            rec["refused"].append({"draw": d, "why": f"{type(e).__name__}: {e}"[:300], "stage": traceback.format_exc().strip().splitlines()[-3][:200]}); release(); continue
        del built; release(); rec["draw"] = d
        try:
            with arm.mapped(), arm.control().engaged():
                built = build(None, d, net, False); rec["on"] = measure(*built, net, ref, n_control or n)
        except (ToolchainRefusal,) + UNNAMED as e:
            if "out of memory" in str(e): raise
            rec["on"] = {"refused": f"{type(e).__name__}: {e}"[:300]}
        break
    finish(path, rec, t0)


def fault_row(kind, net, seed, out, n=None, n_control=None):
    ""
    import faults
    path = Path(out) / f"fault-{kind}_{net}_{seed:03d}.json"; rec = {"kind": "fault", "network": net, "rule": f"fault-{kind}", "seed": seed, "refused": [], "device": DEV, "commit": (WT / "COMMIT").read_text().strip()[:8]}; t0 = time.time()
    if path.exists(): return
    refusal = NO_GAP_REFUSAL if kind == "late" else contextlib.nullcontext
    for attempt in range(40):
        rng = random.Random(f"silent:fault:{kind}:{net}:{seed}:{attempt}"); d = draw("H5-collapse" if kind == "late" else "H1-theta", net, f"fault-{kind}-{seed}", attempt); ref = reference(net, d["semantics"], d["relays"], d["dither"])
        try:
            built = build(None, d, net, False); place = faults.PLANT[kind](built[0], rng)
            if place is None: rec["refused"].append({"draw": d, "why": "the program offers no place for the fault"}); continue
            rec["place"] = place
            with refusal(): rec["off"] = measure(*built, net, ref, n)
        except (ToolchainRefusal,) + UNNAMED as e:
            if "out of memory" in str(e): raise
            rec["refused"].append({"draw": d, "why": f"{type(e).__name__}: {e}"[:300], "stage": traceback.format_exc().strip().splitlines()[-3][:200]}); release(); continue
        rec["draw"] = d; del built; release(); built = build(None, d, net, False); rec["on"] = measure(*built, net, ref, n_control or n); break
    finish(path, rec, t0)


def finish(path, rec, t0):
    for q in SCRATCH: __import__("shutil").rmtree(q, ignore_errors=True)
    preds = {k: rec[k].pop("_pred") for k in ("off", "on") if "_pred" in rec.get(k, {})}
    if preds: q = path.parent / "pred"; q.mkdir(exist_ok=True, parents=True); np.savez_compressed(q / f"{path.stem}.npz", **preds)
    SCRATCH.clear(); rec["wall_s"], rec["rss_gb"] = round(time.time() - t0, 1), rss(); write_json(path, rec)
    f = rec.get("off"); print(path.stem, "refused" if f is None else {"sem": rec["draw"]["semantics"], "cores": rec["draw"]["cores"], **{k: f[k] for k in ("passes", "codes_differ", "images_with_a_difference", "classes_differ", "correct", "correct_reference", "check_s", "run_s")}, "rejected": f["static"].get("rejected"),
          "control": rec["on"].get("refused") or (rec["on"]["codes_differ"], rec["on"]["class_outputs_differ"], rec["on"]["static"].get("verified"), rec["on"]["static"].get("rejected"))}, len(rec["refused"]), "refused draws", rec["wall_s"], "s", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]; flag = lambda v: v in ("1", "True", "yes")
    if a[0] == "base": base(a[1], a[2], flag(a[3]), flag(a[4]), int(a[5]), int(a[6]))
    elif a[0] == "ref": reference(a[1], a[2], flag(a[3]), flag(a[4]))
    else:
        n = int(os.environ["IMAGES"]) if os.environ.get("IMAGES") else None; c = int(os.environ["IMAGES_CONTROL"]) if os.environ.get("IMAGES_CONTROL") else None
        if a[2] == "dense13": c = c or 1000
        for seed in (range(*map(int, a[3].split("-"))) if "-" in a[3] else [int(a[3])]): (fault_row if a[0] == "fault" else row)(a[1], a[2], seed, a[4], n, c)
