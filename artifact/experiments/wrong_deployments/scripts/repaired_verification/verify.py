""
import fcntl
from deploy import *
import faults, int_faults
REC = Path("records/refinement/wrong_deployments/out/rows")


def checked(m, ir, un, pipe, p):
    t = time.time(); neural = [s for s in m.stages if s.kind == "neural"]
    with contextlib.redirect_stdout(io.StringIO()): rep, _ = run_static_program_check(pipe, ir, m, cores=p["cores"], unbounded_ir=un)
    v = verdict(rep); v.update(passes=len(neural), most_cores=max(len(s.hard_core_mapping.cores) for s in neural), structure={k: bool(x) for k, x in RP.structure(m).items()}, unobserved=(rep.counts.get("unobserved_neurons_of_one_ir") if rep is not None else None), check_s=round(time.time() - t, 1)); return v


def same(new, old):
    return (new["passes"], new["most_cores"], new["structure"]) == (old["passes"], old["most_cores_in_a_pass"], old["structure"])


def drawn(rec, d):
    want = {k: v for k, v in rec["draw"].items() if k not in ("cores", "scale_bits")}; got = json.loads(json.dumps(d)); assert got == want, (got, want)


def rule_row(rec):
    rule, net, seed, k = rec["rule"], rec["network"], rec["seed"], len(rec["refused"]); arm = ARMS[f"only/{rule}"]; d = draw(rule, net, seed, k); drawn(rec, d); out = {}
    with arm.mapped(), rule_off(arm): out["off"] = checked(*build(arm, d, net, True))
    release()
    if "refused" in rec["on"]:
        try:
            with arm.mapped(), arm.control().engaged(): build(None, d, net, False)
            out["on"] = {"check": "built, though recorded as refused"}
        except (ToolchainRefusal,) + UNNAMED as e: out["on"] = {"refused": f"{type(e).__name__}: {e}"[:300]}
    else:
        with arm.mapped(), arm.control().engaged(): out["on"] = checked(*build(None, d, net, False))
    assert d["cores"] == rec["draw"]["cores"], (d["cores"], rec["draw"]["cores"]); return out


def fault_row_(rec):
    kind, net, seed, k = rec["rule"][6:], rec["network"], rec["seed"], len(rec["refused"]); out = {}
    rng = random.Random(f"silent:fault:{kind}:{net}:{seed}:{k}"); d = draw("H5-collapse" if kind == "late" else "H1-theta", net, f"fault-{kind}-{seed}", k); drawn(rec, d)
    built = build(None, d, net, False); place = faults.PLANT[kind](built[0], rng); assert place == rec["place"], (place, rec["place"])
    with (NO_GAP_REFUSAL if kind == "late" else contextlib.nullcontext)(): out["off"] = checked(*built)
    del built; release(); out["on"] = checked(*build(None, d, net, False)); return out


def int_row(rec):
    kind, seed, net = rec["rule"][6:], rec["seed"], rec["network"][4:]; name = f"{net}.T-INT.b.B3.256x256"; run = next((int_faults.RUNS / name).glob("*_run")); folder = Path(tempfile.mkdtemp(prefix="int_", dir=D / "tmp")); SCRATCH.append(folder)
    with contextlib.redirect_stdout(io.StringIO()): pipe = harvest.pipeline_shim(json.loads((int_faults.ROWS / name / "config.json").read_text()), folder)
    pipe.config["device"] = "cpu"; ir = entry(run, "Soft Core Mapping.ir_graph"); un = entry(run, "Soft Core Mapping.ir_graph_unbounded"); cores = entry(run, "Model Configuration.platform_constraints_resolved")["cores"]
    m = entry(run, "Hard Core Mapping.hard_core_mapping") if "Hard Core Mapping.hard_core_mapping" in json.loads((run / "metadata.json").read_text()) else harvest._ProgramUnpickler(open(run / "Hard Core Mapping.hard_core_mapping.pickle", "rb")).load()
    place = (int_faults.law if kind == "law" else faults.PLANT[kind])(m, random.Random(f"silent:int:{kind}:{net}:{seed}")); assert place == rec["place"], (place, rec["place"])
    t = time.time()
    with contextlib.redirect_stdout(io.StringIO()): rep, _ = run_static_program_check(pipe, ir, m, cores=cores, unbounded_ir=un.get("ir"), law_inputs=un.get("law_inputs"))
    return {"off": {**verdict(rep), "passes": sum(s.kind == "neural" for s in m.stages), "check_s": round(time.time() - t, 1)}}


def one(name, out):
    rec = json.loads((REC / f"{name}.json").read_text()); path = out / f"{name}.json"; t = time.time(); base_ = {k: rec[k] for k in ("kind", "network", "rule", "seed")}
    if "off" not in rec: write_json(path, {**base_, "recorded": "every draw refused"}); return
    try: got = int_row(rec) if rec["network"].startswith("int-") else rule_row(rec) if rec["kind"] == "rule" else fault_row_(rec)
    except Exception as e: got = {"error": f"{type(e).__name__}: {e}"[:500], "trace": traceback.format_exc()[-1500:]}
    old = {k: ({**rec[k].get("static", {}), "same_program": ("structure" not in rec[k]) or ("structure" in got.get(k, {}) and same(got[k], rec[k]))} if "refused" not in rec[k] else {"refused": rec[k]["refused"]}) for k in ("off", "on") if k in rec}
    wrong = rec["off"]["codes_differ"] > 0 or rec["off"]["class_outputs_differ"] > 0
    write_json(path, {**base_, "variant": rec["draw"]["semantics"], "wrong_outputs": wrong, "recorded": old, **got, "wall_s": round(time.time() - t, 1), "rss_gb": rss()})
    for q in SCRATCH: __import__("shutil").rmtree(q, ignore_errors=True)
    SCRATCH.clear(); release(); f = lambda k: (old.get(k, {}).get("rejected"), got.get(k, {}).get("rejected"), old.get(k, {}).get("same_program")); print(name, "wrong" if wrong else "equal", "off", f("off"), "on", f("on"), got.get("error", ""), round(time.time() - t, 1), "s", flush=True)


if __name__ == "__main__":
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); (out / "locks").mkdir(exist_ok=True)
    big = {"resnet18q": 0, "dense13": 1, "int-C5": 2, "dense7": 3, "cnn8": 4}; names = sys.argv[2:] or sorted((p.stem for p in REC.glob("*.json")), key=lambda n: (min([v for k, v in big.items() if f"_{k}_" in n] or [9]), n))
    for name in names:
        if (out / f"{name}.json").exists(): continue
        lock_ = open(out / "locks" / name, "w")
        try: fcntl.flock(lock_, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: continue
        if not (out / f"{name}.json").exists(): one(name, out)
        lock_.close()
