""
from lib import *
import shutil, r18s
from mimarsinan.pipelining.session import PipelineSession
if sys.argv[1] == "convert":
    member, T, bits, axons, neurons, name = sys.argv[2], *map(int, sys.argv[3:7]), sys.argv[7]; stop = "Normalization Fusion"
    cfg = json.loads((RA / f"routeb/rows_r20/{member}.T-LIF.a.B0.256x256/config.json").read_text()); dp, pc = cfg["deployment_parameters"], cfg["platform_constraints"]
    run = D / "b_runs" / name / "convert"; run.mkdir(parents=True, exist_ok=True)
    cfg.update(datasets_path=str(common.DATASETS_PATH), experiment_name=name, generated_files_path=str(run))
    dp.update(model_type="lifadc_r18s", model_config={"width": dp["model_config"]["width"]}, weight_source=str(D / f"out/{member}_r18s.pt"), deployment_metric_full_eval=False)
    pc.update(simulation_steps=T, target_tq=T, weight_bits=bits, max_axons=axons, max_neurons=neurons, cores=[{"count": 200000, "has_bias": True, "max_axons": axons, "max_neurons": neurons}])
else:
    name = sys.argv[2]; stop = "Soft Core Mapping"; base = D / "b_runs" / name; cfg = json.loads((base / "convert/config.json").read_text()); run = base / "map"; run.mkdir(parents=True, exist_ok=True)
    cfg.update(generated_files_path=str(run)); cfg["deployment_parameters"].update(spiking_variant="streamed", nf_scm_parity_samples=0, scm_torch_sim_parity_check=False)
write_json(run / "config.json", cfg); t = time.time()
s = PipelineSession.from_config(json.loads(json.dumps(cfg)), sealed_paths=common.SEALED_PATHS); pipe = s.pipeline; print("steps", [n for n, _ in pipe.steps])
if stop == "Soft Core Mapping":
    src, work = run_folder(D / "b_runs" / name / "convert"), Path(pipe.working_directory); names = [n for n, _ in pipe.steps]
    pipe.run(stop_step="Model Building"); mine = json.loads((work / "metadata.json").read_text())
    for e, (store, file) in json.loads((src / "metadata.json").read_text()).items():
        if e in mine or not (e.startswith("__") or e.split(".", 1)[0] in names): continue
        for p in src.glob(file + ".*"): shutil.copy2(p, work / p.name)
        mine[e] = [store, file]
    (work / "metadata.json").write_text(json.dumps(mine)); pipe.load_cache(); pipe.run_from("Soft Core Mapping", stop_step="Soft Core Mapping")
else: s.surface_config_advisories(); pipe.run(stop_step=stop)
print("wall", round(time.time() - t, 1), "rss", rss(), "work", pipe.working_directory)
