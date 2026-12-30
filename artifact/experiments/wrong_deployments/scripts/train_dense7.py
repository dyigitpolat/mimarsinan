""
import os; os.environ["OMP_NUM_THREADS"] = "4"
from silent import *
import dense
variant = sys.argv[1]; out = D / f"nets/dense7_{variant}"; out.mkdir(parents=True, exist_ok=True)
doc = json.loads((WT.parent / "t0_48.json").read_text()) if (WT.parent / "t0_48.json").exists() else json.loads(Path("/work/worktrees/frozen-rc4/templates/tier_0/t0_48_lifs_stream_cnn_wq_s16_offload.json").read_text())
dp = doc["deployment_parameters"]; dp.update(model_type="silent_dense_mnist", model_config={}, num_workers=0, spiking_variant="streamed" if variant == "streamed" else "synchronized", encoding_layer_placement="subsume", training_epochs=4, endpoint_floor_steps=4000)
dp.update(nf_scm_parity_samples=0, scm_torch_sim_parity_check=False)
doc["platform_constraints"].update(max_axons=1024, max_neurons=256, cores=[{"count": 4000, "max_axons": 1024, "max_neurons": 256, "has_bias": True}])
doc.update(generated_files_path=str(out), datasets_path=MNIST, device=os.environ.get("DEV", "cpu"), experiment_name=f"dense7_{variant}", start_step=None, stop_step="Soft Core Mapping"); t = time.time()
from mimarsinan.pipelining.session import PipelineSession
s = PipelineSession.from_config(doc); s.run(); s.finish(); print("wall", round(time.time() - t, 1), flush=True)
