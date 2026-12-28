""
import hashlib, json, os, sys, time
import numpy as np, onnxruntime as ort
C1 = "records/revision/published_compilers"; HERE = os.path.dirname(os.path.abspath(__file__)); stem = sys.argv[1]; T = time.time()
model = f"{C1}/onnx/{stem}.onnx"; rec = json.load(open(f"{C1}/onnx/{stem}.json")); sha = hashlib.sha256(open(model, "rb").read()).hexdigest()
if sha != rec["sha256"]: sys.exit(f"REFUSED: {model} is not the export of the comparison")
side = int(stem.split("_s")[-1].split("_")[0]); X = np.load(f"{C1}/inputs/inputs_s{side}.npy", mmap_mode="r")
if hashlib.sha256(X.tobytes()).hexdigest() != json.load(open(f"{C1}/inputs/inputs.json"))[str(side)]["sha256_of_array"]: sys.exit("REFUSED: other inputs")
so = ort.SessionOptions(); so.intra_op_num_threads = so.inter_op_num_threads = 1; so.log_severity_level = 3
run = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
Y = np.concatenate([run.run(None, {"input": X[i:i + 1]})[0].reshape(1, -1) for i in range(len(X))]); os.makedirs(HERE + "/refs", exist_ok=True)
tmp = f"{HERE}/refs/{stem}.tmp.npy"; np.save(tmp, Y); os.replace(tmp, f"{HERE}/refs/{stem}.npy")
json.dump({"stem": stem, "onnx_sha256": sha, "weights_digest": rec["digest"], "repairs": rec["repairs"], "side": side, "inputs": len(X), "outputs_sha256": hashlib.sha256(Y.tobytes()).hexdigest(),
           "distinct_decisions": len(set(Y.argmax(1).tolist())), "onnxruntime": ort.__version__, "wall_s": round(time.time() - T, 1)}, open(f"{HERE}/refs/{stem}.json", "w"), indent=1)
print(stem, round(time.time() - T, 1), "s", flush=True)
