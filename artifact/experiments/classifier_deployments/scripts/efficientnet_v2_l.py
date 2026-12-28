import sys; sys.path.insert(0, "records/revision/classifier_deployments")
import numpy as np, torch, lib as L
torch.set_num_threads(16)
at = [27, 42, 55, 59, 158, 176, 198, 0, 1]
model, facts = L.load_network("efficientnet_v2_l", 224); x = L.images(224, 200)[at]
with torch.no_grad():
    f32 = model(x.float()).double().numpy(); d = model.double()(x.double()).numpy()
onnx64 = L.exact_outputs("efficientnet_v2_l_s224", at)
rel = lambda a, b: abs(a - b).max(1) / abs(b).max(1)
print("inputs", at); print("onnx64 against torch64", rel(onnx64, d)); print("torch32 against torch64", rel(f32, d))
want = np.load(L.HERE / "refs" / "efficientnet_v2_l_s224.npy").astype(np.float64)[at]; print("onnxruntime32 against torch64", rel(want, d))
import json; json.dump({"network":"efficientnet_v2_l","side":224,"inputs":at,"export_float64_against_network_float64":rel(onnx64,d).tolist(),"network_float32_against_float64":rel(f32,d).tolist(),"onnxruntime_float32_against_network_float64":rel(want,d).tolist()},open("records/revision/classifier_deployments/checks/efficientnet_v2_l.json","w"),indent=1)
