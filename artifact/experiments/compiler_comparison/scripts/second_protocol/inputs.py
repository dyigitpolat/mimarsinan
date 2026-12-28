""
import torch, numpy as np, hashlib, json
W = "records/revision/published_compilers/inputs"; info = {}
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
for s in (32, 224, 256):
    x = torch.rand(200, 3, s, s, generator=torch.Generator().manual_seed(20261120)); y = ((x - mean) / std).numpy()
    np.save(f"{W}/inputs_s{s}.npy", y); info[s] = {"shape": list(y.shape), "sha256_of_array": hashlib.sha256(y.tobytes()).hexdigest()}
json.dump(info, open(W + "/inputs.json", "w"), indent=1); print(info)
