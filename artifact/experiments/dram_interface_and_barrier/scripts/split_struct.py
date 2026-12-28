""
import sys, pickle, dataclasses
d = pickle.load(open(sys.argv[1], "rb")); S, Ky, Pr = d["specs"], d["keys"], d["prod"]; new, nk, src, half = [], [], [], {}
lv = [int(s.latency_tag or 0) for s in S]
for i, (s, k) in enumerate(zip(S, Ky)):
    cut = k is not None and lv[i] >= 13 and int(s.output_count) > 256
    for h in ((0, 1) if cut else (None,)):
        t = 2 * lv[i] + (h or 0); half.setdefault(i, []).append(len(new)); src.append(i)
        new.append(dataclasses.replace(s, latency_tag=t, **({} if h is None else dict(output_count=int(s.output_count) // 2, perceptron_index=int(s.perceptron_index) + 100 * h))))
        nk.append(k if h is None else (k, h))
prod = [[q for p in Pr[i] for q in half[p]] for i in src]
pickle.dump(dict(d, specs=new, keys=nk, prod=prod), open(sys.argv[2], "wb")); print(len(S), "->", len(new), "soft cores", sorted(set(int(s.latency_tag) for s in new)))
