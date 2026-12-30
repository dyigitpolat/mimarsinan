""
import json, pickle, sys; S = pickle.load(open(sys.argv[1], "rb")); K = int(sys.argv[3]); q = json.load(open(sys.argv[2]))["k"]; v = q[f"study|one|{K}"]; t = {k: x["nominal"] for k, x in v["terms"].items()}; Q = v["quantities"]; B = json.load(open(sys.argv[2]))["B"]; R = K // B; STEP, BAR, W, T = 8 / 91, .465, 1e3 / 2912e3, 2 / 9 * 1e-3
clock = 0.0; barriers = 0; written = moved = 0
for l, load in enumerate(S["loads"]):
    E = len(load)
    for r in range(R):
        for e, (passes, into, out) in enumerate(load):
            here = [w for w in S["writes"] if (w[3], w[4], w[5]) == (l, r, e)]; alone = sum(w[2] for w in here if not w[6]); beside = sum(w[2] for w in here if w[6]); written += alone + beside
            mv = (load[e + 1][1] if e + 1 < E else load[0][1] if r + 1 < R else 0) + (load[e - 1][2] if e else load[-1][2] if r else 0)
            if (r, e) == (0, 0): clock += into * T; moved += into
            clock += alone * W + max(passes * STEP, beside * W + mv * T); moved += mv; clock += BAR; barriers += 1
    clock += load[-1][2] * T; moved += load[-1][2]
rest = t["e2e_latency_s"] * 1e6 - clock / K; other = Q["sync_count"]; print(f"schedule {clock / K:.4f} us per inference, price {t['e2e_latency_s'] * 1e6:.4f}, difference {rest:.4f} (output stage and host link, less one barrier per run {BAR / B:.4f}); bytes written {written} (price {v['write_B']:.0f}), moved per inference {moved / K:.1f} (price {Q['carry_in_bytes'] + Q['carry_out_bytes']:.1f}); barriers per inference {barriers / K:.3f} (price {other:.3f} + {1 / B:.4f})")
