""
import json
J = {j['id']: j for j in json.load(open('out/jobs_barrier.json'))}; o = {}
def T(i, K):
    k = json.load(open(f'price_barrier/{i}.json'))['k']; s = 'none' if J[i]['side'] == 'once' else 'one'
    return [k[f'study|{s}@{n}|{K}']['t_us'][1] for n in (100, 465)] if f'study|{s}@100|{K}' in k else None
f = lambda p, b: p[0] + (p[1] - p[0]) * (b - 100) / 365
for K in (16, 64):
    A = {i: p for i in J if (p := T(i, K))}; F = [p for i, p in A.items() if J[i]['side'] == 'once']; X = [p for i, p in A.items() if J[i]['side'] != 'once']; X1 = [p for i, p in A.items() if J[i]['side'] != 'once' and J[i]['B'] == 1]
    for n, x, y in (('fixed', [A['k137']], [A['s_R10-s128_224_256_256_N242_B16']]), ('best', X, F), ('best, one input at a time', X1, F)):
        g = lambda b: min(f(p, b) for p in x) - min(f(p, b) for p in y); lo, hi = 0, 465
        if g(0) < 0: o[f'{n}|K{K}'] = f'full width faster at every barrier, ratio at 0 ns {min(f(p, 0) for p in x) / min(f(p, 0) for p in y):.3f}'; continue
        for _ in range(60): m = (lo + hi) / 2; lo, hi = (m, hi) if g(m) > 0 else (lo, m)
        o[f'{n}|K{K}'] = hi
r = json.load(open('RESULTS.json')); r['barrier_break_even_ns'] = o; json.dump(r, open('RESULTS.json', 'w'), indent=1); print(o)
