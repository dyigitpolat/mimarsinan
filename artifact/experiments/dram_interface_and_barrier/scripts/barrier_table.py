import json, glob, collections
J = {j['id']: j for j in json.load(open('out/jobs_barrier.json'))}; Q = {i: json.load(open(f'price_barrier/{i}.json')) for i in J}
bad = [(i, q.get('refusal') or q.get('error')) for i, q in Q.items() if q.get('refusal') or q.get('error')]; print(len(J), 'plans', 'refused', bad)
FN, FF = 'k137', 's_R10-s128_224_256_256_N242_B16'
val = lambda i, ns, K: Q[i]['k'].get(f"study|{'none' if J[i]['side']=='once' else 'one'}@{ns}|{K}")
out = {'fixed': {}, 'best': {}}

mx = 0; lin = 0; n = 0
for i in J:
    st = 'none' if J[i]['side'] == 'once' else 'one'; o = json.load(open(f"records/revision/equal_area/out/price/{i}.json"))['k']
    for K in (16, 64):
        v = val(i, 465, K)
        if not v: continue
        w = o[f'study|{st}|{K}']; n += 1; mx = max(mx, *(abs(v[x][1] - w[x][1]) / w[x][1] for x in ('t_us', 'e_uJ')))
        for ns in (100, 2000): lin = max(lin, abs(val(i, ns, K)['t_us'][1] - v['t_us'][1] - v['passes'] / J[i]['B'] * (ns - 465) * 1e-3) / val(i, ns, K)['t_us'][1])
print('prices compared', n, 'largest relative difference at 465 ns', mx, 'from time linear in passes x barrier', lin)
out['checks'] = dict(prices_compared=n, largest_relative_difference_at_465ns=mx, largest_relative_distance_from_linear_time=lin)
S = lambda v: (v['t_us'][1], v['e_uJ'][1])
for K in (64, 16):
    for ns in (100, 465, 2000):
        a, b = val(FN, ns, K), val(FF, ns, K); r = dict(x1=dict(job=FN, time_us=S(a)[0], energy_uJ=S(a)[1], passes=a['passes']), fill=dict(job=FF, time_us=S(b)[0], energy_uJ=S(b)[1], passes=b['passes']), time_ratio=S(a)[0] / S(b)[0], energy_ratio=S(a)[1] / S(b)[1]); out['fixed'][f'K{K}|{ns}'] = r
        print('fixed K', K, ns, 'ns', [round(x, 2) for x in S(a) + S(b)], round(r['time_ratio'], 4), round(r['energy_ratio'], 4))
        c = {}
        for arch, nm in (('R18-w100', 'x1'), ('R10-s128_224_256_256', 'fill')):
            ids = [i for i in J if J[i]['arch'] == arch and val(i, ns, K) and val(i, ns, K).get('t_us')]
            for lab, ix, flt in (('fastest', 0, lambda i: True), ('least energy', 1, lambda i: True)) + ((('fastest, one input at a time', 0, lambda i: J[i]['B'] == 1),) if arch == 'R18-w100' else ()):
                i = min((i for i in ids if flt(i)), key=lambda i: (S(val(i, ns, K))[ix], S(val(i, ns, K))[1 - ix])); v = val(i, ns, K); c[nm, lab] = dict(job=i, inputs_per_run=J[i]['B'], passes_per_run=v['passes'], passes_per_inference=v['passes'] / J[i]['B'], writing=v['written'], time_us=S(v)[0], energy_uJ=S(v)[1], candidates=len(ids), buffer_B=Q[i]['peak_B'])
        f = c['fill', 'fastest']
        for k, v in c.items(): v['time_ratio'] = v['time_us'] / f['time_us']; v['energy_ratio'] = v['energy_uJ'] / f['energy_uJ']; print('   ', k, v['job'], v['inputs_per_run'], v['passes_per_run'], v['writing'], round(v['time_us'], 2), round(v['energy_uJ'], 2), round(v['time_ratio'], 3), round(v['energy_ratio'], 3), v['candidates'])
        out['best'][f'K{K}|{ns}'] = {f'{a}: {b}': v for (a, b), v in c.items()}
json.dump(out, open('out/barrier.json', 'w'), indent=1)
