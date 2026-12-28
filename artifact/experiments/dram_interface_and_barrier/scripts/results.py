""
import json, glob
J = lambda p: json.load(open(p)); PBP = 'records/revision/equal_area/out/price/'
fill = J(PBP + 's_R10-s128_224_256_256_N242_B16.json')['k']['study|none|64']; FT, FE = fill['t_us'][1], fill['e_uJ'][1]; fill16 = J(PBP + 's_R10-s128_224_256_256_N242_B16.json')['k']['study|none|16']
area = lambda v: v['area_mm2'][1] - v['fixed_mm2'][1]; out = dict(filling_ResNet10=dict(job='s_R10-s128_224_256_256_N242_B16', time_us=FT, energy_uJ=FE, core_area_mm2=area(fill)), cores={}, unit='nominal values, batch 64 unless stated; energy includes the host work above its idle power and the link')
k0 = J(PBP + 'k137.json')['k']; k1 = J('price/k137.json')['k']; out['check_k137'] = {k: dict(archived=[k0[k]['t_us'][1], k0[k]['e_uJ'][1]], here=[k1[k]['t_us'][1], k1[k]['e_uJ'][1]], every_field_equal=k0[k] == k1[k]) for k in k1}
out['check_k137']['same_plan_found_by_the_search'] = any(j['keys'] == J('out/jobs_k137.json')[0]['keys'] for j in J('out/jobs_n242.json'))
print('| Cores | Plan | Passes | Writing | Time (ms) | Energy (uJ) | Core area (mm2) | freed (mm2) | Time ratio | Energy ratio | batch 16: time, energy ratio |')
A242 = area(k1['study|one|64'])
for n in (242, 204, 190, 170, 169, 168, 160):
    R = []
    for j in J(f'out/jobs_n{n}.json'):
        q = J(f"price/{j['id']}.json"); assert all(q['check'].values()) and not q.get('refusal') and not q.get('error'); v, w = q['k']['study|one|64'], q['k']['study|one|16']
        R.append(dict(id=j['id'], keys=j['keys'], tiles=j['expect']['T'], passes=v['passes'], writing_passes=v['written'], time_us=v['t_us'][1], time_band_us=v['t_us'], energy_uJ=v['e_uJ'][1], energy_band_uJ=v['e_uJ'], core_area_mm2=area(v), area_freed_mm2=A242 - area(v), chip_area_with_two_DDR_ports_and_the_rest_mm2=v['area_mm2'][1], time_ratio=v['t_us'][1] / FT, energy_ratio=v['e_uJ'][1] / FE, buffer_B=q['peak_B'], written_B_per_inference=v['write_B'],
                      batch16=dict(time_us=w['t_us'][1], energy_uJ=w['e_uJ'][1], time_ratio=w['t_us'][1] / fill16['t_us'][1], energy_ratio=w['e_uJ'][1] / fill16['e_uJ'][1]), k137_rule=any(x[0] == 16 and x[1] == .3 for x in j['wins']), parts_uJ=v['parts_uJ'], parts_us=v['parts_us']))
    kr = min((r for r in R if r['k137_rule']), key=lambda r: r['batch16']['time_us'] + .3 * r['batch16']['energy_uJ'])
    pick = {'fastest': min(R, key=lambda r: r['time_us']), 'rule of k137': kr, 'least energy': min(R, key=lambda r: r['energy_uJ'])}; out['cores'][n] = dict(chosen={a: r['id'] for a, r in pick.items()}, plans=R)
    for a, r in pick.items(): print(f"| {n} | {a} ({r['id']}) | {r['passes']} | {r['writing_passes']} | {r['time_us']/1e3:.4f} | {r['energy_uJ']:.1f} | {r['core_area_mm2']:.2f} | {r['area_freed_mm2']:.2f} | {r['time_ratio']:.3f} | {r['energy_ratio']:.3f} | {r['batch16']['time_ratio']:.3f}, {r['batch16']['energy_ratio']:.3f} |")
out['fewer_than_160_cores'] = {n: [dict(plan=r['plan'], refusal=r['refusal'], passes=r['passes'], t_us=r['t_us']) for r in J(f'out/below_{n}.json')] for n in (159, 144, 98)}
d = [(q['k']['study|one|64']['t_us'][1] - w[2], q['k']['study|one|64']['e_uJ'][1] - w[3]) for n in (242, 204, 190, 170, 169, 168, 160) for j in J(f'out/jobs_n{n}.json') for q in [J(f"price/{j['id']}.json")] for w in j['wins'] if w[0] == 64]
off = dict(time_us=[min(x[0] for x in d), max(x[0] for x in d)], energy_uJ=[min(x[1] for x in d), max(x[1] for x in d)], plans=len(d)); print('toolchain minus ranking estimate, batch 64', off)
sp = {}
for n in (160, 97, 90, 80):
    r = min(((w, j) for j in J(f'out/sjobs_n{n}.json') for w in j['wins'] if w[0] == 64), key=lambda x: x[0][2]); w, j = r; sp[n] = dict(passes=j['expect']['P'], writing_passes=j['expect']['written'], buffer_B=j['expect']['need'], ranking_time_us=w[2], time_us=[w[2] + o for o in off['time_us']], energy_uJ=[w[3] + o for o in off['energy_uJ']], time_ratio=[(w[2] + o) / FT for o in off['time_us']], energy_ratio=[(w[3] + o) / FE for o in off['energy_uJ']]); print('cut layers', n, sp[n])
out['estimate_with_the_widest_layers_cut_in_two_loads'] = dict(note='not a plan of the toolchain: the fast twin of the planner counts passes, writing passes and buffer, the ranking law plus its observed distance to the toolchain gives time and energy', offsets=off, cores=sp)
out['barrier'] = J('out/barrier.json'); out['barrier_points'] = J('out/barrier_points.json')
out['TPUv1'] = dict(source='Jouppi et al., ISCA 2017, Fig. 2 p.3 (two blocks "DRAM port ddr3 3%"), Table 2 p.5 (die "NA*", 28 nm, 34 GB/s) and its note "*The TPU die is <= half the Haswell die size" (Haswell 662 mm2)', die_mm2_at_most=331.0, port_mm2_at_most=.03 * 331, port_mm2_at_most_if_3_percent_is_rounded_from_3_5=.035 * 331, second_source='Jouppi et al., ISCA 2021, Table 1 p.2: TPUv1 die < 330 mm2, 28 nm', port_mm2_second_source=.03 * 330, toolchain_component='ddr_x64_port_tpuv1.json: 9.9 mm2 (8.25 to 11.55), two on the study chip')
json.dump(out, open('RESULTS.json', 'w'), indent=1)
