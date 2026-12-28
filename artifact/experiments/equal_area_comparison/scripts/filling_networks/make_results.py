""
import json, hashlib, sys, time, glob
from pathlib import Path
P=Path(__file__).resolve().parent; a=sys.argv[1]; J=lambda p: json.loads((P/p).read_text()); sha=lambda p: hashlib.sha256((P/p).read_bytes()).hexdigest()
s0,g,pr=J('train/seed0.json'),J(f'train/gains_{a}.json'),J(f'price/out/price_{a}.json'); assert s0['selected']==a and s0['complete']
scan=[json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(P/'price/out/fit_*.json')))]
sel=next(r for r in s0['rows'] if r['arch']==a); b=pr['readings']['main']['K64']['baseline']
G=lambda arm,x: {k:g['gains'][x][arm][k] for k in ('mean_pp','sd_pp','lower_pp')}
gain={n:{arm:G(arm,x) for arm in g['counts']} for n,x in (('ResNet-10 x1',f'R10-w100 over {a}'),('ResNet-18 x1/sqrt2',f'R18-w071 over {a}'),('ResNet-18 x1',f'R18-w100 over {a}'),('the new baseline over ResNet-18 x1/2',f'{a} over R18-w050'))}
price={rd:{K:dict(baseline={k:d['baseline'][k] for k in ('time_us','energy_uJ','passes_per_inference','inputs_per_run','writing_passes','buffer_need_B','cores_per_group')},half_width={k:d['half_width'][k] for k in ('time_us','energy_uJ')},
    ratios={w:{n:(v if isinstance(v,str) else dict(time_us=v['time_us'],energy_uJ=v['energy_uJ'],passes=v['passes_per_inference'],writing_passes=v['writing_passes'],**v['against_the_baseline'])) for n,v in d[w].items()} for w in ('chosen','printed_plans','fastest')}) for K,d in x.items()} for rd,x in pr['readings'].items()}
out=dict(package='filling_networks: a baseline that fills the chip when it is loaded once',made=time.strftime('%Y-%m-%d %H:%M:%S %Z'),status_of_prices='toolchain estimates of tree 967f6b31, as in replication_pricing',
  protocol=dict(file=str(P/'PROTOCOL.md'),sha256=sha('PROTOCOL.md'),sealed=(P/'PROTOCOL.sha256').read_text().split('\n')[0],amendment=str(P/'AMENDMENT1.md'),amendment_sha256=sha('AMENDMENT1.md'),amendment_sealed=(P/'AMENDMENT1.sha256').read_text().split('\n')[0]),
  selected=dict(arch=a,channels=sel['channels'],set=sel['set'],weights=sel['weights'],share_of_the_chips_weight_bits=sel['fill_share'],cores_with_one_copy=sel['cores_one_copy'],cores_as_priced=sum(b['cores_per_group']),of_cores=242,writing_passes=0,buffer_need_B=b['buffer_need_B'],buffer_B=32768),
  selected_uniform=s0['selected_uniform'],seed0=s0['rows'],width_scan=scan,gains_pp=gain,five_seeds=g,price=price,price_detail=f'price/out/price_{a}.json',plans=J('price/configs/MANIFEST.json'),plan_check=J('price/out/config_check.json'),
  one_copy_check=[dict(arch=json.loads((P/'price/out/plans_onecopy.json').read_text())[q['plan']]['arch'],passes=q['k']['study|64']['passes'],writing_passes=q['k']['study|64']['written'],buffer_need_B=q['peak_B']) for q in J('price/out/priced_onecopy.json')],
  files={str(f.relative_to(P)):sha(f.relative_to(P)) for f in sorted([*P.glob('*.py'),*P.glob('train/*.py'),*P.glob('train/*.json'),*P.glob('price/scripts/*.py'),*P.glob('price/configs/*.json')])})
(P/'results.json').write_text(json.dumps(out,indent=1)+'\n'); print((P/'results.json').stat().st_size,'bytes',sha('results.json')); print(json.dumps(dict(selected=out['selected'],gains=gain),indent=1))
