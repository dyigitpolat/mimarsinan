""
import copy, hashlib, json
from pathlib import Path
B0=Path('records/revision/replication_pricing'); C=B0/'configs'; C.mkdir(exist_ok=True)
RB=Path('records/e2e/routeb/configs')
PR=Path('records/06_build/headline_v46_pairs')
T=json.loads((RB/'C1.T-INT.b.B5L.256x64.json').read_text()); RES=json.load(open(B0/'out/results_core.json'))['study_tile']
MEM={'R18-w050':('C3','R18',0.5),'R10-w100':('R10w100','R10',1.0),'R18-w071':('C2','R18',0.7071067811865476),'R18-w100':('C1','R18',1.0)}
for a,(m,d,w) in MEM.items():
    f=next(RB.glob(f'{m}.T-INT.b.B5m.256x64.json'),None) or RB/f'{m}.T-INT.b.B5m.256x64.json'; MEM[a]=(m,d,json.loads(f.read_text())['deployment_parameters']['model_config'])
def doc(a,plan,row,extra,slots=1):
    c=copy.deepcopy(T); m,_,mc=MEM[a]; c['deployment_parameters']['model_config']=copy.deepcopy(mc); c['experiment_name']=row.replace('.','__'); c['generated_files_path']='<run root>/<row>'
    pc=c['platform_constraints']; pc['layer_replication']=True
    if plan['rule']=='declared copies': pc['layer_copies']={'allocation':'resident' if extra['side']=='loaded once' else 'group','copies':{str(k):int(v) for k,v in sorted(plan['copies'].items(),key=lambda x:int(x[0]))}}
    if plan['wavefront_group_cores']: pc['wavefront_group_cores']=int(plan['wavefront_group_cores'])
    if slots>1: pc['batch_pipeline_slots']=slots; pc['carry_input_slots']=16
    pc['target_overrides']['cores']['note']=f"256x64 cores, the equal-area chip of package B0 ({extra['tag']}), on-chip bias"
    c['platform_constraints']=dict(sorted(pc.items())); return c
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
man=dict(format='b0-plans/1',chip='242 cores of 256 x 64, 32,768 B carry buffer',tree='967f6b31 or a later head whose program digest is equal',seeds=[1,2,3,4,5],rows=[])
def emit(reading,tag,arches,files=True):
    d=RES[reading]['K64']; cards={'R18-w050':d['loaded_once'],**{v['arch']:v for v in d['chosen'].values() if not isinstance(v,str)}}
    for a in arches:
        x=cards[a]; plan=x['plan']; levels=plan['levels_per_group']; pend=plan['partition']=='needs a partition key'
        for s in man['seeds']:
            row=f"{MEM[a][0]}s{s}.T-INT.b.{tag}.256x64"; c=doc(a,plan,row,dict(side=x['side'],tag=tag),x['batch_pipeline_slots'])
            if pend: c['platform_constraints']['wavefront_group_ends']=[sum(levels[:i+1])-1 for i in range(len(levels)-1)]
            (C/f'{row}.json').write_text(json.dumps(c,indent=1)+'\n')
            q=PR/f's{s}'/'runs'/f'Q-{a}-b4444'/'qat_final.pt'
            man['rows'].append(dict(row=row,network=x['network'],side=x['side'],seed=s,config=f'configs/{row}.json',config_sha256=sha(C/f'{row}.json'),checkpoint=str(q),checkpoint_sha256=sha(q),
                expected=dict(passes_per_run=x['passes_per_run'],writing_passes_per_batch=x['writing_passes'],loading_passes=x['writing_passes'] or len(plan['tiles_per_group']),declared_cores=242,tiles_loaded_per_group=plan['tiles_per_group'],levels_per_group=levels,buffer_need_B=x['buffer_need_B'],inputs_per_run=x['batch_pipeline_slots']),
                buildable_on_967f6b31=not pend,note='wavefront_group_ends (last level of each group but the last) stands for the partition key of package E; use the name that package E gives it' if pend else ''))
ALL=['R18-w050','R10-w100','R18-w071','R18-w100']
emit('main','B6',ALL); emit('with a partition key (package E)','B6p',['R18-w100']); emit('with the batch pipeline','B6b',ALL)
(B0/'configs/MANIFEST.json').write_text(json.dumps(man,indent=1)+'\n'); print(len(man['rows']),'rows')
for r in man['rows']:
    if r['seed']==1: print(r['row'],r['network'],r['side'],r['expected'],r['buildable_on_967f6b31'])
