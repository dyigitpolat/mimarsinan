""
import copy, hashlib, json, sys
from pathlib import Path
from widths import width_of, channels
a,mem=sys.argv[1:3]; B0=Path('records/revision/filling_networks/price'); C=B0/'configs'; C.mkdir(exist_ok=True); P=json.load(open(B0/f'out/price_{a}.json'))['readings']; TR=B0.parent/'train/runs'
RB=Path('records/e2e/routeb/configs'); T=json.loads((RB/'C1.T-INT.b.B5L.256x64.json').read_text())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest(); w=width_of(a[4:]); uni=w<1e6; mc=dict(depth=a[:3],width=w) if uni else dict(depth=a[:3],channels=list(channels(w)))
G=json.load(open(B0.parent/f'train/gains_{a}.json')); R={r['seed']:r for r in G['runs']}
man=dict(format='b0-plans/1',chip='242 cores of 256 x 64, 32,768 B carry buffer',tree='967f6b31 or a later head whose program digest is equal',seeds=[1,2,3,4,5],network=a,channels=list(channels(w)),rows=[])
for reading,tag in (('main','B6'),('with the batch pipeline','B6b')):
    x=P[reading]['K64']['baseline']; assert x['side']=='loaded once' and x['writing_passes']==0 and x['buffer_need_B']<=32768
    for s in man['seeds']:
        row=f'{mem}s{s}.T-INT.b.{tag}.256x64'; c=copy.deepcopy(T); c['deployment_parameters']['model_config']=mc; c['experiment_name']=row.replace('.','__'); c['generated_files_path']='<run root>/<row>'; pc=c['platform_constraints']; pc['layer_replication']=True
        pc['layer_copies']={'allocation':'resident','copies':{str(k):int(v) for k,v in sorted(x['copies'].items(),key=lambda y:int(y[0]))}}
        if x['inputs_per_run']>1: pc['batch_pipeline_slots']=x['inputs_per_run']; pc['carry_input_slots']=16
        if x['passes_per_run']>8192: pc['max_schedule_passes']=32768
        pc['target_overrides']['cores']['note']=f'256x64 cores, the equal-area chip of package B0 ({tag}), on-chip bias'; c['platform_constraints']=dict(sorted(pc.items()))
        (C/f'{row}.json').write_text(json.dumps(c,indent=1)+'\n'); q=R[s]['with_teacher']; n=R[s]['without_teacher']
        man['rows'].append(dict(row=row,network=a,side='loaded once',seed=s,config=f'configs/{row}.json',config_sha256=sha(C/f'{row}.json'),checkpoint=q['checkpoint'],checkpoint_sha256=q['sha256'],checkpoint_without_teacher=n['checkpoint'],checkpoint_without_teacher_sha256=n['sha256'],
            expected=dict(passes_per_run=x['passes_per_run'],writing_passes_per_batch=0,loading_passes=len(x['cores_per_group']),declared_cores=242,tiles_loaded_per_group=x['cores_per_group'],levels_per_group=x['levels_per_group'],buffer_need_B=x['buffer_need_B'],inputs_per_run=x['inputs_per_run']),
            buildable_on_967f6b31=uni,note='' if uni else 'the locked builder e2e_x10ta_resnet has no key for per-stage channels; the deployment package needs a builder that reads model_config.channels (the constructor itself takes them)'))
(C/'MANIFEST.json').write_text(json.dumps(man,indent=1)+'\n'); print(len(man['rows']),'rows');
