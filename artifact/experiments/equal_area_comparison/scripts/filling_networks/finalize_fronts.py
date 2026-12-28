""
import json, hashlib, time
from pathlib import Path
P=Path(__file__).resolve().parent; J=lambda p: json.loads((P/p).read_text()); sha=lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest(); TH=Path('records/revision/replication_pricing')
c=J('price/out/fronts_core.json'); E='records/e2e/driver/'
T=[]
for rd,x in c['fronts'].items():
    for K,y in x.items():
        for s,z in y.items():
            for ax in ('time','energy'):
                if ax=='time' and s=='eight': continue
                d=z[ax]['read_off']; T.append(dict(reading=rd,batch=int(K[1:]),axis=ax,dram_devices=None if ax=='time' else s,dominance=[f"{m['leader']} from {m['from_']} to {m['to'] or 'the end'}{' (every gap below its standard error)' if m['all_within_noise'] and m['leader']!='equal' else ''}" for m in d['dominance']],crossings=d['crossings'],
                    gain_at_equal_cost_pp={g['at']:None if not g['difference'] else [g['difference']['seed0_pp'],g['other_side'],'below its standard error' if g['difference'].get('seed0_below_its_standard_error') else ''] for g in d['gain_at_equal_cost']},ratio_at_equal_accuracy={g['at']:[g['ratio'],g['other_side']] for g in d['ratio_at_equal_accuracy']}))
man=J('price/configs/MANIFEST.json'); sess=P/'deploy/rows/FNs1.T-INT.b.B5m.256x64/session.json'; ses=json.loads(sess.read_text()) if sess.exists() else None
key=dict(key='deployment_parameters.model_config.channels = [c1, c2, c3, c4], in place of model_config.width',
  must_change=[dict(file=E+'members/e2e_members.py',lines='66-69 (X10TAResNetBuilder.build reads depth and width only and drops every other key), 50-55 (build_x10ta takes one width), 72-76 (get_config_schema), 79-80 (validate_config)'),
    dict(file=E+'inventory.py',lines='71-77 (_headline_member writes {"depth", "width"}; line 74), 80-83 (MEMBERS): one member per seed with channels, 3,476,004 parameters and its checkpoint; the checkpoint row in ../checkpoints.json that _checkpoint (40-42) looks up'),
    dict(file=E+'declarations.py',lines='B5_DESIGNS (the table with "R10w100" at line 158): the member at ("256x64", 242, ...), read by check_row (330-333) and budget_count (578-579)')],
  only_for_main_level_rows_B5L=dict(file=E+'declarations.py',lines='412-422 (architecture_of reads mc["width"], line 418: KeyError for a member with channels)'),
  need_no_change=['loader.py 117-127 (hands model_config to the builder as it is)','declarations.py 635 and configs.py 158 (copy model_config into the document)','members/headline_models.py 25-27 (CifarResNet asks r18_widths(width); byte copy under a pinned digest, so the change belongs in e2e_members.py)'],
  tested_patch=dict(patch=str(P/'deploy/e2e_members_channels.patch'),sha256=sha(P/'deploy/e2e_members_channels.patch'),how='applied in one process only, no repository file changed (deploy/build_fn.py)',strict_load_of_the_ten_checkpoints=J('deploy/k0.json'),
    driver_document_equals_plan_document=True if (P/'deploy/logs/session_FNs1.log').exists() and 'keys that differ: [] []' in (P/'deploy/logs/session_FNs1.log').read_text() else None,
    test_build_seed_1=None if ses is None else {k:ses.get(k) for k in ('row','status','error','steps_run','step_walls_s','wall_s','peak_rss_kb','certificate_lines')}))
def built():
    f=P/'deploy/build_check.json'; return json.loads(f.read_text()) if f.exists() else None
c.update(made=time.strftime('%Y-%m-%d %H:%M:%S %Z'),summary=T,plan_documents=dict(folder='price/configs',manifest='price/configs/MANIFEST.json',manifest_sha256=sha(P/'price/configs/MANIFEST.json'),rows=[dict(row=r['row'],seed=r['seed'],config_sha256=r['config_sha256'],checkpoint=r['checkpoint'],checkpoint_sha256=r['checkpoint_sha256'],expected=r['expected']) for r in man['rows']],planner_check=J('price/out/config_check.json')),row_driver_key=key,test_build=built(),
  remaining_attack=['Core sharing, the pooling copies and other slot counts are counted or bounded, not built: the toolchain packs one level per core and gives a declared allotment no pooling copies.','Shaped networks between 71% and 87% of the chip were priced but never trained: at batch 64 each of the 109 would need more than the best trained load-once accuracy to change the time front; on the energy front they could widen the lead of the load-once side between 30 and 84 uJ, because only the end points of that range were trained.','Shaped networks were chosen by weights, not by accuracy; a search over shapes by accuracy could find a better load-once network of the same size.','A chip that is larger by the DRAM interface could hold networks of up to 314 cores that were never trained; only the 13 trained ones are priced there, with more copies.','The generic 22 nm chip reverses the result: the write port of the study tile (0.34 ns per byte) carries the time advantage.','Host idle energy and the wait for a full batch are outside both sides (batch time at 64: 64 x the time per inference).','No test-set number exists for the shaped networks.'],
  rebuild='rebuild_fronts.sh (1 searches, 2 prices, 3 attack, 4 fronts)',provenance=dict(scripts={str(f.relative_to(P)):sha(f) for f in sorted([P/'fronts.py',P/'finalize_fronts.py',P/'rebuild_fronts.sh',*P.glob('price/scripts/*.py')])},
    own_inputs={n:sha(P/n) for n in ('train/seed0.json','train/gains_R10-s128_224_256_256.json','price/out/plans_o13n242.json','price/out/priced_o13n242.json','price/out/plans_rwBP.json','price/out/priced_rwBP.json','price/out/plans_shapes.json','price/out/priced_shapes.json','price/out/attack_plans.json','price/out/plans_harder.json')},
    read_only_inputs={str(TH/'out'/n):sha(TH/'out'/n) for n in ('plans_B1.json','priced_B1.json','plans_BP.json','priced_BP.json','lanes.json')}))
(P/'FRONTS.json').write_text(json.dumps(c,indent=1)+'\n'); (P/'figure_batch64.json').write_text(json.dumps(c['figure_batch_64'],indent=1)+'\n'); print((P/'FRONTS.json').stat().st_size,'bytes',sha(P/'FRONTS.json')); print(c['abstract']['sentence']); print(c['abstract']['must_stand_beside'])
