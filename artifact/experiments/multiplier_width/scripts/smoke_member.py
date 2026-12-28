""
import json, shutil, sys, time
from pathlib import Path
import numpy as np, torch
P=Path("records/revision/multiplier_width"); D=Path("records/e2e/driver"); sys.path.insert(0,str(D)); torch.set_num_threads(1)
import common, e01_provider, e2e_members, harvest, inventory, run_row, pickle
from mimarsinan.pipelining.session import PipelineSession
from mimarsinan.pipelining.cache.pipeline_cache import PipelineCache
from mimarsinan.pipelining.core.engine import pipeline_resume
key=sys.argv[1]; E=P.parent/'half_weights'; src=next((E/'runs'/key).glob('*_deployment_run')); cfg=json.loads((E/'rows'/key/'config.json').read_text())
cfg['platform_constraints']['readout_law']['mult_bits']=32; w=P/'smoke/runs'/key; shutil.rmtree(w,ignore_errors=True); w.mkdir(parents=True); cfg['generated_files_path']=str(w)
s=PipelineSession.from_config(cfg); pipe=s.pipeline; pipe.run(stop_step="Model Building"); work=Path(pipe.working_directory); names=[k for k,_ in pipe.steps]; before=names[2:names.index("Soft Core Mapping")]
meta,mine=json.loads((src/'metadata.json').read_text()),json.loads((work/'metadata.json').read_text()); need=run_row.split_need(pipe,"Soft Core Mapping",pipeline_resume)
for e,(st,fn) in meta.items():
    if e.split('.',1)[0] in before or e.startswith('__'):
        p=Path(PipelineCache.LOAD_STORE_STRATEGIES[st](fn).path(str(src)))
        if not p.is_file(): continue
        shutil.copy2(p,work/p.name)
        if e in need or e.startswith('__'): mine[e]=[st,fn]
if (src/'retention_ledger.json').is_file(): shutil.copy2(src/'retention_ledger.json',work/'retention_ledger.json')
(work/'metadata.json').write_text(json.dumps(mine)); pipe.load_cache(); t=time.time(); pipe.run_from("Soft Core Mapping"); print('SMOKE pipeline ended',round(time.time()-t),'s')
c=json.loads((work/'static_program_check.json').read_text()); print('SMOKE static',json.dumps(c)[:700])
