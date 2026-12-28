""
import sys
from lib5 import *
key, cores, work, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]).resolve(), sys.argv[4]
rec = Record(out, format="v5-prefix/1", record=False, network=key, state=code_state()); shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
case = X.Case(key, X.TRAINED_CHIP); doc = document(case, cores, "shared", work); doc["deployment_parameters"]["deployment_metric_full_eval"] = False
pipe = session_of(doc).pipeline; names = [n for n, _ in pipe.steps]; last = names[names.index(START) - 1]; rec["steps"] = names[:names.index(START)]
rec.step("steps before Soft Core Mapping", lambda: pipe.run(stop_step=last))
def state(folder):
    m = torch.load(next(folder.glob("*.fused_model.pt")), map_location="cpu", weights_only=False); return (m[0] if isinstance(m, tuple) else m).state_dict()
a, b = state(Path(pipe.working_directory)), state(run_of(key)); same = lambda x, y: torch.equal(x, y) if torch.is_tensor(x) and torch.is_tensor(y) else x == y
rec["keys"], rec["only_here"], rec["only_recorded"] = len(a), sorted(set(a) - set(b)), sorted(set(b) - set(a)); rec["differ"] = [k for k in a if k in b and not same(a[k], b[k])]; rec["equal"] = not (rec["only_here"] or rec["only_recorded"] or rec["differ"]); rec["ended"] = "complete"; rec.save()
print(key, "equal", rec["equal"], len(a), "tensors", rec["differ"][:6], rec["only_here"][:4], rec["only_recorded"][:4], rec["wall_s"], "s")
