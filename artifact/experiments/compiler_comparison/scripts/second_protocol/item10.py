""
import sys, os
sys.dont_write_bytecode = True; sys.path.insert(0, "records/baseline/scripts")
import tc_matched as M
extra = dict(x.split("=") for x in os.environ["TC_EXTRA"].split(",") if x); own = M.build_platform_constraints_resolved
def patched(body, *a, **k): b = dict(body); b.update({q: True if v == "true" else int(v) for q, v in extra.items()}); return own(b, *a, **k)
M.build_platform_constraints_resolved = patched; sys.exit(M.main())
