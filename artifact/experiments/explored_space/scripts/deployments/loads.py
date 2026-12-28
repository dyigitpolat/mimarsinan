""
import sys
from lib5 import *
from mimarsinan.deployment_record.build.program_census import mapping_program_passes
row = json.loads(Path(sys.argv[1]).read_text()); path = Path(row["program"]["path"]); digest = sha_file(path)
with open(path, "rb") as f: program = pickle.load(f)
rows = mapping_program_passes(program).rows; loads = [r for r in rows if not r.resident]
got = {"passes": len(rows), "loading_passes": len(loads), "cores_loaded": sum(len(r.core_cells) for r in loads), "cells_loaded": int(sum(sum(r.core_cells) for r in loads)), "widest_pass": max(len(r.core_cells) for r in rows)}; want = {k: row["plan"][k] for k in got}
r = {"name": row["name"], "record": row["record"], "built": got, "plan": want, "equal": got == want, "program_sha256_equal": digest == row["program"]["sha256"], "peak_gb": rss()}
X.write_json(sys.argv[2], r); print(json.dumps(r))
