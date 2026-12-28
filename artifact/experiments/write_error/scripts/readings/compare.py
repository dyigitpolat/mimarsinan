""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from lib import *


def main():
    rows, out, ids = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:]; t0 = time.time(); R = [json.loads((rows / f"{i.replace(':', '__')}.json").read_text()) for i in ids]
    first = R[0]; ref = np.load(first["outputs_file"]); programs = [flatten_program(load_plan(r["program"]["plan"])) for r in R]
    exact = frozenset().union(*(pool_layers(p) for p in programs)); res = []
    for r, p in zip(R, programs):
        o = np.load(r["outputs_file"]); assert o.shape == ref.shape and [hashlib.sha256(v.tobytes()).hexdigest() for v in o] == r["outputs_sha256"], r["job"]
        try: require_comparable(programs[0], p, exact_layers=exact); note = "the same positions read the same written copy, and conversions sum the same rows"
        except Exception as x: note = f"REFUSED: {type(x).__name__}: {x}"[:600]
        same_ranges = first.get("converter", {}).get("ranges_sha256") == r.get("converter", {}).get("ranges_sha256")
        res.append(dict(plan=r["program"]["plan"], passes=r["passes"], writing_passes=r["writing_passes"], comparable=note, equal_converter_ranges=same_ranges, draws=int(o.shape[0]), outputs_per_draw=int(o[0].size),
                        differing_per_draw=[int((a != b).sum()) for a, b in zip(o, ref)], accuracy=r["accuracy"], sound=r["sound"]))
    against = [r for r in res[1:]]
    row = dict(job="compare:" + ids[0].split(":", 1)[1].rsplit(":", 1)[0], record=first["record"], net=first["net"], setting={k: first["spec"].get(k) for k in ("curve", "bits", "first", "count")}, against=res[0]["plan"], plans=res, exact_layers=sorted(map(str, exact)),
               pool="the average pool is computed exactly in every plan (no write error, no converter), because only some plans compute it on the chip", compared_outputs=sum(r["draws"] * r["outputs_per_draw"] for r in against), differing_outputs=sum(sum(r["differing_per_draw"]) for r in against), device="numpy on the CPU", wall_s=round(time.time() - t0, 1), code=code_state())
    write_json(out, row); print(row["job"], [(r["plan"], r["passes"], r["differing_per_draw"]) for r in res], row["compared_outputs"], row["differing_outputs"], row["wall_s"], flush=True)


if __name__ == "__main__": main()
