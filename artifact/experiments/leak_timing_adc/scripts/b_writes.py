""
from lib import *
from mimarsinan.chip_simulation.array_run.program.write_events import program_loads
out = {}
for plan in ("single", "half"):
    m = harvest._ProgramUnpickler(open(D / f"b_runs/C5_T32_b8/programs/{plan}/program.pickle", "rb")).load(); L = program_loads(m.stages); neural = [s for s in m.stages if s.kind == "neural"]
    res = [getattr(s, "resident_core_indices", None) or getattr(s.hard_core_mapping, "resident_core_indices", None) for s in neural]
    cells = [sum(int(np.prod(b.materialize().shape)) for c in s.hard_core_mapping.cores for b in c.matrix_placements) for s in neural]
    out[plan] = dict(passes=len(neural), writing_passes=L.writing_passes, passes_with_resident_cores=sum(bool(r) for r in res), weight_cells_held_per_pass=[min(cells), max(cells)], weights_written_over_a_run=int(sum(cells)), cores_per_pass=[min(sum(harvest._physical(c) for c in s.hard_core_mapping.cores) for s in neural), max(sum(harvest._physical(c) for c in s.hard_core_mapping.cores) for s in neural)])
write_json(D / "out/B_writes.json", out); print(json.dumps(out, indent=1))
