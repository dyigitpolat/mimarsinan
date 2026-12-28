""
import hashlib
import numpy as np


def digest(built, ir):
    h, rows = hashlib.sha256(), []
    def add(v): h.update(v if isinstance(v, bytes) else repr(v).encode())
    for s in built.stages:
        add((s.kind, s.name, s.schedule_segment_index, s.schedule_pass_index, s.schedule_weights_resident, sorted(getattr(s, "schedule_resident_cores", None) or ())))
        for m in (s.input_map, s.output_map): add([(i.node_id, i.offset, i.size) for i in m])
        if s.kind != "neural": add([(int(x.node_id), int(x.index)) for x in np.asarray(s.compute_op.input_sources).ravel()]); continue
        for core in s.hard_core_mapping.cores:
            g = np.ascontiguousarray(core.get_core_matrix()); add(hashlib.sha256(g.tobytes()).digest()); add((g.shape, core.latency)); add([(x.core_, x.neuron_, x.is_off_, x.is_input_, x.is_always_on_) for x in core.axon_sources])
            law = getattr(core, "readout_law", None)
            if law is not None: add([(k, np.asarray(v).tolist()) for k, v in sorted(vars(law).items())])
        add([[(p["ir_node_id"], p["axon_offset"], p["neuron_offset"]) for p in ps] for ps in s.hard_core_mapping.soft_core_placements_per_hard_core]); rows.append(len(s.hard_core_mapping.cores))
    lat = hashlib.sha256(repr([(int(n.id), getattr(n, "latency", None)) for n in ir.nodes]).encode()).hexdigest()[:20]
    return {"passes": len(rows), "stages": len(built.stages), "program": h.hexdigest()[:24], "ir_latency": lat}
