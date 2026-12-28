""
from collections import Counter


def run(m, x, slots):
    import numpy as np, torch
    from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import assemble_segment_input_torch, gather_final_output_torch, store_segment_output_torch
    from mimarsinan.chip_simulation.hybrid_run.hybrid_stage_runner import require_inputs_produced
    from mimarsinan.chip_simulation.value_run.value_execution import ValueSegmentScope, run_neural_segment_values
    from mimarsinan.mapping.support.wavefront_stages import SCHEDULE_CORE_ORDINALS, input_slot
    assert len(x) % slots == 0 and all(s.kind == "neural" and input_slot(s) is not None for s in m.stages)
    dev, dt = torch.device("cpu"), torch.float64; each = len(x) // slots; flat = x.reshape(len(x), -1).to(dt); buf = [{-2: flat[b::slots]} for b in range(slots)]; size = {}; left = Counter(); of = lambda s: int(input_slot(s).slot); ends = {int(q.node_id) for q in np.asarray(m.output_sources).flatten() if getattr(q, "node_id", -1) is not None and int(q.node_id) >= 0}
    for s in m.stages:
        for q in s.input_map:
            if int(q.node_id) >= 0: left[of(s), int(q.node_id)] += 1
    scope = ValueSegmentScope(plan_cache={}); live = peak = passes = loads = most = 0; at = None; held = Counter()
    with torch.no_grad():
        for s in m.stages:
            key = (s.schedule_segment_index, s.schedule_pass_index)
            if key != at:
                if at is not None: assert key > at, "the stages are not in the order of the passes"
                at = key; passes += 1; peak = max(peak, live); most = max(most, sum(v > 0 for v in held.values()))
            b = of(s); h = s.hard_core_mapping
            if not getattr(s, "schedule_weights_resident", False): scope.begin_chain(h); loads += 1
            require_inputs_produced(s, buf[b], b); out = run_neural_segment_values(h, assemble_segment_input_torch(s.input_map, buf[b], each, dev, dt), resident_head=scope.head_hcm, scope=scope, ordinals=getattr(s, SCHEDULE_CORE_ORDINALS, None))
            store_segment_output_torch(s.output_map, buf[b], out)
            for q in s.output_map:
                n = int(q.node_id); size[b, n] = int(q.size)
                if left[b, n]: live += int(q.size); held[b] += int(q.size)
            for q in s.input_map:
                n = int(q.node_id)
                if n < 0: continue
                left[b, n] -= 1
                if not left[b, n]:
                    live -= size[b, n]; held[b] -= size[b, n]
                    if n not in ends: del buf[b][n]
            if h is not scope.head_hcm: scope._prepared.pop(h, None)
            for core in h.cores: core._axon_source_spans = None
            scope.plan_cache.clear()
        out = torch.zeros((len(x), len(np.asarray(m.output_sources).flatten())), dtype=dt)
        for b in range(slots): out[b::slots] = gather_final_output_torch(m.output_sources, buf[b], flat[b::slots], each, dev, dt)
    return out.numpy(), dict(images=len(x), passes=passes, stages=len(m.stages), loads=loads, most_inputs_with_values_in_the_buffer=most, most_values_waiting=peak, values_left_at_the_end=live)
