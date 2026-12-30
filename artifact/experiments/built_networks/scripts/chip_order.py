""


def run(m, x, slots):
    import numpy as np, torch
    from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import assemble_segment_input_torch, gather_final_output_torch, store_segment_output_torch
    from mimarsinan.chip_simulation.hybrid_run.hybrid_stage_runner import require_inputs_produced
    from mimarsinan.chip_simulation.value_run.value_execution import ValueSegmentScope, run_neural_segment_values
    from mimarsinan.mapping.support.barrier_intervals import barrier_interval
    from mimarsinan.mapping.support.batch_order import batch_load, batch_turns
    from mimarsinan.mapping.support.wavefront_stages import SCHEDULE_CORE_ORDINALS, input_slot, stage_groups
    B = slots or 1; S = m.stages; assert len(x) % B == 0 and all(s.kind == "neural" for s in S); runs = len(x) // B; each = 1
    dev, dt = torch.device("cpu"), torch.float64; flat = x.reshape(len(x), -1).to(dt); of = lambda s: 0 if input_slot(s) is None else int(input_slot(s).slot); G = stage_groups(S); ends = {int(q.node_id) for q in np.asarray(m.output_sources).flatten() if getattr(q, "node_id", -1) is not None and int(q.node_id) >= 0}
    stated = any(batch_load(s) is not None for s in S); turns = batch_turns(S) if stated else [tuple(range(len(S)))]; made = {(of(s), int(q.node_id)): i for i, s in enumerate(S) for q in s.output_map}; size = {(of(s), int(q.node_id)): int(q.size) for s in S for q in s.output_map}
    where = {}; intervals = []
    for i, s in enumerate(S):
        e = barrier_interval(s); key = (s.schedule_segment_index, e if e is not None else ("pass", s.schedule_pass_index))
        if not intervals or intervals[-1][0] != key: intervals.append((key, []))
        P = intervals[-1][1]
        if not P or S[P[-1][-1]].schedule_pass_index != s.schedule_pass_index: P.append([])
        P[-1].append(i); where[i] = len(intervals) - 1
    last, outside = {}, set()
    for i, s in enumerate(S):
        for q in s.input_map:
            v = (of(s), int(q.node_id))
            if v in made: last[v, G[i]] = where[i]; outside |= {v} if G[made[v]] != G[i] else set()
    order = [(r, e) for t in turns for r in range(runs) for e in sorted({where[i] for i in t})]; assert all(len({t for t, own in enumerate(turns) if i in own}) == 1 for i in range(len(S)))
    scope = ValueSegmentScope(plan_cache={}); buf, dram, final = {}, {}, [[{-2: flat[r * B + b: r * B + b + 1]} for b in range(B)] for r in range(runs)]; peak = loads = turned = out_n = in_n = held = kept_most = 0; written = {}
    with torch.no_grad():
        for r, e in order:
            passes = intervals[e][1]; writes = [i for i in passes[0] if not getattr(S[i], "schedule_weights_resident", False)]; todo = writes + [i for p in reversed(passes) for i in p if i not in writes]; turned += len(passes) > 1; new = []
            for i in todo:
                s, b, h = S[i], of(S[i]), S[i].hard_core_mapping
                if i in writes:
                    if r == 0: scope.begin_chain(h); loads += 1; written[i] = True
                    elif scope.head_hcm is not h: raise SystemExit(f"run {r} finds other weights than those of stage {i}")
                view = {-2: final[r][b][-2]}
                for q in s.input_map:
                    n = int(q.node_id); v = (b, n)
                    if n < 0: continue
                    if v not in buf:
                        if (r, v) not in dram: raise SystemExit(f"stage {i} of run {r} reads node {n}, which is neither in the buffer nor outside the chip")
                        buf[v] = (r, G[i], dram[r, v]); held += size[v]; in_n += size[v]
                    if buf[v][0] != r: raise SystemExit(f"stage {i} of run {r} finds a value of run {buf[v][0]}")
                    view[n] = buf[v][2]
                require_inputs_produced(s, view, b); out = run_neural_segment_values(h, assemble_segment_input_torch(s.input_map, view, each, dev, dt), resident_head=scope.head_hcm, scope=scope, ordinals=getattr(s, SCHEDULE_CORE_ORDINALS, None)); new.append((i, out))
                if h is not scope.head_hcm: scope._prepared.pop(h, None)
                for core in h.cores: core._axon_source_spans = None
                scope.plan_cache.clear()
            for i, out in new:
                s, b, got = S[i], of(S[i]), {}; store_segment_output_torch(s.output_map, got, out)
                for q in s.output_map:
                    v = (b, int(q.node_id))
                    if v[1] in ends: final[r][b][v[1]] = got[v[1]]
                    if v in outside: dram[r, v] = got[v[1]]; out_n += size[v]
                    if v in outside or (v, G[i]) in last:
                        if v in buf: raise SystemExit(f"stage {i} of run {r} stores into a place that still holds a value")
                        buf[v] = (r, G[i], got[v[1]]); held += size[v]
            peak = max(peak, held); kept_most = max(kept_most, len(dram))
            for v in [v for v, (_r, g, _t) in buf.items() if last.get((v, g), e) <= e]: held -= size[v]; del buf[v]
        out = torch.zeros((len(x), len(np.asarray(m.output_sources).flatten())), dtype=dt)
        for r in range(runs):
            for b in range(B): rows = slice(r * B + b, r * B + b + 1); out[rows] = gather_final_output_torch(m.output_sources, final[r][b], flat[rows], each, dev, dt)
    return out.numpy(), dict(images=len(x), runs=runs, inputs_per_run=B, loads_take_turns=stated, turns=len(turns), passes=sum(len(p) for _k, p in intervals), intervals=len(intervals), intervals_run_in_reverse=turned, stages=len(S), loads=loads, most_values_in_the_buffer=peak, values_left_in_the_buffer=len(buf), values_out_per_run=out_n // runs, values_in_per_run=in_n // runs)
