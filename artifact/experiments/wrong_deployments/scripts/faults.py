""
import copy, random
import numpy as np
from mimarsinan.mapping.latency.upstream import core_reads
from mimarsinan.mapping.packing.pass_timing import REPLAY_DELAYS, _slice_index, carried_nodes, replay_delays


def neural(m):
    ""
    return [u for s in m.stages if s.kind == "neural" for u in (getattr(s, "retimed_level_stages", None) or [s])]


def late(m, rng):
    stages = [s for s in neural(m) if not getattr(s, "is_retimed_level", False)]; rng.shuffle(stages)
    for stage in stages:
        held = carried_nodes(m.stages, stage)
        if not held: continue
        of = _slice_index(stage); rows = {}
        for h, core in enumerate(stage.hard_core_mapping.cores):
            r = core_reads(core, carried=lambda _n: True)
            for a in np.flatnonzero(r.live & r.stage_input):
                n = int(r.neuron[a])
                if int(stage.input_map[of[n]].node_id) in held: rows.setdefault(n, []).append((h, int(a)))
        if not rows: continue
        n = rng.choice(sorted(rows)); k = of[n]; old = stage.input_map[k]; end = max(int(s.offset) + int(s.size) for s in stage.input_map); delays = replay_delays(stage)
        stage.input_map.append(type(old)(node_id=int(old.node_id), offset=end, size=int(old.size))); delays[len(stage.input_map) - 1] = delays.get(k, 0) - 1; setattr(stage, REPLAY_DELAYS, delays)
        for h, a in rows[n]:
            core = stage.hard_core_mapping.cores[h]; src = copy.copy(core.axon_sources[a]); src.neuron_ = end + n - int(old.offset); core.axon_sources[a] = src; core._axon_source_spans = None
        return f"stage {stage.name}: neuron {n - int(old.offset)} of node {int(old.node_id)} is replayed one step late to {len(rows[n])} core row(s)"
    return None


def rows(m, rng):
    cores = [(s, i) for s in neural(m) for i in range(len(s.hard_core_mapping.cores))]
    for _ in range(200):
        stage, at = rng.choice(cores); core = stage.hard_core_mapping.cores[at]; grid = np.asarray(core.get_core_matrix()); src = core.axon_sources
        live = [a for a in range(int(core.axons_per_core - core.available_axons)) if not src[a].is_off_ and not src[a].is_always_on_ and np.any(grid[a] != 0)]
        if len(live) < 2: continue
        a, b = rng.sample(live, 2)
        if (src[a].core_, src[a].neuron_, src[a].is_input_) == (src[b].core_, src[b].neuron_, src[b].is_input_) or not np.any(grid[a] != grid[b]): continue
        src[a], src[b] = src[b], src[a]; core._axon_source_spans = None
        return f"stage {stage.name}, core {at}: the sources of rows {a} and {b} are exchanged"
    return None


def theta(m, rng):
    cores = [(q, s, i) for q, s in enumerate(neural(m)) for i in range(len(s.hard_core_mapping.cores))]; at = rng.randrange(len(cores)); q, stage, i = cores[at]; mine = float(np.max(stage.hard_core_mapping.cores[i].threshold))
    for step in range(1, len(cores)):
        for other in rng.sample((at - step, at + step), 2):
            if 0 <= other < len(cores):
                _q, s, j = cores[other]; value = float(np.max(s.hard_core_mapping.cores[j].threshold))
                if value != mine:
                    stage.hard_core_mapping.cores[i].threshold = value
                    return f"stage {stage.name}, core {i}: threshold {value:g} of core {j} of stage {s.name} instead of {mine:g}"
    return None


PLANT = {"late": late, "rows": rows, "theta": theta}
