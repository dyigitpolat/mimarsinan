""
import copy, dataclasses
from mimarsinan.search.problems.partition.exact import ExactPartition
from mimarsinan.search.problems.partition.instance import Layer, Unit
from mimarsinan.search.problems.partition.spans import Spans


class SliceWave:
    ""

    def __init__(self, whole, level_of, keys, whole_key, counts):
        self.whole, self.level_of, self.keys, self.whole_key = whole, level_of, keys, whole_key
        self.count = counts
        self.seen = {}

    def lower_bound(self, first, last, copies, inputs=1):
        a = self.level_of[first]
        return max(self.level_of[lv] - a + -(-n * int(inputs) // int(copies[k])) for lv in range(first, last + 1) for k, n in self.count[lv].items())

    def passes(self, first, last, copies, inputs=1):
        a, b = self.level_of[first], self.level_of[last]; held = {}
        for lv in range(first, last + 1):
            for k in self.count[lv]:
                w = self.whole_key[k]; assert held.setdefault(w, int(copies[k])) == int(copies[k])

        named = tuple(sorted(held.items(), key=repr)); at = (a, b, named, int(inputs))
        if at not in self.seen:
            full = {k: held.get(k, n) for tally in self.whole.count[a:b + 1] for k, n in tally.items()}
            self.seen[at] = self.whole.passes(a, b, full, inputs)
        return self.seen[at]


def fine_unit(unit, softcores_of_unit, last_level, neurons=64):
    ""
    if unit.wave is None:
        return unit
    levels, level_of, keys, whole_key, counts, specs, at_level, virtual = [], [], [], {}, [], [], {}, 0
    slices_of = {}
    for d, layers in enumerate(unit.levels):
        for layer in layers:
            widths = {k: unit._template[k].output_count for k in layer.keys}
            n = max(-(-w // neurons) for w in widths.values())
            for j in range(n):
                held = []
                for k in layer.keys:
                    w = widths[k]; lo, hi = j * neurons, min(w, (j + 1) * neurons)
                    if hi <= lo: continue
                    s = ("slice", k, j); held.append(s); whole_key[s] = k; slices_of.setdefault(k, []).append((len(levels), hi - lo, w))
                    keys.append(s); specs.append(dataclasses.replace(unit._template[k], output_count=hi - lo))
                levels.append([Layer(None if layer.index is None else 10_000 * (layer.index + 1) + j, tuple(held), layer.count)])
                level_of.append(d); counts.append({s: unit.wave.count[d][whole_key[s]] for s in held})
    end_of = {d: max(i for i, x in enumerate(level_of) if x == d) for d in range(len(unit.levels))}
    values = [[] for _ in levels]
    for i, (key, last) in enumerate(zip(unit.wave.keys, last_level)):
        if last is None: continue
        for lv, part, _w in slices_of[key]:
            values[lv].append((part, len(levels) if last >= len(unit.levels) else end_of[last]))
    fine = Unit(unit.segment, unit.first_level, levels, specs, unit.chip, SliceWave(unit.wave, level_of, keys, whole_key, counts), values)
    return fine


def last_levels(problem):
    ""
    from mimarsinan.mapping.support.wavefront_rules import segment_producers
    out, members = [], {}
    for i, spec in enumerate(problem.softcores):
        members.setdefault(int(problem.runs[i]), []).append(i)
    readers = {}
    for sid in sorted(members):
        reads = segment_producers(problem.producers, members[sid]) or []
        readers[sid] = reads
    for u, unit in enumerate(problem.spans.units):
        sid = sorted(members)[unit.segment]; specs = [problem.softcores[i] for i in members[sid]]; at = {id(s): k for k, s in enumerate(specs)}
        order = [at[id(s)] for s in unit.specs]; inside = {k: n for n, k in enumerate(order)}
        tags = sorted({int(s.latency_tag or 0) for s in unit.specs}); depth = {k: tags.index(int(specs[k].latency_tag or 0)) for k in order}
        last = [None] * len(order)
        for i, prod in enumerate(readers[sid]):
            for p in prod:
                if p in inside:
                    d = depth.get(i, len(unit.levels)); n = inside[p]; last[n] = d if last[n] is None else max(last[n], d)
        out.append(last)
    return out


class FineProblem:
    ""

    def __init__(self, problem, neurons=64):
        lasts = last_levels(problem)
        units = [fine_unit(u, None, last, neurons) for u, last in zip(problem.spans.units, lasts)]
        level = 0
        for u in units:
            u.first_level = level; level += len(u.levels)
        self.chip, self.times, self.inputs = problem.chip, problem.times, problem.inputs
        self.spans = Spans(units, problem.chip, problem.times, problem.inputs); self.exact = ExactPartition(self.spans)

    def cuts(self):
        return [(u, len(unit.levels)) for u, unit in enumerate(self.spans.units) if unit.wave is not None]

    def plan_of(self, cuts):
        from mimarsinan.search.problems.partition.planners import PartitionProblem
        return PartitionProblem.plan_of(self, cuts)
