"""A deployed integer value program flattened for a batched array executor.

Every read of a tile becomes one ``TileRead``: the code columns its rows take, the tile it reads and the law of its
columns. The reads are levelled by their data dependencies, so the passes of a residency chain that read one tile fall
into one level and run as one product. Values never depend on the order of independent reads, so the outputs are those
of the stage order.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from mimarsinan.chip_simulation.array_run.program.array_program import RAW_INPUT, ArrayProgram, HostStep, TileRead
from mimarsinan.chip_simulation.array_run.program.columns import ZERO_COLUMN, EntryColumns
from mimarsinan.chip_simulation.array_run.program.tiles import (
    WriteEvent, WrittenTile, block_at, kernel_columns, kernel_rows, layer_key, physical_cores,
)
from mimarsinan.chip_simulation.array_run.program.write_events import ProgramLoads, StageLoad, program_loads
from mimarsinan.chip_simulation.array_run.refusals import ArrayProgramError
from mimarsinan.mapping.ir.gather_plan import gather_plan_for
from mimarsinan.mapping.support.spike_source_columns import INPUT, ON, SpikeSourceColumns
from mimarsinan.mapping.support.value_layouts import placement_value
from mimarsinan.mapping.support.wavefront_stages import serves_slot


def _payload(placed: Any) -> tuple:
    """What identifies a placed block's content: its payload and the rows, columns and signs taken from it."""
    return (*placed.content_key()[:3], getattr(placed, "row_signs", np.zeros(0)).tobytes(), placed.axons, placed.neurons)


def _wires(sources: Any) -> SpikeSourceColumns:
    """The sources of a core's rows, or of a stage's outputs, as columns."""
    return SpikeSourceColumns.of(sources if isinstance(sources, SpikeSourceColumns)
                                 else np.asarray(sources, dtype=object).flatten().tolist())


class _Flattener:
    def __init__(self, loads: ProgramLoads) -> None:
        self.loads = loads
        self.out = ArrayProgram()
        self.entries = EntryColumns(self.out.columns)
        self.host_level: Dict[int, int] = {RAW_INPUT: 0}
        self._tiles: Dict[WriteEvent, int] = {}
        self._blocks: Dict[tuple, int] = {}
        self._bias_layers: set = set()

    def _node_level(self, node: int) -> int:
        if node in self.out.nodes:
            return self.out.columns.level_of(self.out.nodes[node])
        if node not in self.host_level:
            raise ArrayProgramError(f"node {node} is read before any stage produces it")
        return self.host_level[node]

    def compute(self, op: Any) -> None:
        nodes = tuple(int(n) for n in gather_plan_for(op).referenced_node_ids)
        level = 1 + max((self._node_level(n) for n in nodes), default=0)
        self.out.hosts.append(HostStep(level, op, nodes))
        self.host_level[int(op.id)] = level

    def neural(self, stage: Any, load: StageLoad) -> None:
        hcm = stage.hard_core_mapping
        width = max((s.offset + s.size for s in stage.input_map), default=0)
        codes = np.full(width, -1, dtype=np.int64)
        node, position = np.full(width, RAW_INPUT, dtype=np.int64), np.zeros(width, dtype=np.int64)
        for s in stage.input_map:
            at = slice(s.offset, s.offset + s.size)
            node[at], position[at] = int(s.node_id), np.arange(s.size)
            if int(s.node_id) in self.out.nodes:
                codes[at] = self.out.nodes[int(s.node_id)][: s.size]
        segment = (codes, node, position)
        placements = hcm.soft_core_placements_per_hard_core
        wires = {i: _wires(hcm.cores[i].axon_sources) for i, ps in enumerate(placements) if ps}
        base = np.full(len(hcm.cores), -1, dtype=np.int64)
        for index in self._order(wires):
            base[index] = self._core(hcm.cores[index], placements[index], load, index, segment, base, wires[index])
        out = _wires(hcm.output_sources)
        if ((out.flags & (INPUT | ON)) > 0).any():
            raise ArrayProgramError(f"stage {stage.name!r} passes an input through to its output: no core computes it")
        columns = np.where(out.flags == 0, base[np.maximum(out.core, 0)] + out.neuron, ZERO_COLUMN)
        for s in stage.output_map:
            self.out.nodes[int(s.node_id)] = columns[s.offset: s.offset + s.size]

    @staticmethod
    def _order(wires: Dict[int, SpikeSourceColumns]) -> List[int]:
        """The placed cores, each after the cores it reads."""
        placed = list(wires)
        sources = {i: set(np.unique(w.core[w.flags == 0]).tolist()) for i, w in wires.items()}
        order: List[int] = []
        done: set = set()
        while placed:
            ready = [i for i in placed if sources[i] <= done]
            if not ready:
                raise ArrayProgramError("the cores of a pass read each other in a cycle, or read a core without a tile")
            order += ready
            done.update(ready)
            placed = [i for i in placed if i not in done]
        return order

    def _core(self, core: Any, placements: Any, load: StageLoad, index: int, segment, base: np.ndarray,
              wires: SpikeSourceColumns) -> int:
        law = getattr(core, "readout_law", None)
        if law is None:
            raise ArrayProgramError("a core without an integer readout law: the array executor runs integer programs")
        fed, given, always_on = wires.flags == 0, wires.flags == INPUT, wires.flags == ON
        inputs = np.zeros(int(core.axons_per_core), dtype=np.int64)
        inputs[fed] = base[wires.core[fed]] + wires.neuron[fed]
        inputs[given] = segment[0][wires.neuron[given]]
        step, offset, operand_rows = self._row_grids(core, law, placements)
        host = np.flatnonzero(given & (inputs < 0))
        if len(host):
            self._encode(core, host, wires.neuron[host], segment, inputs, step, offset, fed_by_core=bool(fed.any()))
        read = inputs != ZERO_COLUMN
        have = self.out.columns.grid_of(inputs[read])
        if not (np.array_equal(have[0], step[read]) and np.array_equal(have[1], offset[read])):
            raise ArrayProgramError("a core reads a producer on another grid than its law states")
        level = 1 + self.out.columns.level_of(inputs)
        n = law.columns
        first = self.out.columns.append(law.output_step, getattr(law, "output_offset", np.zeros(n)), law.lo, law.hi,
                                        np.full(n, level))
        shared = len(load.head_cores[load.ordinals[index]].matrix_placements) > 1
        crossbar = np.where(np.isin(np.arange(len(inputs)), operand_rows[operand_rows >= 0]), ZERO_COLUMN, inputs)
        for p in placements:
            a, b = int(p["axon_offset"]), int(p["neuron_offset"])
            tile = self._tile(p, load, index, core)
            rows, cols = slice(a, a + int(p["axons"])), slice(b, b + int(p["neurons"]))
            ops = operand_rows[cols]
            if always_on[rows].any():
                self._bias_layers.add(self.out.tiles[tile].layer)
            self.out.tiles[tile].readers.append(int(p["ir_node_id"]))
            self.out.reads.append(TileRead(
                level=level, tile=tile, node=int(p["ir_node_id"]), inputs=crossbar[rows],
                operands=np.where(ops >= 0, inputs[np.maximum(ops, 0)], ZERO_COLUMN), outputs=first + b,
                law=placement_value(core, "readout_law", cols.start, cols.stop, value=law),
                core_inputs=crossbar if shared else None))
        return first

    @staticmethod
    def _row_grids(core: Any, law: Any, placements: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Per row the step and offset of the grid it reads, and per column the row of its fused operand (-1: none)."""
        step, offset = np.full(int(core.axons_per_core), np.inf), np.zeros(int(core.axons_per_core))
        grid = getattr(core, "boundary_grid", None)
        entry = 0.0 if grid is None or not grid.armed else float(grid.entry_offset())
        for p in placements:
            rows, column = slice(p["axon_offset"], p["axon_offset"] + p["axons"]), int(p["neuron_offset"])
            step[rows] = law.input_step[column]
            offset[rows] = law.input_offset[column] if hasattr(law, "operand_row") else entry
        operand_rows = np.asarray(getattr(law, "operand_row", np.full(law.columns, -1)), dtype=np.int64)
        present = operand_rows >= 0
        if present.any():
            step[operand_rows[present]] = law.operand_step[present]
            offset[operand_rows[present]] = law.operand_offset[present]
        return step, offset, operand_rows

    def _encode(self, core: Any, rows, read, segment, inputs, step, offset, *, fed_by_core: bool) -> None:
        """Give every row a host value feeds (``read``: its stage input) its code column on the grid the row reads."""
        grid = getattr(core, "boundary_grid", None)
        grid = grid if grid is not None and grid.armed and not fed_by_core else None
        if grid is not None and not (step[rows] == float(grid.step)).all():
            raise ArrayProgramError("a core's entry grid differs from the grid its law reads")
        for node, s, o in sorted({(int(n), float(a), float(b)) for n, a, b in
                                  zip(segment[1][read], step[rows], offset[rows])}):
            at = (segment[1][read] == node) & (step[rows] == s) & (offset[rows] == o)
            inputs[rows[at]] = self.entries.of(node, segment[2][read[at]], level=self._node_level(node), grid=grid,
                                               step=s, offset=o)

    def _tile(self, placement: Any, load: StageLoad, index: int, core: Any) -> int:
        """The written tile a placed soft core reads, its cells checked against the loaded core's."""
        a, b = int(placement["axon_offset"]), int(placement["neuron_offset"])
        event = (load.head, load.ordinals[index], a, b)
        loaded, mine = block_at(load.head_cores[event[1]], a, b), block_at(core, a, b)
        if loaded is None or mine is None:
            raise ArrayProgramError(f"a tile at rows {a}, columns {b} has no weight block on its loaded core")
        block = self._block(loaded)
        if mine is not loaded and not self._holds(block, mine):
            raise ArrayProgramError("a resident pass reads other weights than its loading pass wrote")
        known = self._tiles.get(event)
        if known is not None:
            return known
        head = load.head_cores[event[1]]
        rows, columns = kernel_rows(placement, loaded), kernel_columns(placement)
        layer = layer_key(placement)
        self.out.layer_max[layer] = max(self.out.layer_max.get(layer, 0.0),
                                        float(np.abs(self.out.blocks[block].astype(np.float64)).max(initial=0.0)))
        shape = self.out.layer_shape.get(layer, (0, 0))
        self.out.layer_shape[layer] = (max(shape[0], int(rows.max(initial=-1)) + 1),
                                       max(shape[1], int(columns.max(initial=-1)) + 1))
        self._tiles[event] = len(self.out.tiles)
        self.out.tiles.append(WrittenTile(
            event=event, layer=layer, rows=rows, columns=columns, block=block,
            core_physical=physical_cores(head),
            stationary=self.loads.stationary(load.head, event[1]),
            banked=placement.get("weight_bank_id") is not None,
            neighbours=tuple((int(m.axon_offset), int(m.axons)) for m in head.matrix_placements
                             if (m.axon_offset, m.neuron_offset) != (a, b))))
        return self._tiles[event]

    def _block(self, placed: Any) -> int:
        """The index of a placed block's integer codes, one per distinct payload."""
        key = _payload(placed)
        if key not in self._blocks:
            weights = np.asarray(placed.materialize())
            codes = np.round(weights).astype(np.int16)
            if not np.array_equal(codes, weights):
                raise ArrayProgramError("a tile holds weights that are no integer codes")
            self._blocks[key] = len(self.out.blocks)
            self.out.blocks.append(codes.astype(np.int8) if np.abs(codes).max(initial=0) < 128 else codes)
        return self._blocks[key]

    def _holds(self, block: int, placed: Any) -> bool:
        """Whether a placed block has the codes of ``block`` (compared once per payload)."""
        key = _payload(placed)
        if self._blocks.get(key) != block:
            if not np.array_equal(self.out.blocks[block], np.asarray(placed.materialize())):
                return False
            self._blocks[key] = block
        return True

    def finish(self, outputs: Any) -> ArrayProgram:
        self.out.entries = self.entries.merged()
        self.out.bias_row_layers = frozenset(self._bias_layers)
        self.out.outputs = tuple(np.asarray(outputs).flatten())
        return self.out


def flatten_program(mapping: Any, *, input_slot: Optional[int] = None) -> ArrayProgram:
    """The flattened form of a deployed program; for a program of input slots, of the stages ``input_slot`` runs."""
    if getattr(mapping, "dynamic_bank_bindings", None):
        raise ArrayProgramError("the program writes activations into cores (operand banks); the array executor holds "
                                "stored weights only")
    loads = program_loads(mapping.stages)
    walk = _Flattener(loads)
    for index, stage in enumerate(mapping.stages):
        if input_slot is not None and not serves_slot(stage, input_slot):
            continue
        if stage.kind == "neural":
            walk.neural(stage, loads.stages[index])
        elif stage.kind == "compute":
            walk.compute(stage.compute_op)
        else:
            raise ArrayProgramError(f"unknown stage kind {stage.kind!r}")
    out = walk.finish(mapping.output_sources)
    out.passes = len({(s.schedule_segment_index, s.schedule_pass_index) for s in mapping.stages if s.kind == "neural"})
    out.writing_passes = loads.writing_passes
    return out
