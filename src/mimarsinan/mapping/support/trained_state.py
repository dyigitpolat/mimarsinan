"""The declared quantizer state of a network trained with one grid per lane: the map ``quantizer_state`` reads, written
from the trained grids (by the FX node that rounds) and the toolchain's own lane plan, so it names exactly the sites the
toolchain reads. A lane's grid is declared where its lane ends on chip at the node that training rounds; a pool lane's
offset is declared with its range; a perceptron whose value training does not round before a host operation reads it is
declared unrounded, and the operations after it stay on the host. A grid behind a host operation is declared there, and
the host rounds the operation's output on it, unless every reader is a segment entry that rounds on the same grid. A
trained grid without a place is refused by name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection, Dict, FrozenSet, List, Mapping, Optional, Tuple

from mimarsinan.mapping.lanes.declaration import lanes_executed
from mimarsinan.mapping.lanes.plan import LanePlan, plan_lanes
from mimarsinan.mapping.mappers.compute_op_mapper import ComputeOpMapper
from mimarsinan.mapping.support.quantizer_state import (
    QUANTIZER_STATE_FORMAT,
    QuantizerStateError,
    perceptron_fx_names,
)
from mimarsinan.models.nn.activations.lane_quantization import unsigned_levels
from mimarsinan.torch_mapping.encoding_layers import segment_entry_perceptrons


@dataclass(frozen=True)
class TrainedGrid:
    """A grid training rounds on: codes ``0..2^b - 1`` over ``range``, shifted by ``offset`` where ``signed``."""

    range: float
    offset: float = 0.0
    signed: bool = False
    rounding: Optional[str] = None

    def readout(self) -> Dict[str, float]:
        body = {"readout_range": float(self.range)}
        return {**body, "readout_offset": float(self.offset)} if self.signed else body

    def entry(self, levels: int) -> Dict[str, Any]:
        body: Dict[str, Any] = {"scale": float(self.range), "codes": [0, int(levels)]}
        if self.signed:
            body["offset"] = float(self.offset)
        return body if self.rounding is None else {**body, "rounding": self.rounding}


def _read_grid(node: Any, trained: Collection[str]) -> str:
    """The trained node whose grid ``node`` reads, back through single-input nodes."""
    source = node.args[0]
    while source.name not in trained:
        inputs = list(source.all_input_nodes)
        if len(inputs) != 1:
            raise QuantizerStateError(f"{node.name!r} reads {source.name!r}, which is no trained grid and joins "
                                      f"{len(inputs)} values: the grid it reads is not determined")
        source = inputs[0]
    return source.name


def _written_grid(node: Any, trained: Collection[str]) -> Tuple[Optional[str], List[str]]:
    """The trained node that first rounds ``node``'s value along its only readers, and the nodes from ``node``
    (excluded) to it; ``None`` where the value has several readers or leaves the network first."""
    passed: List[str] = []
    while node.name not in trained:
        users = list(node.users)
        if len(users) != 1 or users[0].op == "output":
            return None, passed
        node = users[0]
        passed.append(node.name)
    return node.name, passed


def _read_unrounded(node: Any, host: Collection[str], crossbars: Collection[str], entry_grid: Mapping[str, str]) -> bool:
    """Whether some reader takes the value of the trained ``node`` before an entry rounds it on its grid: a host
    operation, a core that reads no such entry or the network's output, through nodes that only move elements."""
    waiting, seen = list(node.users), set()
    while waiting:
        user = waiting.pop()
        if user in seen:
            continue
        seen.add(user)
        if user.op == "output" or user.name in host:
            return True
        if user.name not in crossbars:
            waiting.extend(user.users)
        elif entry_grid.get(user.name) != node.name:
            return True
    return False


def _host_nodes(model_repr: Any, plan: LanePlan) -> FrozenSet[str]:
    order, _, _ = model_repr._ensure_exec_graph()
    absorbed = plan.absorbed()
    return frozenset(str(n.name) for n in order if isinstance(n, ComputeOpMapper) and id(n) not in absorbed)


def trained_state_document(model_repr: Any, graph: Any, trained: Mapping[str, TrainedGrid],
                           platform: Mapping[str, Any], *, source: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """``(map document, report)`` of the converted ``model_repr`` on ``platform`` (its ``activation_bits``,
    ``readout_law`` and ``onchip_arithmetic``). ``graph``: the trained network's FX graph; ``trained``: per FX node name
    the grid training rounds its output on. A map that rounds on the host or leaves a value unrounded states every
    grid's sites (``trained``). Refused by name where no lane runs, a grid is not determined or a grid has no place."""
    declaration = lanes_executed(platform)
    if declaration is None:
        raise QuantizerStateError("a map of trained lane grids needs a chip that runs lanes (onchip_arithmetic classes "
                                  "beside readout_law)")
    nodes = {n.name: n for n in graph.nodes}
    crossbars = perceptron_fx_names(model_repr)
    foreign = sorted((set(crossbars) | set(trained)) - set(nodes))
    if foreign:
        raise QuantizerStateError(f"{foreign[:6]} are no nodes of the trained network's graph")
    written = {name: _written_grid(nodes[name], trained) for name in crossbars}
    unrounded: FrozenSet[str] = frozenset()
    while True:  # an operation an unrounded value keeps on the host may leave another value unrounded
        plan = plan_lanes(model_repr, declaration, unrounded)
        host = _host_nodes(model_repr, plan)
        found = frozenset(name for name, (grid, passed) in written.items() if grid is not None and host & set(passed))
        if found <= unrounded:
            break
        unrounded |= found
    levels = unsigned_levels(int(platform["activation_bits"]))
    entries = {id(p) for p in segment_entry_perceptrons(model_repr, plan.absorbed())}
    perceptrons: Dict[str, Dict[str, Any]] = {}
    sites: Dict[str, List[str]] = {}
    entry_grid: Dict[str, str] = {}
    for name in sorted(crossbars):
        body: Dict[str, Any] = {}
        if id(crossbars[name]) in entries:
            grid = entry_grid[name] = _read_grid(nodes[name], trained)
            sites.setdefault(grid, []).append(f"entry:{name}")
            body["entry"] = trained[grid].entry(levels)
        output = written[name][0]
        if name in unrounded:
            body["unrounded"] = True
        elif output is not None:
            sites.setdefault(output, []).append(f"readout:{name}")
            body.update(trained[output].readout())
        if body:
            perceptrons[name] = body
    pools = {str(lane.pool.name): trained[str(lane.pool.name)].readout() for lane in plan.pool_lanes
             if str(lane.pool.name) in trained}
    for name in pools:
        sites.setdefault(name, []).append(f"lane:{name}")
    grids = {name: trained[name].entry(levels) for name in sorted(set(trained) & host)
             if _read_unrounded(nodes[name], host, crossbars, entry_grid)}
    for name in grids:
        sites.setdefault(name, []).append(f"host:{name}")
    if missing := sorted(set(trained) - set(sites)):
        raise QuantizerStateError(f"trained grids {missing} have no place in the program: no lane ends there, no "
                                  f"segment entry reads them and no host operation of that name could round")
    report = {"perceptrons": len(crossbars), "lane_plan": plan.counts(), "unrounded": sorted(unrounded),
              "left_calibrated": sorted(n for n in crossbars if n not in unrounded and written[n][0] is None)
              + sorted(str(lane.pool.name) for lane in plan.pool_lanes if str(lane.pool.name) not in trained),
              "host_grids": sorted(grids)}
    document: Dict[str, Any] = {"format": QUANTIZER_STATE_FORMAT, "perceptrons": perceptrons, "lanes": pools,
                                "source": source}
    if grids or unrounded:
        document.update(trained={name: sorted(found) for name, found in sorted(sites.items())})
    if grids:
        document.update(host=grids)
    return document, report
