"""``ir-tiling`` and the neurons without a reader: one that neither IR reads may stand in one of them only and is named
in the report; every planted fault beside it is rejected by name. On per-cycle LIF, per-event cores and value cores."""

from __future__ import annotations

import contextlib
import io
import json
from dataclasses import dataclass, replace
from typing import Any, Callable, List, Tuple

import numpy as np
import pytest

from mimarsinan.certification.program_check import CheckDeclaration, check_deployment
from mimarsinan.certification.program_check.report import ESTABLISHED, FAILED
from mimarsinan.certification.randomized.runner import deployment, reference
from mimarsinan.mapping.ir import ComputeOp, IRSource

from unit.certification.program_check import per_event_vehicles as V
from unit.certification.program_check import test_ir_tiling as TT

KINDS = ("per_cycle", "per_event", "value")
OFF = IRSource(node_id=-1, index=0)


@dataclass
class Pair:
    """A network's IR at the declared geometry and at unbounded geometry; perceptron ``hidden`` is read by perceptron
    ``reader`` and is no output of the network."""

    tiled: Any
    unbounded: Any
    hidden: int
    reader: int
    check: Callable[[], Any]


def _flat(sources) -> list:
    return np.asarray(sources, dtype=object).flatten().tolist()


def _nodes(ir, perceptron: int) -> list:
    return [n for n in ir.get_neural_cores() if n.perceptron_index == perceptron]


def _home(ir, perceptron: int, channel: int) -> Tuple[Any, int]:
    """The node and column that compute ``channel`` of ``perceptron``."""
    return next((n, channel - n.perceptron_output_slice[0]) for n in _nodes(ir, perceptron)
                if n.perceptron_output_slice[0] <= channel < n.perceptron_output_slice[1])


def _pair(kind: str) -> Pair:
    if kind == "value":
        seed, instance, constraints, arm = TT._value_case()
        unbounded = reference(instance, arm).ir
        tiled, _mapping = deployment(instance, constraints, seed, arm)
        for ir in (tiled, unbounded):   # the draw exposes every layer: perceptron 1 stops being an output
            hidden = {int(n.id) for n in _nodes(ir, 1)}
            ir.output_sources = np.array([s for s in _flat(ir.output_sources) if int(s.node_id) not in hidden],
                                         dtype=object)
        decl = CheckDeclaration(semantics="value_integer", window=1, pass_transfer="collapse",
                                accumulation={"value_census": "float64", "int64_golden": "int64"},
                                upload={"value_census": "float32"})

        def check():
            return check_deployment(TT._program_of(tiled, instance, constraints), ir_graph=tiled, declaration=decl,
                                    unbounded_ir=unbounded)
        return Pair(tiled, unbounded, 1, 2, check)
    tiled, unbounded = V.integer_ir(V.chain(), max_neurons=4), V.integer_ir(V.chain())
    cores = V.cores(4)

    def check():
        return check_deployment(V.pack(tiled, cores, splitting=False), ir_graph=tiled, unbounded_ir=unbounded,
                                declaration=V.declaration(cores, firing_granularity=kind))
    return Pair(tiled, unbounded, 1, 2, check)


def _drop(ir, perceptron: int, channel: int) -> None:
    node, column = _home(ir, perceptron, channel)
    rows, width = np.shape(node.get_core_matrix(ir))
    held = list(node.pruned_col_mask or [False] * width)
    held[column] = True
    node.pruned_col_mask, node.pruned_row_mask = held, list(node.pruned_row_mask or [False] * rows)


def _rows_reading(ir, reader, perceptron: int, channel: int) -> List[int]:
    node, column = _home(ir, perceptron, channel)
    return [r for r, s in enumerate(_flat(reader.input_sources))
            if (int(s.node_id), int(s.index)) == (int(node.id), column)]


def _off(ir, pair: Pair, channel: int) -> None:
    """Every read of the hidden perceptron's ``channel`` off, as the dead-read pass leaves it."""
    for reader in _nodes(ir, pair.reader):
        flat = _flat(reader.input_sources)
        for r in _rows_reading(ir, reader, pair.hidden, channel):
            flat[r] = OFF
            TT._matrix(reader)[r] = 0
        reader.input_sources = np.array(flat, dtype=object)


def _read(ir, pair: Pair, channel: int, weight: float) -> None:
    """The first tile of the reading perceptron reads ``channel`` on an off row, with ``weight``."""
    reader, (node, column) = _nodes(ir, pair.reader)[0], _home(ir, pair.hidden, channel)
    flat = _flat(reader.input_sources)
    row = next(r for r, s in enumerate(flat) if int(s.node_id) == -1)
    flat[row] = IRSource(node_id=int(node.id), index=column)
    reader.input_sources = np.array(flat, dtype=object)
    TT._matrix(reader)[row, 0] = weight


#: The channel without a reader and a read one of the same tile (the last tile of the hidden perceptron).
def _channels(pair: Pair) -> Tuple[int, int]:
    end = max(n.perceptron_output_slice[1] for n in _nodes(pair.tiled, pair.hidden))
    return end - 1, end - 2


def _unread_pair(kind: str, holder: str = "deployed") -> Tuple[Pair, int, int]:
    """The pair with one hidden neuron that nothing reads, which only the ``holder`` IR still holds."""
    pair = _pair(kind)
    unread, read = _channels(pair)
    for ir in (pair.tiled, pair.unbounded):
        _off(ir, pair, unread)
    _drop(pair.unbounded if holder == "deployed" else pair.tiled, pair.hidden, unread)
    return pair, unread, read


def _checked(pair: Pair):
    with contextlib.redirect_stdout(io.StringIO()):
        return pair.check()


def _rejected(report, *rules: str) -> List[str]:
    result = report.results["ir-tiling"]
    found = {v.rule for v in result.violations}
    assert result.status == FAILED and set(rules) <= found, (result.status, [v.text() for v in result.violations])
    assert "ir-tiling" in report.theorem1 and report.theorem1.startswith("failed"), report.theorem1
    return [v.text() for v in result.violations if v.rule in rules]


@pytest.mark.parametrize("holder", ["deployed", "unbounded"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_neuron_without_a_reader_may_stand_in_one_ir_only_and_the_report_names_it(kind, holder):
    pair, unread, _read_channel = _unread_pair(kind, holder)
    report = _checked(pair)
    result = report.results["ir-tiling"]
    assert result.status == ESTABLISHED, [v.text() for v in result.violations]
    assert not report.violated("theorem1"), report.theorem1
    named = {holder: {"neurons": 1, "first": f"perceptron {pair.hidden} channel {unread}"}}
    assert report.counts["unread_neurons_of_one_ir"] == named == report.to_dict()["counts"]["unread_neurons_of_one_ir"]
    text = f"1 neuron(s) without a reader stand in the {holder} IR only, first perceptron {pair.hidden} channel {unread}"
    assert text in result.note and text in report.summary()
    assert json.loads(report.certificate_records()[0]["detail"])["unread_neurons_of_one_ir"] == named


@pytest.mark.parametrize("kind", KINDS)
def test_two_irs_that_hold_the_same_neurons_name_none(kind):
    report = _checked(_pair(kind))
    assert report.results["ir-tiling"].status == ESTABLISHED
    assert "unread_neurons_of_one_ir" not in report.counts and "without a reader" not in report.summary()


@pytest.mark.parametrize("kind", KINDS)
def test_a_dropped_neuron_that_has_a_reader(kind):
    pair, unread, read = _unread_pair(kind)
    _drop(pair.tiled, pair.hidden, read)
    texts = _rejected(_checked(pair), "missing_neuron")
    assert f"channel {read}, read by node" in texts[0]


@pytest.mark.parametrize("kind", KINDS)
def test_a_dropped_neuron_that_is_a_network_output(kind):
    pair, _unread, _read_channel = _unread_pair(kind)
    last = max(int(n.perceptron_index) for n in pair.tiled.get_neural_cores())
    _drop(pair.tiled, last, 0)
    texts = _rejected(_checked(pair), "missing_neuron", "program_outputs")
    assert any("read by the network's output" in t for t in texts), texts


@pytest.mark.parametrize("kind", KINDS)
def test_an_unread_neuron_in_the_place_of_a_read_one(kind):
    """The unread neuron's column and the read one's trade places in the tile: its readers now read the other fan-in."""
    pair, unread, read = _unread_pair(kind)
    node, a = _home(pair.tiled, pair.hidden, unread)
    b = _home(pair.tiled, pair.hidden, read)[1]
    matrix = TT._matrix(node)
    assert np.any(matrix[:, a] != matrix[:, b])
    matrix[:, [a, b]] = matrix[:, [b, a]]
    _rejected(_checked(pair), "fan_in")


@pytest.mark.parametrize("kind", KINDS)
def test_a_reader_that_reads_the_unread_neuron_in_the_place_of_its_own(kind):
    pair, unread, read = _unread_pair(kind)
    node, column = _home(pair.tiled, pair.hidden, unread)
    for reader in _nodes(pair.tiled, pair.reader):
        flat = _flat(reader.input_sources)
        for r in _rows_reading(pair.tiled, reader, pair.hidden, read):
            flat[r] = IRSource(node_id=int(node.id), index=column)
        reader.input_sources = np.array(flat, dtype=object)
    texts = _rejected(_checked(pair), "extra_neuron", "fan_in")
    assert any(f"channel {unread}, read by node" in t for t in texts), texts


@pytest.mark.parametrize("kind", KINDS)
def test_an_unread_neuron_that_takes_the_rows_of_a_read_one(kind):
    """A row of the tile holds the unread neuron's weight only: the read neuron beside it lost its own."""
    pair, unread, read = _unread_pair(kind)
    node, a = _home(pair.tiled, pair.hidden, unread)
    b = _home(pair.tiled, pair.hidden, read)[1]
    matrix = TT._matrix(node)
    row = int(np.flatnonzero(matrix[:, b])[0])
    matrix[row, a], matrix[row, b] = matrix[row, b], 0.0
    _rejected(_checked(pair), "fan_in")


@pytest.mark.parametrize("weight", [1.0, 0.0], ids=["weighted", "zero_row"])
@pytest.mark.parametrize("holder,rule", [("deployed", "extra_neuron"), ("unbounded", "missing_neuron")])
@pytest.mark.parametrize("kind", KINDS)
def test_an_unread_neuron_that_gains_a_reader(kind, holder, rule, weight):
    """On either IR, held or dropped there, and on a row of zero weights too."""
    pair, unread, _read_channel = _unread_pair(kind, holder)
    _read(pair.tiled, pair, unread, weight)
    texts = _rejected(_checked(pair), rule)
    assert f"channel {unread}, read by node" in texts[0] and "of the deployed IR" in texts[0]


@pytest.mark.parametrize("kind", KINDS)
def test_an_unread_neuron_that_becomes_a_network_output(kind):
    pair, unread, _read_channel = _unread_pair(kind)
    node, column = _home(pair.tiled, pair.hidden, unread)
    flat = _flat(pair.tiled.output_sources)
    pair.tiled.output_sources = np.array(flat[:-1] + [IRSource(node_id=int(node.id), index=column)], dtype=object)
    texts = _rejected(_checked(pair), "extra_neuron", "program_outputs")
    assert any("read by the network's output" in t for t in texts), texts


@pytest.mark.parametrize("kind", KINDS)
def test_a_changed_weight_of_a_read_neuron(kind):
    pair, _unread, read = _unread_pair(kind)
    node, column = _home(pair.tiled, pair.hidden, read)
    TT._matrix(node)[0, column] += 1.0
    _rejected(_checked(pair), "fan_in")


@pytest.mark.parametrize("kind", KINDS)
def test_a_changed_stored_value_of_a_read_neuron(kind):
    pair, _unread, _read_channel = _unread_pair(kind)
    for node in _nodes(pair.tiled, pair.hidden):
        if kind == "value":
            node.readout_law = replace(node.readout_law, m0=np.asarray(node.readout_law.m0) + 1)
        else:
            node.threshold = float(node.threshold) + 1.0
    _rejected(_checked(pair), "law" if kind == "value" else "threshold")


@pytest.mark.parametrize("holder", ["deployed", "unbounded"])
def test_a_host_op_is_a_reader(holder):
    """A neuron that only a host op reads is held by both IRs or the check rejects it."""
    pair, unread, _read_channel = _unread_pair("value", holder)
    for ir in (pair.tiled, pair.unbounded):
        node, column = _home(ir, pair.hidden, unread)
        ir.nodes.append(ComputeOp(id=max(int(n.id) for n in ir.nodes) + 1, name="host_reader", op_type="Identity",
                                  input_sources=np.array([IRSource(node_id=int(node.id), index=column)], dtype=object),
                                  params={}, input_shape=(1,), output_shape=(1,)))
    from mimarsinan.certification.program_check.unbounded.keys import KeySpace, keyed
    from mimarsinan.certification.program_check.unbounded.unread import compare_held

    space, failed = KeySpace(), []
    unread_held = compare_held(keyed(pair.tiled, space, "deployed"), keyed(pair.unbounded, space, "unbounded"),
                               lambda rule, where, detail: failed.append((rule, detail)))
    assert not unread_held and len(failed) == 1 and "(host_reader)" in failed[0][1]
    assert failed[0][0] == ("extra_neuron" if holder == "deployed" else "missing_neuron")
