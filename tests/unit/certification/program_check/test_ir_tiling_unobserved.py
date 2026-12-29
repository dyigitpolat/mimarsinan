"""``ir-tiling`` and the neurons that reach no observed value: one of them, or a whole chain, may stand in one of the two
IRs only and is named in the report; every planted fault beside it, or hidden behind it, is rejected by name. On
per-cycle LIF, per-event cores and value cores."""

from __future__ import annotations

import contextlib
import copy
import io
import json
from dataclasses import dataclass, replace
from typing import Any, Callable, List, Tuple

import numpy as np
import pytest

from mimarsinan.certification.program_check import CheckDeclaration, check_deployment
from mimarsinan.certification.program_check.report import ESTABLISHED, FAILED, ConditionResult
from mimarsinan.certification.program_check.unbounded import check_ir_tiling
from mimarsinan.certification.program_check.unbounded.keys import KeySpace, keyed
from mimarsinan.certification.program_check.unbounded.unobserved import compare_held
from mimarsinan.certification.randomized import executors as ex
from mimarsinan.certification.randomized import program as P
from mimarsinan.certification.randomized.instance import (
    INPUT, NEURAL, STREAMED_LIF, VALUE, Instance, Layer, Network)
from mimarsinan.certification.randomized.runner import deployment, reference
from mimarsinan.mapping.ir import ComputeOp, IRSource
from mimarsinan.mapping.ir.dynamic_bank import DynamicBankBinding
from mimarsinan.mapping.ir.lane_law import LaneLaw

from unit.certification.program_check import per_event_vehicles as V
from unit.certification.program_check import test_ir_tiling as TT
from unit.certification.program_check import tiling_vehicles as TV

KINDS = ("per_cycle", "per_event", "value")
OFF = IRSource(node_id=-1, index=0)
VALUE_DECLARATION = CheckDeclaration(semantics="value_integer", window=1, pass_transfer="collapse",
                                     accumulation={"value_census": "float64", "int64_golden": "int64"},
                                     upload={"value_census": "float32"})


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

        def check():
            return check_deployment(TT._program_of(tiled, instance, constraints), ir_graph=tiled,
                                    declaration=VALUE_DECLARATION, unbounded_ir=unbounded)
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


def _named(report, holder: str, neurons: List[str]) -> None:
    """The counts, the condition's note, the summary and the certificate name the neurons that ``holder`` alone holds."""
    held = {holder: {"neurons": len(neurons), "first": neurons[0], "held": neurons}}
    assert report.counts["unobserved_neurons_of_one_ir"] == held
    assert report.to_dict()["counts"]["unobserved_neurons_of_one_ir"] == held
    text = (f"{len(neurons)} neuron(s) without a path to an observed value stand in the {holder} IR only, first "
            f"{neurons[0]}")
    assert text in report.results["ir-tiling"].note and text in report.summary()
    assert json.loads(report.certificate_records()[0]["detail"])["unobserved_neurons_of_one_ir"] == held


@pytest.mark.parametrize("holder", ["deployed", "unbounded"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_neuron_without_a_reader_may_stand_in_one_ir_only_and_the_report_names_it(kind, holder):
    pair, unread, _read_channel = _unread_pair(kind, holder)
    report = _checked(pair)
    result = report.results["ir-tiling"]
    assert result.status == ESTABLISHED, [v.text() for v in result.violations]
    assert not report.violated("theorem1"), report.theorem1
    _named(report, holder, [f"perceptron {pair.hidden} channel {unread}"])


@pytest.mark.parametrize("kind", KINDS)
def test_two_irs_that_hold_the_same_neurons_name_none(kind):
    report = _checked(_pair(kind))
    assert report.results["ir-tiling"].status == ESTABLISHED
    assert "unobserved_neurons_of_one_ir" not in report.counts and "without a path" not in report.summary()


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


def _host_reader(ir, node, column: int) -> None:
    ir.nodes.append(ComputeOp(id=max(int(n.id) for n in ir.nodes) + 1, name="host_reader", op_type="Identity",
                              input_sources=np.array([IRSource(node_id=int(node.id), index=column)], dtype=object),
                              params={}, input_shape=(1,), output_shape=(1,)))


def _compared(pair: Pair) -> Tuple[dict, List[Tuple[str, str]]]:
    """The two IRs' neurons compared alone: the unobserved ones by name, and the failures."""
    space, failed = KeySpace(), []
    held = compare_held(keyed(pair.tiled, space, "deployed"), keyed(pair.unbounded, space, "unbounded"),
                        lambda rule, where, detail: failed.append((rule, detail)))
    return {label: space.texts(codes) for label, codes in held.items()}, failed


@pytest.mark.parametrize("holder", ["deployed", "unbounded"])
def test_a_host_op_is_a_reader(holder):
    """A neuron that only a host op reads is held by both IRs or the check rejects it."""
    pair, unread, _read_channel = _unread_pair("value", holder)
    for ir in (pair.tiled, pair.unbounded):
        _host_reader(ir, *_home(ir, pair.hidden, unread))
    held, failed = _compared(pair)
    assert not held and len(failed) == 1 and "(host_reader)" in failed[0][1]
    assert failed[0][0] == ("extra_neuron" if holder == "deployed" else "missing_neuron")


# -- a chain: a neuron read only by a neuron that nothing reads ----------------------------------------------------------
@dataclass
class Chain:
    """``pair`` with the hidden neuron ``first``, read only by the neuron ``second`` of the reading perceptron, which
    nothing reads. ``holder`` alone holds the two; ``live``: a neuron of the second's tile that the network observes."""

    pair: Pair
    holder: str
    first: int
    second: int
    live: int

    @property
    def holding(self):
        return self.pair.tiled if self.holder == "deployed" else self.pair.unbounded

    @property
    def names(self) -> List[str]:
        column = _nodes(self.pair.tiled, self.pair.hidden)[0].perceptron_output_column
        stated = "" if column is None else f" column {column}"
        return [f"perceptron {self.pair.hidden}{stated} channel {self.first}",
                f"perceptron {self.pair.reader}{stated} channel {self.second}"]


def _chain_vehicle(kind: str) -> Pair:
    """Perceptrons 1, 2 and 3 in a chain on the cores, 3 the network's output."""
    if kind == "value":
        rng = np.random.default_rng(5)
        widths, layers, source = (6, 8, 8, 4), [], INPUT
        for k, (fan_in, width) in enumerate(zip(widths[:-1], widths[1:])):
            weights = rng.integers(1, 4, size=(width, fan_in)) * rng.choice((-1, 1), size=(width, fan_in))
            layers.append(Layer(f"l{k}", NEURAL, (source,), width, weights=tuple(map(tuple, weights.tolist())),
                                bias=(0,) * width))
            source = f"l{k}"
        instance = Instance(seed=0, semantics=VALUE, timesteps=1, hardware_bias=False,
                            network=Network(6, tuple(layers), (source,)), inputs=((1, 2, 3, 0, 1, 2),))
        mapped, law = P.mapper_graph(instance), ex.RUNS[VALUE].law
        constraints = TV.constraints(4)
        tiled = P.integer_ir(mapped, max_axons=64, max_neurons=4, allow_coalescing=False, hardware_bias=False, law=law)
        unbounded = P.integer_ir(P.mapper_graph(instance), max_axons=None, max_neurons=None, allow_coalescing=False,
                                 hardware_bias=False, law=law)
        order = [mapped.perceptron_of[f"l{k}"] for k in range(3)]

        def check():
            return check_deployment(TT._program_of(tiled, instance, constraints), ir_graph=tiled, unbounded_ir=unbounded,
                                    declaration=VALUE_DECLARATION)
        return Pair(tiled, unbounded, order[0], order[1], check)
    widths, cores = (8, 12, 10, 10, 6), V.cores(4)
    tiled, unbounded = V.integer_ir(V.chain(widths), max_neurons=4), V.integer_ir(V.chain(widths))

    def check():
        return check_deployment(V.pack(tiled, cores, splitting=False), ir_graph=tiled, unbounded_ir=unbounded,
                                declaration=V.declaration(cores, firing_granularity=kind))
    return Pair(tiled, unbounded, 1, 2, check)


def _chained(kind: str, holder: str = "deployed", *, dropped: bool = True) -> Chain:
    pair = _chain_vehicle(kind)
    last = replace(pair, hidden=pair.reader, reader=pair.reader + 1)
    first, second = _channels(pair)[0], _channels(last)[0]
    chain = Chain(pair, holder, first, second, second - 1)
    for ir in (pair.tiled, pair.unbounded):
        _off(ir, last, second)
        for reader in _nodes(ir, pair.reader):
            rows, start = _rows_reading(ir, reader, pair.hidden, first), reader.perceptron_output_slice[0]
            held = second - start if start <= second < reader.perceptron_output_slice[1] else None
            matrix = TT._matrix(reader)
            for r in rows:
                kept = 1.0 if held is None or not matrix[r, held] else matrix[r, held]
                matrix[r] = 0.0
                if held is None:
                    _turn_off(reader, r)
                else:
                    matrix[r, held] = kept
    if dropped:
        other = pair.unbounded if holder == "deployed" else pair.tiled
        node, _column = _home(other, pair.reader, second)
        for r in _rows_reading(other, node, pair.hidden, first):
            _turn_off(node, r)
        _drop(other, pair.reader, second)
        _drop(other, pair.hidden, first)
    return chain


def _turn_off(node, row: int) -> None:
    flat = _flat(node.input_sources)
    flat[row] = OFF
    node.input_sources = np.array(flat, dtype=object)
    TT._matrix(node)[row] = 0.0


@pytest.mark.parametrize("holder", ["deployed", "unbounded"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_chain_that_reaches_no_observed_value_may_stand_in_one_ir_only(kind, holder):
    chain = _chained(kind, holder)
    report = _checked(chain.pair)
    assert report.results["ir-tiling"].status == ESTABLISHED, [v.text() for v in report.results["ir-tiling"].violations]
    assert not report.violated("theorem1"), report.theorem1
    _named(report, holder, chain.names)


@pytest.mark.parametrize("kind", KINDS)
def test_a_chain_that_both_irs_hold_is_named_nowhere(kind):
    report = _checked(_chained(kind, dropped=False).pair)
    assert report.results["ir-tiling"].status == ESTABLISHED
    assert "unobserved_neurons_of_one_ir" not in report.counts


@pytest.mark.parametrize("kind", KINDS)
def test_the_first_neuron_of_a_chain_alone_may_stand_in_one_ir_only(kind):
    """Both IRs hold the chain's second neuron, so its fan-in differs by the first one, and nothing observes either."""
    chain = _chained(kind, dropped=False)
    _drop(chain.pair.unbounded, chain.pair.hidden, chain.first)
    report = _checked(chain.pair)
    assert report.results["ir-tiling"].status == ESTABLISHED, [v.text() for v in report.results["ir-tiling"].violations]
    _named(report, "deployed", chain.names[:1])


@pytest.mark.parametrize("holder,rule", [("deployed", "extra_neuron"), ("unbounded", "missing_neuron")])
@pytest.mark.parametrize("kind", KINDS)
def test_a_chain_with_one_reader_that_the_network_observes(kind, holder, rule):
    """A neuron beside the chain's second one reads the first too: the first is live, though its other reader is not."""
    chain = _chained(kind, holder)
    node, column = _home(chain.holding, chain.pair.reader, chain.live)
    for r in _rows_reading(chain.holding, node, chain.pair.hidden, chain.first):
        TT._matrix(node)[r, column] = 1.0
    texts = _rejected(_checked(chain.pair), rule, "fan_in")
    assert any(f"1 neuron(s)" in t and f"first {chain.names[0]}, read by node" in t for t in texts), texts


@pytest.mark.parametrize("holder,rule", [("deployed", "extra_neuron"), ("unbounded", "missing_neuron")])
@pytest.mark.parametrize("kind", KINDS)
def test_a_chain_whose_end_gains_a_reader(kind, holder, rule):
    """The last perceptron reads the chain's end in the IR that holds it: both of its neurons are live."""
    chain = _chained(kind, holder)
    _read(chain.holding, replace(chain.pair, hidden=chain.pair.reader, reader=chain.pair.reader + 1), chain.second, 1.0)
    texts = _rejected(_checked(chain.pair), rule, "fan_in")
    assert any("2 neuron(s)" in t and f"first {chain.names[0]}, read by node" in t for t in texts), texts


@pytest.mark.parametrize("kind", KINDS)
def test_a_chain_whose_end_becomes_a_network_output(kind):
    chain = _chained(kind)
    node, column = _home(chain.holding, chain.pair.reader, chain.second)
    flat = _flat(chain.holding.output_sources)
    chain.holding.output_sources = np.array(flat[:-1] + [IRSource(node_id=int(node.id), index=column)], dtype=object)
    texts = _rejected(_checked(chain.pair), "extra_neuron", "program_outputs")
    assert any("2 neuron(s)" in t for t in texts), texts


@pytest.mark.parametrize("both", [True, False], ids=["both_irs", "one_ir"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_chain_whose_end_a_host_op_reads(kind, both):
    chain = _chained(kind)
    for ir in (chain.pair.tiled, chain.pair.unbounded) if both else (chain.pair.tiled,):
        _host_reader(ir, *_home(ir, chain.pair.reader, chain.second))
    held, failed = _compared(chain.pair)
    assert not held and [rule for rule, _detail in failed] == ["extra_neuron"] and "2 neuron(s)" in failed[0][1]


@pytest.mark.parametrize("kind", KINDS)
def test_a_live_neuron_dropped_beside_a_chain(kind):
    chain = _chained(kind)
    _drop(chain.pair.tiled, chain.pair.hidden, chain.first - 1)
    texts = _rejected(_checked(chain.pair), "missing_neuron", "fan_in")
    assert any("1 neuron(s)" in t and f"channel {chain.first - 1}, read by node" in t for t in texts), texts


@pytest.mark.parametrize("kind", KINDS)
def test_a_live_neuron_dropped_with_its_only_shown_reader_unobserved(kind):
    """The tiled IR loses a live neuron and every read of it but the chain's: the unbounded IR still reads it."""
    chain = _chained(kind)
    pair, lost = chain.pair, chain.first - 1
    for node in _nodes(pair.tiled, pair.reader):
        only = np.arange(*node.perceptron_output_slice) == chain.second
        for r in _rows_reading(pair.tiled, node, pair.hidden, lost):
            if only.any():
                TT._matrix(node)[r] = np.where(only, 1.0, 0.0)
            else:
                _turn_off(node, r)
    _drop(pair.tiled, pair.hidden, lost)
    texts = _rejected(_checked(pair), "missing_neuron", "fan_in")
    assert any("of the unbounded IR" in t for t in texts), texts


# -- rows whose reader the weights do not show ---------------------------------------------------------------------------
def test_a_fused_operands_row_is_read_whatever_weight_it_holds():
    """A lane law reads its operand's row outside the crossbar: the chain's weight in that row hides no reader."""
    chain = _chained("value")
    tiled = chain.pair.tiled
    node, column = _home(tiled, chain.pair.reader, chain.live)
    row = _rows_reading(tiled, node, chain.pair.hidden, chain.first)[0]
    operand = np.full(node.readout_law.columns, -1)
    operand[column] = row
    assert _compared(chain.pair)[1] == []
    node.readout_law = LaneLaw.of(node.readout_law, operand_row=operand, operand_m=np.ones(len(operand)))
    held, failed = _compared(chain.pair)
    assert [rule for rule, _detail in failed] == ["extra_neuron"] and chain.names[0] in failed[0][1]
    assert held == {"deployed": chain.names[1:]}


def test_every_row_of_an_operand_bank_is_read_by_every_neuron_of_its_node():
    chain = _chained("value")
    tiled = chain.pair.tiled
    node, _column = _home(tiled, chain.pair.reader, chain.second)
    writer = next(n for n in tiled.get_neural_cores() if n.perceptron_index == chain.pair.reader + 1)
    node.weight_bank_id = 991
    tiled.dynamic_bank_bindings = {991: DynamicBankBinding(
        bank_id=991, source_node_id=int(writer.id), payload_shape=np.shape(node.core_matrix), transpose=False,
        batch_index=(), payload_bits=8)}
    _held, failed = _compared(chain.pair)
    assert [rule for rule, _detail in failed] == ["extra_neuron"] and chain.names[0] in failed[0][1]


def test_an_operand_payload_is_an_observed_value():
    chain = _chained("value")
    tiled = chain.pair.tiled
    node, _column = _home(tiled, chain.pair.reader, chain.second)
    tiled.dynamic_bank_bindings = {991: DynamicBankBinding(
        bank_id=991, source_node_id=int(node.id), payload_shape=(1, 1), transpose=False, batch_index=(),
        payload_bits=8)}
    held, failed = _compared(chain.pair)
    assert not held and "2 neuron(s)" in failed[0][1]


# -- random sparse networks, mapped as Soft Core Mapping maps them --------------------------------------------------------
def _sparse(seed: int) -> Instance:
    """Three layers and a skip edge with seven in ten weights zero; the last layer is the network's output."""
    rng = np.random.default_rng(seed)
    spec, widths, layers = (("a", (INPUT,)), ("b", ("a",)), ("c", ("b",)), ("d", ("c", "a"))), {INPUT: 6}, []
    for name, sources in spec:
        width, fan_in = 4 if name == "d" else 10, sum(widths[s] for s in sources)
        weights = rng.integers(1, 4, size=(width, fan_in)) * rng.choice((-1, 1), size=(width, fan_in)) * (
            rng.random((width, fan_in)) < 0.3)
        layers.append(Layer(name, NEURAL, sources, width, weights=tuple(map(tuple, weights.tolist())),
                            bias=(0,) * width, theta=2))
        widths[name] = width
    return Instance(seed=seed, semantics=STREAMED_LIF, timesteps=4, hardware_bias=False,
                    network=Network(6, tuple(layers), ("d",)), inputs=((1, 2, 3, 4, 0, 2),))


def _reaching(instance: Instance) -> set:
    """``(layer, channel)`` of every neuron with a path of nonzero weights to an output, read off the network alone."""
    layers, net = {layer.name: layer for layer in instance.network.layers}, instance.network
    seen, pending = set(), [(name, c) for name in net.outputs for c in range(layers[name].width)]
    while pending:
        name, channel = pending.pop()
        if name == INPUT or (name, channel) in seen:
            continue
        seen.add((name, channel))
        sources = [(s, c) for s in layers[name].sources for c in range(net.width_of(s))]
        pending.extend(source for source, w in zip(sources, layers[name].weights[channel]) if w)
    return seen


def _sparse_irs(instance: Instance):
    """The IR on cores of 8 rows, whose wide layers coalesce and keep their columns, and the IR at unbounded geometry."""
    with contextlib.redirect_stdout(io.StringIO()):
        mapped = [P.mapper_graph(instance) for _ in range(2)]
        irs = [P.integer_ir(m, max_axons=limit, max_neurons=limit, allow_coalescing=limit is not None,
                            hardware_bias=False, relay_cores=True) for m, limit in zip(mapped, (8, None))]
    return irs[0], irs[1], mapped[0].perceptron_of


def test_random_sparse_networks_are_accepted_and_lose_no_live_neuron():
    """Every network is accepted as mapped, some with a chain in the tiled IR alone; without one of its neurons the tiled
    IR is rejected exactly where the network's own weights lead from that neuron to an output."""
    declaration = CheckDeclaration(semantics="streamed_lif", window=4, pass_transfer="verbatim")
    chains = live = dead = 0
    for seed in range(12):
        instance = _sparse(seed)
        tiled, unbounded, perceptron_of = _sparse_irs(instance)
        reaching = _reaching(instance)

        def violations(ir) -> list:
            result = ConditionResult("ir-tiling", ESTABLISHED)
            check_ir_tiling(ir, unbounded, declaration=declaration, result=result)
            return [v.text() for v in result.violations]

        assert not violations(tiled), (seed, violations(tiled))
        named = _compared(Pair(tiled, unbounded, 0, 0, lambda: None))[0].get("deployed", [])
        chains += len({text.split(" channel")[0] for text in named if text.startswith("perceptron")}) > 1
        for layer in ("a", "b", "c"):
            for channel in range(10):
                if not any(channel in _held(n) and len(_held(n)) > 1 for n in _nodes(tiled, perceptron_of[layer])):
                    continue   # dropped already, or its tile's last neuron: a core without neurons is no program
                broken = copy.deepcopy(tiled)
                _drop(broken, perceptron_of[layer], channel)
                expected = (layer, channel) in reaching
                assert bool(violations(broken)) == expected, (seed, layer, channel, expected, violations(broken))
                live, dead = live + expected, dead + (not expected)
    assert chains >= 3 and live >= 100 and dead >= 30, (chains, live, dead)


def _held(node) -> set:
    start, end = node.perceptron_output_slice
    return set(range(start, end)) - {start + int(c) for c in np.flatnonzero(np.asarray(node.pruned_col_mask or []))}
