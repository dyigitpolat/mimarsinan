"""The view's row codes read a core's axon sources as columns; they are the codes its source spans give, span by span,
on every vehicle, a source no slice or placement names included."""

from __future__ import annotations

import copy

import numpy as np

from mimarsinan.certification.program_check.view import (
    K_BAD, K_CORE, K_INPUT, K_ON, OFF, ON, build_view, code,
)
from mimarsinan.code_generation.cpp_chip_model import SpikeSource
from mimarsinan.mapping.support.spike_source_spans import compress_spike_sources

from unit.certification.program_check import programs as P
from unit.certification.program_check import unit_vehicles as U

FOREIGN = -6


def _by_spans(unit, cv):
    """One source at a time: the slice or the placement that holds it, else a code only this program has."""
    codes = np.full(cv.used_axons, OFF, dtype=np.int64)
    kinds, aux = np.zeros(cv.used_axons, dtype=np.int8), np.full(cv.used_axons, -1, dtype=np.int64)
    for span in compress_spike_sources(list(cv.core.axon_sources[:cv.used_axons])):
        for k in range(int(span.length)):
            row, index = int(span.dst_start) + k, int(span.src_start) + k
            if span.kind == "off":
                continue
            if span.kind == "on":
                codes[row], kinds[row] = ON, K_ON
                continue
            codes[row], kinds[row] = code(FOREIGN, index), K_BAD
            if span.kind == "input":
                for s, (node, offset, size) in enumerate(unit.slices):
                    if offset <= index < offset + size:
                        codes[row], kinds[row], aux[row] = code(node, index - offset), K_INPUT, s
                continue
            if 0 <= int(span.src_core) < len(unit.cores):
                aux[row] = int(span.src_core)
                source = unit.cores[int(span.src_core)]
                if index < source.used_neurons and source.node_of[index] >= 0:
                    codes[row], kinds[row] = code(source.node_of[index], source.col_of[index]), K_CORE
    return codes, kinds, aux


def _equal(program) -> int:
    compared = 0
    for unit in build_view(program, foreign=FOREIGN).units:
        for cv in unit.cores:
            codes, kinds, aux = _by_spans(unit, cv)
            assert np.array_equal(cv.codes, codes) and np.array_equal(cv.kinds, kinds) and np.array_equal(cv.aux, aux)
            compared += len(codes)
    return compared


def test_the_columns_give_the_codes_of_the_spans():
    built = [P.streamed_multipass()[0], P.windowed_multipass()[0], P.coalesced()[0], P.value_program()[0],
             U.lanes()[0], U.operand()[0], U.multiplexed()[0]]
    built += [P.identity_of(P.streamed_multipass()[1])]
    assert all(_equal(program) for program in built)


def test_sources_no_program_element_names():
    program = copy.deepcopy(P.streamed_multipass()[0])
    core = next(c for s in P.neural(program) for c in s.hard_core_mapping.cores)
    for row, source in enumerate((SpikeSource(-2, 10 ** 6, is_input=True), SpikeSource(10 ** 4, 0),
                                  SpikeSource(0, 10 ** 5))):
        core.axon_sources[row] = source
    assert _equal(program)
    held = build_view(program, foreign=FOREIGN).units[0].cores[0]
    assert (held.kinds[:3] == K_BAD).all()
