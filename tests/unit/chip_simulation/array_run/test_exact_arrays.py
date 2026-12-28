"""On ideal arrays the batched executor equals the deployed value executor bit for bit, on every form of plan."""

from __future__ import annotations

import pytest
import torch

from mimarsinan.chip_simulation.array_run import ArrayExecutor

from . import programs as P
from unit.mapping.pipelined_multiplexing import vehicles as V


@pytest.fixture(scope="module")
def network():
    return P.network()


@pytest.mark.parametrize("name", sorted(P.PLANS))
def test_every_plan_equals_the_value_executor(network, name):
    mapping, x = P.plan(network, name), P.inputs(network)
    assert torch.equal(P.outputs(mapping, x), V.value(mapping, x))


def test_the_identity_program_and_any_chunk_give_the_same_outputs(network):
    x = P.inputs(network, 7)
    want = V.value(network.identity().hybrid_mapping, x)
    executor = ArrayExecutor(P.plan(network, "one copy, pipelined"), device="cpu")
    assert torch.equal(executor.run(x), want)
    assert torch.equal(executor.run(x, batch=3, chunk=2), want)
