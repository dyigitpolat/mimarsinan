"""The array executor on a GPU gives the outputs of the CPU bit for bit: the same errors for the same keys, exact sums."""

from __future__ import annotations

import pytest
import torch

from mimarsinan.chip_simulation.array_run import ArrayExecutor
from mimarsinan.mapping.platform.cell_error import declared_cell_error
from unit.chip_simulation.array_run import programs as P

LAW = declared_cell_error({"cell_error": {"description": "neurram", "curve": "one_day"}})

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device is visible")


@pytest.mark.parametrize("draws", ["write", "kernel"])
def test_a_gpu_and_the_cpu_give_one_output(draws):
    network = P.network()
    plan, x = P.plan(network, "one copy, pipelined"), P.inputs(network, 4)
    ideal = ArrayExecutor(plan, device="cuda").run(x).cpu()
    noisy = [ArrayExecutor(plan, device=device, error=LAW, draws=draws).run(x, deployment=3, batch=2).cpu()
             for device in ("cpu", "cuda")]
    assert torch.equal(ideal, P.outputs(plan, x))
    assert torch.equal(*noisy) and not torch.equal(noisy[0], ideal)
