"""The host rounds a segment input a half away from zero in 64 bits, the training walk a half to even in 32 bits: the
counts differ on a half count and nowhere else, the walk's census counts such values, and the parity report names them."""

from __future__ import annotations

import numpy as np
import torch

from mimarsinan.chip_simulation.recording.host_rounding import note_rounding, rounding_census, rounds_apart
from mimarsinan.chip_simulation.recording.spike_modes import comb_spike_count
from mimarsinan.chip_simulation.soma_law import DEFAULT_SOMA_LAW
from mimarsinan.models.nn.activations.autograd import RoundedStaircaseFunction
from mimarsinan.pipelining.core.nf_scm_parity import assert_torch_vs_deployed_sim_parity_or_raise
from mimarsinan.models.spiking.hybrid.stage_io import HybridStageIOMixin
from mimarsinan.spiking.segment_forward import LifSegmentPolicy, SegmentForwardDriver
from unit.models.test_hybrid_sync_counts import _flow
from unit.spiking import test_lif_host_boundary_value_domain as boundary

T = 8


def _half_counts() -> torch.Tensor:
    """Rates of exact half counts: 0.5, 1.5, ... of T, each exact in 32 bits."""
    return (torch.arange(T, dtype=torch.float32) + 0.5) / T


def test_the_counts_differ_on_half_counts_above_an_even_number_and_nowhere_else():
    half = _half_counts()
    trained = (RoundedStaircaseFunction.apply(half, T) * T).long()
    assert (comb_spike_count(half, T) - trained).tolist() == [1, 0] * (T // 2)
    assert rounds_apart(half, T).tolist() == [True, False] * (T // 2)
    generator = torch.Generator().manual_seed(0)
    rates = torch.rand(20000, generator=generator)
    distance = (rates.double() * T % 1 - 0.5).abs()
    assert not rounds_apart(rates[distance > 1e-6], T).any()


def test_a_value_beside_a_half_count_is_a_half_count_in_32_bits():
    """The recorded case: a rate whose 64-bit product with T = 15 is 2.5000000745, 2.5 in 32 bits."""
    rate = torch.tensor([np.float32(2.5 / 15)])
    assert float(rate.double() * 15) > 2.5 and float(rate * 15) == 2.5
    assert int(comb_spike_count(rate, 15)) == 3 and int(torch.round(rate * 15)) == 2 and bool(rounds_apart(rate, 15))


def test_the_walks_census_counts_the_values_the_host_rounds_to_another_count(monkeypatch):
    """A host op between two segments that adds half a count, as the mean of two counts does: the training walk and the
    deployed host read the same values, each rounds them by its own rule, and the census states how many counts differ."""
    monkeypatch.setattr(boundary._HostRelay, "forward", lambda self, x: x + 0.5 / T)
    repr_, hybrid, _p1, _p2, host = boundary._tiny_host_boundary_model(T, 1.0, 1.0)
    x = 1.5 * torch.rand(16, 8, generator=torch.Generator().manual_seed(7))
    read, encoded = [], []
    host.module.register_forward_hook(lambda _m, _i, out: read.append(out.detach().clone()))
    encode = HybridStageIOMixin._encode_segment_input

    def spy(self, stage, rates, spikes, **kwargs):
        train = encode(self, stage, rates, spikes, **kwargs)
        encoded.append((rates.detach().clone(), train.sum(dim=0).long()))
        return train

    monkeypatch.setattr(HybridStageIOMixin, "_encode_segment_input", spy)
    driver = SegmentForwardDriver(repr_, T, LifSegmentPolicy(synchronized=True, soma_law=DEFAULT_SOMA_LAW))
    with torch.no_grad():
        with rounding_census() as census:
            driver(x)
        trained = torch.round(read[0].clamp(0.0, 1.0) * T).long()
        _flow(hybrid, synchronized=True)(x)
        driver(x)
    (rates, deployed) = encoded[-1]
    assert torch.equal(rates.float(), read[0].clamp(0.0, 1.0)), "one value on both sides"
    assert torch.equal(deployed, comb_spike_count(rates, T)), "the host keeps its rule"
    apart = int((deployed != trained).sum())
    assert (census.values, census.apart) == (deployed.numel(), apart) and 0 < apart < deployed.numel()


def test_the_parity_report_names_the_values_and_the_rounding_stays_the_hosts(capsys):
    class _Walk(torch.nn.Module):
        """A torch reference that rounds its rates as the training walk does."""

        def forward(self, rates):
            note_rounding(rates, T)
            return RoundedStaircaseFunction.apply(rates, T)

    class _Host(torch.nn.Module):
        def forward(self, rates):
            return comb_spike_count(rates, T).float() / T

    half = _half_counts()
    rates = torch.stack([half, half.flip(0)])
    assert_torch_vs_deployed_sim_parity_or_raise(_Walk(), _Host(), rates, min_agreement=0.0)
    line = next(row for row in capsys.readouterr().out.splitlines() if "host rounding" in row)
    assert line.startswith(f"[parity] host rounding: {T} of {2 * T} values")
    assert "a half away from zero" in line and "a half to even" in line
