"""The worker's equality gate catches a rewrite that differs from the original, also one that bakes weights in."""

from __future__ import annotations

from collections import OrderedDict

import pytest
import torch
import torch.nn as nn

pytest.importorskip("timm", reason="timm is not installed: the repair layer builds timm targets (an undeclared dependency)")

import mimarsinan.certification.repair.reference as worker_reference  # noqa: E402
import mimarsinan.certification.repair.worker as worker  # noqa: E402


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(4, 3)

    def forward(self, x):
        return OrderedDict(out=torch.relu(self.fc(x)))


def reference_of(model):
    inputs = {k: torch.randn(6 if k != "batch one" else 1, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(i))
              for i, k in enumerate(worker_reference.INPUT_SETS)}
    model = model.double().eval()
    second = worker_reference.second_weight_draw(Net().double().eval())
    second.load_state_dict(model.state_dict())
    second = worker_reference.second_weight_draw(second)
    with torch.no_grad():
        want = {k: worker_reference.select_output(model(x)) for k, x in inputs.items()}
        want_second = worker_reference.select_output(second(inputs["seeded"]))
    return {"inputs": inputs, "want": want, "want_second": want_second, "second": second}


def test_select_output_reads_a_mapping_tuple_or_tensor():
    t = torch.ones(2)
    assert worker_reference.select_output(OrderedDict(a=t, b=2 * t)) is t
    assert worker_reference.select_output((t, 2 * t)) is t
    assert worker_reference.select_output(t) is t


def test_equal_rewrite_passes_and_a_changed_one_fails():
    torch.manual_seed(0)
    model = Net().double().eval()
    ref = reference_of(model)

    class Same(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m(x)["out"]

    verdict = worker.Verdict()
    assert worker.equality_gate(verdict, "equal", Same(model), ref, 1e-13)

    class Off(Same):
        def forward(self, x):
            return self.m(x)["out"] * (1 + 1e-9)

    verdict = worker.Verdict()
    assert not worker.equality_gate(verdict, "equal", Off(model), ref, 1e-13)
    assert "FAILED" in verdict.gates[-1]["words"]


def test_a_rewrite_that_bakes_weights_in_fails_at_the_second_draw():
    torch.manual_seed(0)
    model = Net().double().eval()
    ref = reference_of(model)
    frozen_w, frozen_b = model.fc.weight.detach().clone(), model.fc.bias.detach().clone()

    def rewrite(m):
        class Baked(nn.Module):
            def forward(self, x):
                return torch.relu(x @ frozen_w.t() + frozen_b)
        return Baked()

    assert worker.equality_gate(worker.Verdict(), "first", rewrite(model), ref, 1e-13)
    second = rewrite(ref["second"])
    assert not worker.equality_gate(worker.Verdict(), "second", second, ref, 1e-13, sets=("seeded",),
                                    want_second=True)


def test_library_fingerprint_sees_a_patch():
    before = worker_reference.library_fingerprint()
    original = torch.nn.functional.relu
    try:
        torch.nn.functional.relu = lambda x, inplace=False: x
        assert "F.relu" in worker_reference.changed_callables(before, worker_reference.library_fingerprint())
    finally:
        torch.nn.functional.relu = original
    assert not worker_reference.changed_callables(before, worker_reference.library_fingerprint())


def test_the_chip_gate_is_not_implemented_and_refuses_before_any_candidate_runs(monkeypatch):
    from types import SimpleNamespace

    from mimarsinan.certification.repair import chip_gate

    with pytest.raises(chip_gate.ChipGateNotImplementedError, match="not implemented"):
        chip_gate.chip_verdict(Net(), SimpleNamespace(input_shape=(4,)), {"cores": []})

    def no_reference(*_args, **_kwargs):
        raise AssertionError("the reference is built only after the chip gate is admitted")

    monkeypatch.setattr(worker, "trusted_reference", no_reference)
    with pytest.raises(chip_gate.ChipGateNotImplementedError, match="not implemented"):
        worker.run_gates(SimpleNamespace(id="t", input_shape=(4,)), None, host_share_cap=0.55, chip={"cores": []})
