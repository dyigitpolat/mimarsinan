"""The fp64 integer accumulator: a value that is not an integer is refused, and the refusal states what tells the cause
apart (an operand, a sum past 2^53, or a product the device computed wrongly). Nothing is rounded."""

from __future__ import annotations

import contextlib
import io

import pytest
import torch
import torch.nn.functional as F

from mimarsinan.chip_simulation.value_run.value_law import PreparedLaw, run_core_law
from mimarsinan.models.nn.activations.integer_law import FP64_EXACT_BOUND, IntegerLawRangeError, integral_accumulator


def _operands():
    codes = torch.tensor([[3.0, -2.0], [1.0, 5.0]], dtype=torch.float64)
    weight = torch.tensor([[7.0, 1.0, 0.0], [-4.0, 2.0, 6.0]], dtype=torch.float64)
    return codes, weight


class _WrongOnce:
    """A product whose first evaluation is wrong in one value, as a device that computed it wrongly."""

    def __init__(self, error: float) -> None:
        self.error, self.calls = error, 0

    def __call__(self, x, w):
        out, self.calls = x @ w, self.calls + 1
        if self.calls == 1:
            out[1, 2] += self.error
        return out


def test_an_integral_accumulator_is_the_product_itself():
    codes, weight = _operands()
    calls = []

    def product(x, w):
        calls.append(x @ w)
        return calls[-1]

    assert integral_accumulator(codes, weight, product, where="core 0") is calls[0]
    assert len(calls) == 1


@pytest.mark.parametrize("error", [0.25, 2.0 ** -40])
def test_a_product_computed_wrongly_is_told_from_its_operands(error):
    codes, weight = _operands()
    with pytest.raises(IntegerLawRangeError) as refusal:
        integral_accumulator(codes, weight, _WrongOnce(error), where="Conv2DPerceptronMapper 'features_3'")
    text = str(refusal.value)
    assert text.startswith("Conv2DPerceptronMapper 'features_3': the fp64 accumulator is not integral: 1 of 6 values")
    assert f"largest distance from an integer {error:.3e}" in text
    assert "computed on cpu as torch.float64, shape (2, 3)" in text
    # the largest |accumulator| and the largest sum of |products| (3*7 + 2*4; 1*0 + 5*6) against 2^53
    assert f"largest |accumulator| {30 + error:.17g}, largest sum of |products| 30, against 2^53 = {FP64_EXACT_BOUND}" in text
    assert "input codes torch.float64: every finite value integral;" in text
    assert "weights torch.float64: every finite value integral;" in text
    assert text.count("every finite value integral, 1 of 6 values differ from the refused ones") == 2


def test_a_weight_off_the_integers_and_a_code_that_is_not_finite_are_named():
    codes, weight = _operands()
    with pytest.raises(IntegerLawRangeError, match=r"weights torch.float64: 1 of 6 values not integral"):
        integral_accumulator(codes, weight + torch.tensor([[0.5, 0, 0], [0, 0, 0]]), torch.matmul, where="core 0")
    codes[0, 0] = float("nan")
    with pytest.raises(IntegerLawRangeError, match=r"input codes torch.float64: every finite value integral, 1 of 4 not finite"):
        integral_accumulator(codes, weight, torch.matmul, where="core 0")


def test_a_product_that_cannot_be_computed_again_leaves_the_refusal():
    codes, weight = _operands()
    first = _WrongOnce(0.5)

    def once(x, w):
        if first.calls:
            raise RuntimeError("out of memory")
        return first(x, w)

    with pytest.raises(IntegerLawRangeError, match=r"again on the CPU: not computed \(out of memory\)"):
        integral_accumulator(codes, weight, once, where="core 0")


def test_a_packed_core_refuses_through_it():
    codes, weight = _operands()
    law = PreparedLaw(name="hard core 4", row_steps=torch.ones(2, dtype=torch.float64), weight=weight + 0.5, columns={})
    with pytest.raises(IntegerLawRangeError, match=r"^hard core 4: the fp64 accumulator is not integral: .*weights"):
        run_core_law(codes, law)


def test_a_stamped_convolution_names_its_layer(monkeypatch):
    """The accumulator of a mapped network's readout law, its convolution wrong in one value of one evaluation: the
    refusal names the layer and says that the operands are integral and that the product computed again is not wrong."""
    from unit.chip_simulation.value_run.integer_programs import build_integer_program, integer_inputs, lenet5

    with contextlib.redirect_stdout(io.StringIO()):
        program = build_integer_program(lenet5(), (1, 28, 28), num_classes=10)
    model, x = program.model.eval(), integer_inputs(program, 2)
    x = x.to(next(model.parameters()).dtype)
    with torch.no_grad():
        want = model(x)
    conv2d, exact_calls = F.conv2d, []

    def wrong_once(x, w, *args, **kwargs):
        out = conv2d(x, w, *args, **kwargs)
        if x.dtype == torch.float64:
            exact_calls.append(1)
            if len(exact_calls) == 2:  # the second convolution's accumulator
                out[0, 0, 0, 0] += 0.25
        return out

    monkeypatch.setattr(F, "conv2d", wrong_once)
    with pytest.raises(Exception) as raised, torch.no_grad():
        model(x)
    monkeypatch.undo()
    cause: BaseException = raised.value
    while cause.__cause__ is not None:
        cause = cause.__cause__
    assert isinstance(cause, IntegerLawRangeError)
    text = str(cause)
    convolutions = [m for m in model.modules() if type(m).__name__ == "Conv2DPerceptronMapper"]
    assert text.startswith(f"Conv2DPerceptronMapper {convolutions[1].name!r}: the fp64 accumulator is not integral: 1 of ")
    assert "largest distance from an integer 2.500e-01" in text
    assert "again on the same device: every finite value integral, 1 of " in text
    assert "again on the CPU: every finite value integral, 1 of " in text
    with torch.no_grad():
        assert torch.equal(model(x), want)
