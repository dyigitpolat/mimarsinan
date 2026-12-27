"""The integer readout law (E282.L): one rounding rule, torch and int64 forms of one law."""

from __future__ import annotations

from typing import Any, Callable, Iterable, List, Tuple

import numpy as np
import torch

from mimarsinan.common.refusal import ToolchainRefusal

#: fp64 holds every integer of magnitude below this bound exactly; above it the fp64 executor is not exact.
FP64_EXACT_BOUND = 1 << 53


class IntegerLawRangeError(ToolchainRefusal, ValueError):
    """A law whose |z| bound reaches 2^53, where fp64 execution of the integer law stops being exact."""


class OffGridInputError(ToolchainRefusal, RuntimeError):
    """An input of a law-carrying core that does not lie on the core's declared input grid."""


def grid_codes(values: torch.Tensor, step: torch.Tensor, *, where: str,
               offset: "torch.Tensor | None" = None) -> torch.Tensor:
    """fp64 integer codes of ``values`` on the grid of ``step`` (an infinite step reads code 0), each
    value asserted on its grid within the rounding of ``values``' own dtype. A grid with an ``offset``
    reads ``(values + offset) / step`` (a value is ``code * step - offset``)."""
    if offset is None:
        quotient = values.to(torch.float64) / step.to(torch.float64)
        spread = 1.0
    else:
        shift = offset.to(torch.float64)
        quotient = (values.to(torch.float64) + shift) / step.to(torch.float64)
        spread = 1.0 + torch.nan_to_num(shift.abs() / step.to(torch.float64), posinf=0.0)
    codes = torch.round(quotient)
    tolerance = 8.0 * torch.finfo(values.dtype).eps * (codes.abs() + spread)
    if bool(((quotient - codes).abs() > tolerance).any()):
        worst = float((quotient - codes).abs().max())
        raise OffGridInputError(
            f"{where}: an input lies off its declared grid (worst distance {worst:.3e} codes); the integer "
            f"law needs every data axon on one grid"
        )
    return codes


def round_half_away(x: torch.Tensor) -> torch.Tensor:
    """Nearest integer, ties away from zero (E102); bit-equal to ``torch.round`` off ties."""
    whole = torch.trunc(x)
    tie = (x - whole).abs() == 0.5
    return torch.where(tie, whole + torch.sign(x), torch.round(x))


def rnd_shift(z: torch.Tensor, shift) -> torch.Tensor:
    """``rnd_s(z) = (z + 2^(s-1) - [z < 0]) >> s`` on integer-valued fp64 ``z`` (|z| < 2^53).

    Scaling by ``2^-s`` is exact, so this is ``round_half_away(z / 2^s)``: the one rounding rule.
    """
    exponent = torch.as_tensor(shift, device=z.device).to(torch.int64)
    return round_half_away(torch.ldexp(z, -exponent))


def rnd_shift_int64(z: np.ndarray, shift) -> np.ndarray:
    """The hardware shift form on int64: ``(z + 2^(s-1) - [z < 0]) >> s``, ``s = 0`` the identity."""
    z = np.asarray(z, dtype=np.int64)
    s = np.broadcast_to(np.asarray(shift, dtype=np.int64), z.shape)
    half = np.where(s > 0, np.left_shift(np.int64(1), np.maximum(s - 1, 0)), 0)
    negative = np.where(s > 0, (z < 0).astype(np.int64), 0)
    return np.right_shift(z + half - negative, s)


def adc(acc: torch.Tensor, adc_shift, adc_levels) -> torch.Tensor:
    """f_adc on the integer accumulator: ``2^t clamp(rnd_t(acc), -L, L)``; the identity at t = 0, L >= |acc|."""
    levels = torch.as_tensor(adc_levels, dtype=acc.dtype, device=acc.device)
    exponent = torch.as_tensor(adc_shift, device=acc.device).to(torch.int64)
    codes = torch.clamp(rnd_shift(acc, exponent), -levels, levels)
    return torch.ldexp(codes, exponent)


def adc_int64(acc: np.ndarray, adc_shift, adc_levels) -> np.ndarray:
    """f_adc, int64 form."""
    shift = np.asarray(adc_shift, dtype=np.int64)
    levels = np.asarray(adc_levels, dtype=np.int64)
    codes = np.clip(rnd_shift_int64(acc, shift), -levels, levels)
    return np.left_shift(codes, np.broadcast_to(shift, codes.shape))


def apply_law(
    acc: torch.Tensor, *, m0: Any, bias: Any, shift: Any, lo: Any, hi: Any, adc_shift: Any = 0,
    adc_levels: Any = None, operands: Iterable[Tuple[torch.Tensor, Any]] = (),
) -> torch.Tensor:
    """``y = clamp(rnd_s(M0 f_adc(acc) + sum_k M_k q_k + B), lo, hi)`` on integer-valued fp64 tensors."""
    def t(v):
        return torch.as_tensor(v, dtype=acc.dtype, device=acc.device)

    read = acc if adc_levels is None else adc(acc, adc_shift, adc_levels)
    z = read * t(m0) + t(bias)
    for q, multiplier in operands:
        z = z + q * t(multiplier)
    return torch.clamp(rnd_shift(z, shift), t(lo), t(hi))


def apply_law_int64(
    acc: np.ndarray, *, m0: Any, bias: Any, shift: Any, lo: Any, hi: Any, adc_shift: Any = 0,
    adc_levels: Any = None, operands: Iterable[Tuple[np.ndarray, Any]] = (),
) -> np.ndarray:
    """The same law in exact int64 arithmetic (the golden's form)."""
    def i(v):
        return np.asarray(v, dtype=np.int64)

    acc = i(acc)
    read = acc if adc_levels is None else adc_int64(acc, adc_shift, adc_levels)
    z = read * i(m0) + i(bias)
    for q, multiplier in operands:
        z = z + i(q) * i(multiplier)
    return np.clip(rnd_shift_int64(z, shift), i(lo), i(hi))


def instance_reduce(acc: torch.Tensor, m0, *, mode: str, dim: int) -> torch.Tensor:
    """Reduce instance accumulators before one law: sum, or max (min where M0 < 0, a monotone law)."""
    if mode == "sum":
        return acc.sum(dim)
    if mode != "max":
        raise ValueError(f"instance_reduce: mode must be 'sum' or 'max', got {mode!r}")
    positive = torch.as_tensor(m0, device=acc.device) > 0
    return torch.where(positive, acc.amax(dim), acc.amin(dim))


def affine_after_clamp_bounds(u: torch.Tensor, c: torch.Tensor, lo: float, hi: float):
    """Bounds folding ``u clamp(z, lo, hi) + c`` into ``clamp(u z + c, lo', hi')`` (BN after ReLU or ReLU6).

    ``u > 0`` keeps the order of the bounds and ``u < 0`` swaps them; the weights take ``u``.
    """
    first = torch.where(torch.isinf(torch.as_tensor(lo)), -torch.sign(u) * float("inf"), u * lo) + c
    second = torch.where(torch.isinf(torch.as_tensor(hi)), torch.sign(u) * float("inf"), u * hi) + c
    return torch.where(u > 0, first, second), torch.where(u > 0, second, first)


def grid_levels(bits: int) -> int:
    """Positive codes of the symmetric signed grid of ``bits``: ``2^(b-1) - 1``."""
    return (1 << (int(bits) - 1)) - 1


def shift_threshold(code: int, shift: int) -> int:
    """The smallest integer ``z`` with ``rnd_s(z) >= code`` (the half-away shift is monotone): ``e = code 2^s - h``
    where ``e >= 0``, else ``e + 1`` (a negative ``z`` takes its half away from zero), ``h = 2^(s-1)``; ``code`` at
    ``s = 0``. The shift is odd, so ``rnd_s(z) <= code`` iff ``z <= -shift_threshold(-code, s)``."""
    if shift == 0:
        return int(code)
    edge = (int(code) << shift) - (1 << (shift - 1))
    return edge if edge >= 0 else edge + 1


def clamp_reach(m0: int, bias: int, shift: int, lo: int, hi: int, term: Tuple[int, int] = (0, 0)) -> int:
    """[U-LNR] The law's reach to its clamp: the largest |acc| at which ``clamp(rnd_s(M0 acc + B + u), lo, hi)``
    (M0 > 0) is unsaturated for some fused operand term ``u`` in ``term = (u_min, u_max)`` (``(0, 0)``: none). Every
    larger acc reads ``hi`` and every acc below its negation reads ``lo``, whatever ``u``: the output falls with
    ``B + u``, so ``hi`` binds from the smallest acc reading it at ``u_min`` and ``lo`` up to the largest acc reading
    it at ``u_max`` (exact integer thresholds, :func:`shift_threshold`). [U-LNR targeted pass] Total over the
    multipliers the law solvers produce: M0 = 0 (a shift shared with a fused operand can round it to 0) reads no
    accumulator, so its reach is 0 and every step is exact; a negative M0 is refused by name."""
    if int(m0) < 0:
        raise IntegerLawRangeError(f"clamp_reach: the data multiplier M0 = {int(m0)} is negative; the law's reach to "
                                   "its clamp is read for M0 >= 0, the multipliers the law solvers produce")
    if int(m0) == 0:
        return 0
    acc_hi = -((int(bias) + int(term[0]) - shift_threshold(hi, shift)) // m0)  # the smallest acc that reads hi
    acc_lo = (-shift_threshold(-int(lo), shift) - int(bias) - int(term[1])) // m0  # the largest acc that reads lo
    return max(abs(acc_hi), abs(acc_lo))


def saturation_reach(m0: int, bias: int, shift: int, hi: int) -> int:
    """The largest |acc| whose law output ``clamp(rnd_s(M0 acc + B), -hi, hi)`` (M0 > 0) is not yet saturated:
    every larger acc reads ``hi`` and every smaller ``-acc`` reads ``-hi`` (:func:`clamp_reach` on the symmetric
    grid: ``rnd_s(z) >= hi`` iff ``z >= hi 2^s - h`` and ``rnd_s(z) <= -hi`` iff ``z <= -hi 2^s + h`` for
    ``hi >= 1``, with ``h = 2^(s-1)``, 0 at s = 0)."""
    return clamp_reach(m0, bias, shift, -hi, hi)


def accumulator_bounds(weights, input_levels: int) -> List[int]:
    """Per column, the exact bound of ``|sum_i W_ij q_i|`` over codes ``|q_i| <= input_levels``:
    ``sum_i |W_ij| input_levels`` on the integer weight codes of the data rows (q_min = -2^(b-1) included)."""
    magnitudes = np.abs(np.asarray(weights, dtype=np.float64))
    if magnitudes.ndim != 2 or not np.array_equal(magnitudes, np.round(magnitudes)):
        raise ValueError("accumulator_bounds: weights must be a matrix of integer codes")
    return [int(total) * int(input_levels) for total in magnitudes.sum(axis=0).tolist()]


def accumulator_width(acc_bound: int) -> int:
    """A: the signed bit width holding every accumulator of magnitude at most ``acc_bound``."""
    return int(acc_bound).bit_length() + 1


def law_magnitude_bound(acc_bound, m0, bias, adc_shift) -> int:
    """``max_j |M0_j| (acc_bound_j + 2^t_j) + |B_j|`` in exact integers over every column (each argument a
    scalar or one value per column): a bound of |z|."""
    columns = np.broadcast(*(np.asarray(v).reshape(-1) for v in (acc_bound, m0, bias, adc_shift)))
    return max(
        (abs(int(m)) * (int(a) + (1 << int(t))) + abs(int(b)) for a, m, b, t in columns),
        default=0,
    )


#: ``(codes, weight) -> accumulator``, on the device that holds its operands.
Product = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def integral_accumulator(codes: torch.Tensor, weight: torch.Tensor, product: Product, *, where: str) -> torch.Tensor:
    """``product(codes, weight)`` in fp64, every value an integer; else ``IntegerLawRangeError`` with
    ``non_integral_report``. Integer codes times integer weights sum exactly while every partial sum stays below 2^53,
    in any order and on any device, so a value off the integers comes from an operand that is not integral (or not
    finite), a partial sum past 2^53, or a product that the device computed wrongly. No value is rounded and no
    tolerance is admitted."""
    acc = product(codes, weight)
    if not bool(torch.equal(acc, torch.round(acc))):
        raise IntegerLawRangeError(f"{where}: the fp64 accumulator is not integral: "
                                   f"{non_integral_report(acc, codes, weight, product)}")
    return acc


def non_integral_report(acc: torch.Tensor, codes: torch.Tensor, weight: torch.Tensor, product: Product) -> str:
    """What identifies the cause of a non-integral ``acc``: its values, where it was computed, its magnitude against
    2^53, its operands, and the same product computed again on the same device and on the CPU."""
    size = acc[torch.isfinite(acc)].abs()
    largest = f"{float(size.max()):.17g}" if size.numel() else "none finite"
    return "; ".join((
        _integrality(acc),
        f"computed on {_device_text(acc.device)} as {acc.dtype}, shape {tuple(acc.shape)}",
        f"largest |accumulator| {largest}, largest sum of |products| {_reach(codes, weight, product)}, against 2^53 = "
        f"{FP64_EXACT_BOUND}",
        f"input codes {codes.dtype}: {_integrality(codes)}",
        f"weights {weight.dtype}: {_integrality(weight)}",
        f"again on the same device: {_again(acc, codes, weight, product)}",
        f"again on the CPU: {_again(acc, codes.cpu(), weight.cpu(), product)}",
    ))


def _integrality(values: torch.Tensor) -> str:
    finite = torch.isfinite(values)
    distance = (values - torch.round(values)).abs()[finite]
    off = int((distance != 0).sum())
    text = "every finite value integral" if off == 0 else (
        f"{off} of {values.numel()} values not integral, largest distance from an integer {float(distance.max()):.3e}")
    lost = int((~finite).sum())
    return f"{text}, {lost} of {values.numel()} not finite" if lost else text


def _device_text(device: torch.device) -> str:
    if device.type != "cuda":
        return str(device)
    card = torch.cuda.get_device_properties(device)
    return (f"{device} ({card.name}, PCI bus {card.pci_bus_id:02x}, CUDA {torch.version.cuda}, "
            f"{torch.cuda.device_count()} device(s) visible)")


def _reach(codes: torch.Tensor, weight: torch.Tensor, product: Product) -> str:
    """The largest sum of absolute products, which bounds every partial sum; computed on the CPU."""
    try:
        return f"{float(product(codes.cpu().abs(), weight.cpu().abs()).max()):.17g}"
    except RuntimeError as exc:
        return f"not computed ({str(exc)[:120]})"


def _again(first: torch.Tensor, codes: torch.Tensor, weight: torch.Tensor, product: Product) -> str:
    try:
        acc = product(codes, weight)
    except RuntimeError as exc:
        return f"not computed ({str(exc)[:120]})"
    differ = int((acc.cpu() != first.cpu()).sum())
    return f"{_integrality(acc)}, {differ} of {acc.numel()} values differ from the refused ones"
