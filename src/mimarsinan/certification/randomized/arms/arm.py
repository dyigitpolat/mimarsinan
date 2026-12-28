"""One X3a arm: what it targets, what it changes, and its instances' scaling."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterator, Mapping, Optional, Tuple
from mimarsinan.certification.randomized.instance import (
    IN_SCOPE_SEMANTICS, INPUT, NEURAL,
    VALUE, Instance,
)
from mimarsinan.chip_simulation.membrane_leak import NO_LEAK
from mimarsinan.mapping.ir.deployment_dtype import VALUE_ARITHMETIC, dtype_name
from mimarsinan.models.spiking.hybrid import lif_step
from mimarsinan.pipelining.core.gates import static_program_gate


@dataclass(frozen=True)
class Arm:
    """One arm. ``off_field`` names the single thing an off arm changes; the rest targets the generator.

    ``semantics`` restricts the instances to those the hypothesis speaks about; ``motifs`` and
    ``declaration`` force the structure that exercises it (targeted motifs, never a different field);
    ``transfer`` overrides the run's pass-boundary discipline; ``scale`` multiplies every weight, bias
    and threshold (the same function in exact arithmetic); ``switch`` disables one toolchain guard;
    ``setting`` is a harness setting the paired control keeps (outside the toolchain as shipped);
    ``phase_dither`` declares the phase-dithered Uniform encode on both programs (a function-bearing axis the
    paired control keeps); ``stream`` keys the arm's own generator stream, so strata over one seed range draw
    disjoint networks; ``timesteps`` replaces the generator's window range (a targeted stratum);
    ``encoding_placement`` places the input encoder on the host or on chip (``mark_encoding_layers``);
    ``leak`` declares a membrane leak of that form on both programs, its amount drawn per instance, and compares the
    identity program with the step-by-step network too (``stepwise``);
    ``relay_cores`` maps both programs of a per-cycle cascade with the depth-balancing relay cores Soft Core Mapping
    inserts (True), or without them and with the executor's refusal of unequal delays off (False: every pass of a skip
    edge then needs its pins and delivery delays); None maps without relays under the refusal, as the screen does."""

    id: str
    hypothesis: str
    off_field: str
    semantics: Tuple[str, ...] = IN_SCOPE_SEMANTICS
    motifs: Tuple[str, ...] = ()
    declaration: Mapping[str, Any] = field(default_factory=dict)
    transfer: Optional[str] = None
    scale: int = 1
    value_scale: int = 1
    value_dtype: str = dtype_name(VALUE_ARITHMETIC.core_dtype)  # [U-DAR] the record's; an arm may declare another
    encoder: str = "Uniform"
    phase_dither: bool = False
    setting: Optional[Callable[[], contextlib.AbstractContextManager]] = None
    switch: Optional[Callable[[], contextlib.AbstractContextManager]] = None
    exercisable: bool = True
    mechanism: str = ""
    stream: str = ""
    timesteps: Optional[Tuple[int, int]] = None
    encoding_placement: str = "subsume"
    leak: str = NO_LEAK
    relay_cores: Optional[bool] = None

    @property
    def harness_setting(self) -> bool:
        """Whether the arm runs under a harness setting (a replaced toolchain function), not as shipped."""
        return self.setting is not None

    @property
    def changes_a_field(self) -> bool:
        """Whether the arm switches something off itself (else the base toolchain violates the hypothesis)."""
        return self.control() != self

    @contextlib.contextmanager
    def engaged(self) -> Iterator[None]:
        """The arm's setting (kept by its control) and, inside it, its switch (the one field off). An arm that changes
        a field runs with violated plans recorded (``violated_plans_recorded``), its control under the rejection."""
        with contextlib.ExitStack() as stack:
            if self.changes_a_field:
                stack.enter_context(violated_plans_recorded())
            for factory in (self.setting, self.switch):
                if factory is not None:
                    stack.enter_context(factory())
            yield

    def mapped(self) -> contextlib.AbstractContextManager:
        """What both programs of an instance are mapped and run under, the reference included."""
        if self.relay_cores is not False:
            return contextlib.nullcontext()
        return _patched(lif_step, "require_cycle_windows", lambda *_args, **_kwargs: None)

    def control(self) -> "Arm":
        """The paired control: the same targeting with the one field left at its hypothesis-on value."""
        return replace(self, transfer=None, scale=1, value_scale=1, value_dtype=dtype_name(VALUE_ARITHMETIC.core_dtype),
                       switch=None, encoder="Uniform")


@contextlib.contextmanager
def _patched(owner: Any, name: str, value: Any) -> Iterator[None]:
    saved = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, saved)


def violated_plans_recorded() -> contextlib.AbstractContextManager:
    """Hard Core Mapping's rejection of a plan that violates Theorem 1 off (``static_program_gate``): the harness breaks
    a condition on purpose and measures what follows, so a pipeline run inside it keeps the violation in its report
    and goes on. A replaced function of the test harness, never a declaration a deployment can make."""
    return _patched(static_program_gate, "violated_plan_refusal", lambda _report: None)


def scaled(instance: Instance, arm: Arm) -> Instance:
    """``instance`` with its magnitudes raised past the exact range (the H8 off arm), else unchanged.

    A spiking layer's weights, bias and threshold scale together (the same integer function in exact
    arithmetic); under the value semantics the layers reading the input scale their weights and bias.
    """
    factor = arm.value_scale if instance.semantics == VALUE else arm.scale
    if factor == 1:
        return instance
    layers = tuple(
        replace(layer, weights=tuple(tuple(w * factor for w in row) for row in layer.weights),
                bias=tuple(b * factor for b in layer.bias),
                theta=layer.theta if instance.semantics == VALUE else layer.theta * factor)
        if layer.kind == NEURAL and (instance.semantics != VALUE or INPUT in layer.sources) else layer
        for layer in instance.network.layers)
    return replace(instance, network=replace(instance.network, layers=layers))
