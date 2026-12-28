"""The leaking fire policies of a generated nevresim program."""

from __future__ import annotations

import subprocess

import pytest

from mimarsinan.chip_simulation.membrane_leak import SHIFT_LEAK, STEP_LEAK, MembraneLeak
from mimarsinan.chip_simulation.nevresim_policy_types import (
    NevresimPolicyTypeError, WHOLE_VECTOR_INTEGRATE, nevresim_integration_policy, nevresim_lif_fire_policy)
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.code_generation.generate_main import generate_main_function, get_config
from mimarsinan.code_generation.membrane_leak_cpp import leak_policies
from mimarsinan.common.build_utils import find_cpp20_compiler
from mimarsinan.common.env import nevresim_root
from spiking_points import point_of_mode

SHIFT, STEP = MembraneLeak(SHIFT_LEAK, 2), MembraneLeak(STEP_LEAK, 3)


def _main(tmp_path, law):
    config = get_config("Uniform", "Default", "int", point=point_of_mode("lif", soma_law=law))
    generate_main_function(str(tmp_path), 1, 2, 4, 1, simulation_config=config, verbose=False)
    return (tmp_path / "main" / "main.cpp").read_text()


def test_a_program_without_a_leak_is_unchanged_and_one_with_it_names_the_policy(tmp_path):
    plain = _main(tmp_path, SomaLaw.resolve({}))
    leaking = _main(tmp_path, SomaLaw.resolve({"membrane_leak": SHIFT_LEAK, "membrane_leak_amount": 2}))
    fire = nevresim_lif_fire_policy("Default", "<=")
    assert "Leak" not in plain and leak_policies(None) == ""
    assert leaking == leak_policies(SHIFT) + plain.replace(fire, f"LeakAfterFire<{fire}, ShiftLeak<2>>")


def test_the_policy_strings():
    assert nevresim_lif_fire_policy("Novena", "<", STEP) == (
        "LeakAfterFire<LIFirePolicy<ZeroReset, StrictCompare>, StepLeak<3>>")
    law = SomaLaw.resolve({"membrane_leak": STEP_LEAK, "membrane_leak_amount": 3})
    assert nevresim_integration_policy(law) == WHOLE_VECTOR_INTEGRATE
    with pytest.raises(NevresimPolicyTypeError, match="membrane_leak"):
        nevresim_integration_policy(SomaLaw.resolve({
            "firing_granularity": "per_event", "membrane_bits": 8, "membrane_leak": STEP_LEAK,
            "membrane_leak_amount": 3}))


def test_the_policies_are_the_integer_law_after_the_reset(tmp_path):
    compiler, _family = find_cpp20_compiler()
    if compiler is None:
        pytest.skip("no C++20 compiler")
    law = lambda u: (u - (u >> 2), max(u - 3, 0) if u > 0 else min(u + 3, 0))  # noqa: E731
    rows = []
    for u in range(-20, 21):
        spike = u >= 5
        shifted, stepped = law(u - 5 * spike)
        rows += [f"static_assert(run<ShiftLeak<2>>({u}) == {shifted});",
                 f"static_assert(run<StepLeak<3>>({u}) == {stepped});"]
    source = tmp_path / "leak.cpp"
    source.write_text(leak_policies(SHIFT) + """
#include "simulator/compute_policy/fire_policy/lif_fire_policy.hpp"
#include "simulator/compute_policy/compare_policy/inclusive_compare.hpp"
#include "simulator/compute_policy/reset_policy/subtractive_reset.hpp"
using namespace nevresim;
template <typename Leak> constexpr int run(int membrane)
{
    LeakAfterFire<LIFirePolicy<SubtractiveReset, InclusiveCompare>, Leak>::fire(5, membrane);
    return membrane;
}
""" + "\n".join(rows) + "\nint main() {}\n")
    subprocess.run([compiler, "-std=c++20", "-fsyntax-only", "-I", f"{nevresim_root()}/include", str(source)],
                   check=True, capture_output=True, text=True)
