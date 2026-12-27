"""The membrane leak in a generated nevresim program: fire policies in ``main.cpp`` that leak after the reset."""

from __future__ import annotations

from typing import Optional

from mimarsinan.chip_simulation.membrane_leak import MembraneLeak

_LEAK_POLICIES = """
#include "common/types.hpp"

#include <type_traits>

namespace nevresim
{

template <int Places>
struct ShiftLeak
{
    static constexpr void apply(auto& membrane_potential)
    {
        static_assert(std::is_integral_v<std::remove_cvref_t<decltype(membrane_potential)>>);
        membrane_potential -= membrane_potential >> Places;
    }
};

template <int Step>
struct StepLeak
{
    static constexpr void apply(auto& membrane_potential)
    {
        static_assert(std::is_integral_v<std::remove_cvref_t<decltype(membrane_potential)>>);
        if (membrane_potential > Step) membrane_potential -= Step;
        else if (membrane_potential < -Step) membrane_potential += Step;
        else membrane_potential = 0;
    }
};

template <typename FirePolicy, typename Leak>
struct LeakAfterFire : FirePolicy
{
    static constexpr spike_t fire(const auto& threshold, auto& membrane_potential)
    {
        const spike_t spike = FirePolicy::fire(threshold, membrane_potential);
        Leak::apply(membrane_potential);
        return spike;
    }
};

} // namespace nevresim
"""


def leak_policies(leak: Optional[MembraneLeak]) -> str:
    """What a generated ``main.cpp`` starts with: the leaking policies, or nothing."""
    return "" if leak is None else _LEAK_POLICIES
