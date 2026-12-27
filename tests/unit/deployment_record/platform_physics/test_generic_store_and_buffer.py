"""The generic 22 nm projection's carry buffer and its store beside a host: each constant from its published figures,
typed here by hand, and the prices they allow. Without a buffer and without a host the profile prices as before."""

from __future__ import annotations

import dataclasses
import math

import pytest

from mimarsinan.deployment_record.cost.absolute import price_absolute
from mimarsinan.deployment_record.platform_physics import get_platform_physics
from mimarsinan.deployment_record.platform_physics.hosts import store as ST
from mimarsinan.deployment_record.platform_physics.hosts.description import host_description_block
from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks, resolve_platform_physics

from unit.deployment_record.test_store_devices import _all, _writes
from unit.deployment_record.test_store_routing_uj3 import BASE, CARRY, SEGMENT, _q

NAME = "generic_estimated_22nm"
#: jouppi2021ten Table 2 p.3: pJ per 64-bit access at 45 nm and at 7 nm.
ACCESS_PJ = {8192: (10.0, 7.5), 32768: (20.0, 8.5), 1048576: (100.0, 14.0)}
#: frenkel2019odin: the core's area at 28 nm, and the shares of its 32 KB synapse and 4 KB neuron memories.
CORE_UM2, SYNAPSE, NEURON = 86_400.0, 0.50 / 32768, 0.15 / 4096
#: The published 6T cells: push rule at 22 and 28 nm, logic rule at 22 nm (um^2).
PUSH_22, PUSH_28, LOGIC_22 = 0.116, 0.152, 0.22


def _rows():
    return get_platform_physics(NAME).carry_buffer.rows


@pytest.mark.parametrize("size", sorted(ACCESS_PJ))
class TestTheBufferRows:
    def test_the_access_energy_lies_between_the_two_published_nodes(self, size):
        old, new = ACCESS_PJ[size]
        value = _rows()[size]["e_carry_buffer_per_byte"]
        share = math.log(45 / 22) / math.log(45 / 7)
        nominal = math.exp(math.log(old) * (1 - share) + math.log(new) * share) / 8
        assert (value.low, value.nominal, value.high) == pytest.approx((new / 8, nominal, old / 8), rel=1e-5)

    def test_the_leakage_is_the_core_s_over_its_cells(self, size):
        core = get_platform_physics(NAME).band("p_static_per_core")
        value = _rows()[size]["p_carry_buffer_static_per_byte"].band
        for corner in ("low", "nominal", "high"):
            assert getattr(value, corner) == pytest.approx(getattr(core, corner) / 65536, rel=1e-5)

    def test_the_area_is_a_foundry_memory_s_with_its_periphery(self, size):
        value = _rows()[size]["area_carry_buffer_per_byte"]
        large, small = (CORE_UM2 * share * PUSH_22 / PUSH_28 for share in (SYNAPSE, NEURON))
        nominal = large if size > 8192 else math.exp(math.log(small) * 2 / 3 + math.log(large) / 3)
        assert value.nominal == pytest.approx(nominal, rel=1e-5)
        assert value.low == pytest.approx(8 * PUSH_22, rel=1e-9) and value.low < value.nominal
        assert value.high == pytest.approx(nominal * LOGIC_22 / PUSH_22, rel=1e-5)


class TestThePrice:
    BUFFERED = dict(BASE, **CARRY, carry_onchip_bytes=4000, carry_buffer_capacity_bytes=32768)

    def test_a_declared_buffer_prices_its_accesses_its_leakage_and_its_area(self):
        physics = get_platform_physics(NAME)
        priced = {t.name: t.value for t in price_absolute(_q(**self.BUFFERED), physics).terms}
        plain = {t.name: t.value for t in price_absolute(_q(**BASE, **CARRY), physics).terms}
        assert priced["energy_dynamic_mj"] - plain["energy_dynamic_mj"] == pytest.approx(
            4000 * 1.79897e-12 * 1e3, rel=1e-6)
        assert priced["energy_static_mj"] - plain["energy_static_mj"] == pytest.approx(
            32768 * 0.762939e-9 * plain["e2e_latency_s"] * 1e3, rel=1e-6)
        assert priced["chip_area_mm2"] - plain["chip_area_mm2"] == pytest.approx(32768 * 1.00612e-6, rel=1e-6)

    def test_without_a_buffer_or_a_host_it_prices_as_a_profile_without_both(self):
        physics = get_platform_physics(NAME)
        bare = dataclasses.replace(physics, carry_buffer=None, backing_store=None)
        for writes in (None, _writes()):
            assert _all(price_absolute(_q(**BASE, **CARRY), physics, writes=writes)) == _all(
                price_absolute(_q(**BASE, **CARRY), bare, writes=writes))

    def test_beside_a_host_its_store_is_the_host_s_memory(self):
        host = {"host": host_description_block("jetson_orin_nano_8gb")}
        own = resolve_platform_physics(NAME, merge_override_blocks(host))
        restated = resolve_platform_physics(NAME, merge_override_blocks({**host, "store": ST.store_block("host", "x")}))
        assert ST.owner(own) == ST.HOST and ST.owner(get_platform_physics(NAME)) is None
        values = _q(**self.BUFFERED, **SEGMENT)
        own_price, restated_price = (price_absolute(values, p, writes=_writes()) for p in (own, restated))
        assert _all(own_price) == _all(restated_price)
        assert {"energy_per_inference_mj", "e2e_latency_s"} <= {t.name for t in own_price.terms}
