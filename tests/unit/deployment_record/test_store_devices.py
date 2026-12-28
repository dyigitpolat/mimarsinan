"""A chip-owned backing store that declares its memory devices (``platform_physics/store_devices``): self refresh over
every priced chip time, active power and time per byte moved; and a chip that declares it has no store, whose kept
values stay in its on-chip buffer. The declaration decides: undeclared, or at 0 devices, every price is unchanged."""

from __future__ import annotations

import dataclasses

import pytest

from mimarsinan.deployment_record.cost.absolute import price_absolute
from mimarsinan.deployment_record.cost.absolute.host_split import price_shares, shares
from mimarsinan.deployment_record.cost.absolute.writes import WriteInputs, price_write_inputs
from mimarsinan.deployment_record.platform_physics import PlatformPhysics, get_platform_physics
from mimarsinan.deployment_record.platform_physics import store_devices as SD
from mimarsinan.deployment_record.platform_physics.hosts import store as ST
from mimarsinan.deployment_record.platform_physics.hosts.description import host_description_block
from mimarsinan.deployment_record.platform_physics.registry import available_profiles
from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks, resolve_platform_physics
from mimarsinan.deployment_record.quantities.write_law import WritePolicy

from unit.deployment_record.load_census_fixtures import written_program
from unit.deployment_record.test_store_routing_uj3 import BASE, CARRY, _c, _census, _k, _priced, _q

DDR4 = "ddr4_2400_x16"
CORNERS = ("low", "nominal", "high")
PROFILES = ("generic_estimated_22nm", "study_compass")
#: The device file's numbers, typed here by hand from its data sheet rows.
REST, ACTIVE, PORT, BYTE = (28.2e-3, 39.0e-3, 78.6e-3), 112.0e-3, 30.1284e-3, 1.0 / 4.5e9
BUFFER = 4096


def _physics(profile="generic_estimated_22nm", count=None, store=ST.CHIP, host=False, extra=None):
    blocks = {"host": host_description_block("jetson_orin_nano_8gb")} if host else {}
    devices = None if count is None else SD.StoreDevices(DDR4, count)
    blocks["store"] = ST.store_block(store, "test", devices=devices)
    if extra:
        blocks["extra"] = extra
    return resolve_platform_physics(profile, merge_override_blocks(blocks))


def _writes(payload=400, k=4):
    return WriteInputs(census=_census(payload=payload), policy=WritePolicy(batch_k=k))


def _all(pricing):
    return pricing.terms, pricing.refusals, pricing.verdicts


class TestTheDeclaredDevices:
    @pytest.mark.parametrize("count,ports", [(1, 1), (2, 1), (4, 1), (5, 2), (8, 2)])
    def test_the_three_rows_are_the_data_sheet_s_powers_and_the_measured_rate(self, count, ports):
        physics = _physics(count=count)
        for corner, rest in zip(CORNERS, REST):
            assert _k(physics, "p_store_idle", corner) == pytest.approx(count * rest, rel=1e-12)
            assert _k(physics, "t_store_per_byte", corner) == pytest.approx(BYTE / count, rel=1e-12)
        for corner, rest in zip(CORNERS, reversed(REST)):  # the least active power beside the most self refresh
            above = count * ACTIVE + ports * PORT - count * rest
            assert _k(physics, "e_store_active_per_byte", corner) == pytest.approx(above * BYTE / count, rel=1e-12)

    def test_each_row_states_its_source_and_the_declared_store(self):
        physics = _physics(count=8)
        for key in SD.STORE_DEVICE_ROWS:
            value = physics.constants[key]
            assert value.evidence_kind == "derived" and value.derivation and value.citation, key
            assert "8 x ddr4_2400_x16" in value.note, key
        again = PlatformPhysics.from_dict(physics.to_dict())
        assert again == physics and again.backing_store.devices == SD.StoreDevices(DDR4, 8)

    @pytest.mark.parametrize("data,why", [
        ({"device": "ddr9", "count": 1}, "no shipped store device"),
        ({"device": DDR4}, "states a device and its count"),
        ({"device": DDR4, "count": -1}, "whole number"), ({"device": DDR4, "count": 1.5}, "whole number"),
        ({"device": DDR4, "count": True}, "whole number"), ("one", "states a device and its count"),
        ({"device": DDR4, "count": 1, "rank": 2}, "states a device and its count")])
    def test_a_malformed_declaration_refuses_by_name(self, data, why):
        with pytest.raises(SD.StoreDeviceError, match=why):
            ST.store_from_declaration({"chip": {"note": "test"}, "devices": data}, "test")

    @pytest.mark.parametrize("store", [ST.HOST, ST.NONE])
    def test_only_the_chip_s_own_store_has_devices(self, store):
        with pytest.raises(ST.BackingStoreError, match="only the chip's own store"):
            _physics(count=1, store=store)

    def test_an_override_of_a_row_is_never_forked(self):
        stated = {"p_store_idle": {"nominal": 5.0, "unit": "mW", "note": "a measured store"}}
        physics = _physics(count=8, extra=stated)
        assert _k(physics, "p_store_idle", "nominal") == pytest.approx(5e-3)


class TestThePrice:
    VALUES = dict(BASE, **CARRY, carry_onchip_bytes=0)

    @pytest.mark.parametrize("profile", PROFILES)
    def test_zero_devices_reproduce_every_price(self, profile):
        for writes, loads in ((None, None), (_writes(), written_program((400,), (400,)))):
            bare = price_absolute(_q(**self.VALUES), _physics(profile), writes=writes, loads=loads)
            none = price_absolute(_q(**self.VALUES), _physics(profile, count=0), writes=writes, loads=loads)
            assert _all(none) == _all(bare)

    @pytest.mark.parametrize("profile", PROFILES)
    @pytest.mark.parametrize("count", [1, 8])
    def test_self_refresh_over_the_inference_and_active_power_per_byte(self, profile, count):
        physics, bare = _physics(profile, count=count), _physics(profile)
        (terms, refused), (base, _) = (_priced(p, writes=_writes(k=4), **self.VALUES) for p in (physics, bare))
        assert "energy_per_inference_mj" in terms, refused
        moved = 300 + 200 + 400 / 4  # both carry directions, and the period's payload over the batch
        for corner in CORNERS:
            time = _c(terms["e2e_latency_s"], corner)
            store, port = (_k(physics, row, corner) for row in ("t_store_per_byte", "t_program_per_byte"))
            assert time == pytest.approx(_c(base["e2e_latency_s"], corner) + 500 * store
                                         + 400 / 4 * max(0.0, store - port), rel=1e-12)
            watts = _c(base["energy_static_mj"], corner) / _c(base["e2e_latency_s"], corner)
            static = (watts + 1e3 * _k(physics, "p_store_idle", corner)) * time
            assert _c(terms["energy_static_mj"], corner) == pytest.approx(static, rel=1e-12)
            added = static - _c(base["energy_static_mj"], corner) + moved * _k(
                physics, "e_store_active_per_byte", corner) * 1e3
            assert _c(terms["energy_per_inference_mj"], corner) - _c(base["energy_per_inference_mj"], corner) == (
                pytest.approx(added, rel=1e-9))

    def test_a_chip_that_moves_nothing_still_refreshes_the_store_it_declares(self):
        values = dict(BASE, carry_in_bytes=0, carry_out_bytes=0)
        terms, _ = _priced(_physics(count=1), **values)
        base, _ = _priced(_physics(), **values)
        assert terms["e2e_latency_s"].value == base["e2e_latency_s"].value
        assert terms["energy_static_mj"].value - base["energy_static_mj"].value == pytest.approx(
            39.0 * base["e2e_latency_s"].value, rel=1e-9)

    def test_the_loads_draw_the_store_s_power_too(self):
        loads = written_program((400,), (400,))
        terms, _ = _priced(_physics(count=1), loads=loads, **self.VALUES)
        base, _ = _priced(_physics(), loads=loads, **self.VALUES)
        wall = base["latency_load_s"].value
        assert terms["latency_load_s"].value == wall  # the port is slower than the device
        assert terms["energy_static_load_mj"].value - base["energy_static_load_mj"].value == pytest.approx(
            39.0 * wall, rel=1e-9)
        assert terms["energy_load_mj"].value > base["energy_load_mj"].value + 39.0 * wall

    def test_a_payload_streams_at_the_slower_of_the_store_and_the_port(self):
        """The study chip's port takes 0.0278 ns a byte at its low end, faster than one device (0.2222 ns)."""
        physics, bare = _physics("study_compass", count=1), _physics("study_compass")
        fast = {c: price_write_inputs(_writes(k=1), p).exposed for c, p in (("one", physics), ("bare", bare))}
        assert fast["bare"].low == pytest.approx(400 / 36e9, rel=1e-9)
        assert fast["one"].low == pytest.approx(400 / 4.5e9, rel=1e-9)
        assert fast["one"].nominal == fast["bare"].nominal

    def test_the_shares_of_the_energy_still_close(self):
        physics = _physics(count=1)
        split = shares(*price_shares(_q(**self.VALUES), physics), "energy_dynamic_mj", "energy_per_inference_mj")
        terms, _ = _priced(physics, **self.VALUES)
        assert split["compute_only"].nominal + split["boundary"][1] == pytest.approx(
            terms["energy_dynamic_mj"].value, rel=1e-12)
        assert split["boundary"][1] >= 500 * _k(physics, "e_store_active_per_byte", "nominal") * 1e3


class TestTheShippedDefault:
    """The study chips state a DRAM of their own and no devices of it. Undeclared, a program that writes weights in a
    period is priced with one DDR4 device, as the paper prices it, and a program whose weights stay on the chip with
    none. The profiles are unchanged, because recorded documents hold their digests."""

    VALUES = dict(BASE, **CARRY, carry_onchip_bytes=0)
    WRITING = dict(VALUES, period_rewrite_bytes=400)

    def test_it_covers_every_shipped_chip_whose_own_store_states_no_devices(self):
        stores = {name: get_platform_physics(name).backing_store for name in available_profiles()}
        assert set(SD.DEFAULT_DEVICES) == {name for name, store in stores.items() if store is not None
                                           and store.store == ST.CHIP and store.devices is None}
        assert set(SD.DEFAULT_DEVICES.values()) == {SD.StoreDevices(DDR4, 1)}

    @pytest.mark.parametrize("profile", sorted(SD.DEFAULT_DEVICES))
    @pytest.mark.parametrize("host", [False, True])
    def test_a_writing_program_costs_what_one_declared_device_costs(self, profile, host):
        blocks = {"host": host_description_block("jetson_orin_nano_8gb")} if host else {}
        default = resolve_platform_physics(profile, merge_override_blocks(blocks))
        writes, loads = _writes(), written_program((400,), (400,))
        price = [price_absolute(_q(**self.WRITING), physics, writes=writes, loads=loads)
                 for physics in (default, _physics(profile, count=1, host=host), _physics(profile, host=host))]
        assert _all(price[0]) == _all(price[1]) and _all(price[0]) != _all(price[2])

    @pytest.mark.parametrize("profile", sorted(SD.DEFAULT_DEVICES))
    def test_a_program_that_holds_its_weights_or_states_no_batch_costs_no_device(self, profile):
        default = resolve_platform_physics(profile, None)
        for values, writes in ((dict(self.VALUES, period_rewrite_bytes=0), _writes(payload=0)), (self.VALUES, None)):
            assert _all(price_absolute(_q(**values), default, writes=writes)) == _all(
                price_absolute(_q(**values), _physics(profile), writes=writes))

    def test_a_run_that_states_its_store_decides_and_the_default_round_trips(self):
        default = resolve_platform_physics("study_compass", None)
        assert default.backing_store.devices_for_writes and PlatformPhysics.from_dict(default.to_dict()) == default
        for count in (None, 0, 8):
            stated = _physics("study_compass", count=count).backing_store
            assert not stated.devices_for_writes and stated.devices == (
                None if count is None else SD.StoreDevices(DDR4, count))
        with pytest.raises(ST.BackingStoreError, match="devices_for_writes and no devices"):
            ST.store_from_declaration({"chip": {"note": "a"}, "devices_for_writes": True}, "test")


class TestNoStore:
    """A chip that holds every weight declares no store, and its kept values go to its on-chip buffer."""

    VALUES = dict(BASE, **CARRY, carry_onchip_bytes=1000, carry_buffer_capacity_bytes=BUFFER, carry_peak_live_bytes=640)
    EXTRA = {"e_carry_buffer_per_byte": {"nominal": 1.2, "unit": "pJ", "note": "test"},
             "p_carry_buffer_static_per_byte": {"nominal": 6.0, "unit": "nW", "note": "test"},
             "area_carry_buffer_per_byte": {"nominal": 1.0, "unit": "um^2", "note": "test"}}

    def _none(self, host=False):
        return _physics(store=ST.NONE, host=host, extra=self.EXTRA)

    def test_its_kept_values_are_priced_on_the_buffer(self):
        terms, refused = _priced(self._none(), writes=_writes(payload=0), **self.VALUES)
        still, _ = _priced(self._none(), writes=_writes(payload=0),
                           **dict(self.VALUES, carry_in_bytes=0, carry_out_bytes=0))
        assert "energy_per_inference_mj" in terms, refused
        assert terms["energy_dynamic_mj"].value - still["energy_dynamic_mj"].value == pytest.approx(
            500 * 1.2e-12 * 1e3, rel=1e-6)
        assert terms["e2e_latency_s"].value == still["e2e_latency_s"].value
        assert "e_dma_per_byte" not in terms["energy_dynamic_mj"].source

    def test_beside_the_host_link_they_never_cross_it(self):
        segment = dict(segment_in_bytes=50, segment_out_bytes=10, host_link_transfers=4)
        terms, refused = _priced(self._none(host=True), writes=_writes(payload=0), **self.VALUES, **segment)
        assert "energy_per_inference_mj" in terms, refused
        physics = self._none(host=True)
        assert terms["energy_host_link_mj"].value == pytest.approx(
            60 * _k(physics, "e_link_per_byte", "nominal") * 1e3, rel=1e-12)

    def test_a_program_that_writes_weights_is_refused_by_name(self):
        terms, refused = _priced(self._none(), writes=_writes(payload=400), **self.VALUES)
        for name in ("e2e_latency_s", "energy_per_inference_mj"):
            assert name not in terms and "no backing store" in refused[name] and "weights" in refused[name], name

    @pytest.mark.parametrize("change,why", [
        ({"carry_peak_live_bytes": BUFFER + 1}, "do not fit"), ({"carry_buffer_capacity_bytes": 0}, "do not fit")])
    def test_values_beyond_the_buffer_are_refused_by_name(self, change, why):
        terms, refused = _priced(self._none(), writes=_writes(payload=0), **dict(self.VALUES, **change))
        assert "e2e_latency_s" not in terms and why in refused["e2e_latency_s"]
        values = {k: v for k, v in self.VALUES.items() if k not in change}
        terms, refused = _priced(self._none(), writes=_writes(payload=0), **values)
        assert "e2e_latency_s" not in terms and why in refused["e2e_latency_s"]

    def test_it_drops_the_memory_interface_of_a_chip_that_declares_one(self):
        chip, none = _physics("study_compass"), _physics("study_compass", store=ST.NONE)
        kinds = [d.component for d in none.chip_components]
        assert not any("ddr" in name for name in kinds) and len(kinds) == len(chip.chip_components) - 1
        assert _k(none, "area_global_fixed", "nominal") < _k(chip, "area_global_fixed", "nominal")
        with pytest.raises(ST.BackingStoreError, match="memory PHY"):
            dataclasses.replace(none, chip_components=chip.chip_components)


class TestAByteInjectedAsTheCarryIs:
    def test_it_pays_the_declared_store(self):
        dma, active = (_k(_physics(count=1), row, "nominal") for row in ("e_dma_per_byte", "e_store_active_per_byte"))
        assert ST.injection_byte_energy(_physics()).nominal == dma
        assert ST.injection_byte_energy(_physics(count=1)).nominal == pytest.approx(dma + active, rel=1e-12)
        none = _physics(store=ST.NONE, extra=TestNoStore.EXTRA)
        assert ST.injection_byte_energy(none).nominal == pytest.approx(1.2e-12, rel=1e-12)
        assert ST.injection_byte_energy(_physics(store=ST.NONE)) is None


class TestAStoreBesideTheLink:
    def test_it_applies_only_where_the_physics_prices_the_link(self):
        beside = dataclasses.replace(_physics(store=ST.HOST).backing_store, beside_link=True)
        alone, linked = (dataclasses.replace(_physics(store=ST.HOST, host=host), backing_store=beside)
                         for host in (False, True))
        assert ST.owner(alone) is None and ST.owner(linked) == ST.HOST
        assert alone.store_transfer_note() is None and linked.store_transfer_note()
        plain = dataclasses.replace(alone, backing_store=None)
        assert _all(price_absolute(_values(), alone, writes=_writes())) == _all(
            price_absolute(_values(), plain, writes=_writes()))

    def test_it_round_trips_and_a_wrong_value_refuses(self):
        store = ST.store_from_declaration({"host": {"note": "a"}, "beside_link": True}, "test")
        assert store.beside_link and ST.store_from_declaration(store.to_dict(), "test") == store
        with pytest.raises(ST.BackingStoreError, match="beside_link"):
            ST.store_from_declaration({"host": {"note": "a"}, "beside_link": "yes"}, "test")


def _values():
    return _q(**dict(BASE, **CARRY))
