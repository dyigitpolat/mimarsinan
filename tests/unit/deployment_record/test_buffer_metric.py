"""B — the required pass buffer is a mapping performance metric of the sealed
program: record-side axes over the pass-carry census, plus an OPTIONAL
declared platform ceiling (``pass_buffer_capacity_bytes``) enforced at
mapping time, BEFORE any simulation runs. Never a search axis — a candidate
has no pass structure to size.
"""

from __future__ import annotations

import pytest

from mimarsinan.deployment_record.build.pass_buffer import enforce_declared_buffer_capacity
from mimarsinan.deployment_record.build.pass_carry import carry_record_from_mapping
from mimarsinan.deployment_record.objectives import OBJECTIVES
from mimarsinan.deployment_record.quantities.value_domain import value_bytes
from mimarsinan.mapping.support.carry_bytes import carried_wire_bytes
from mimarsinan.mapping.support.schedule.pass_cut import COLLAPSE, VERBATIM

from unit.models.test_hybrid_pass_carry import _deep_lif_ir, _fused, _scheduled

#: A resolved platform that names no value domain: a spiking run's.
SPIKING = {"simulation_steps": 32}


class TestTheDeclaredCapacityGate:
    def _carrying(self):
        return _scheduled(_deep_lif_ir(), count=2)

    def test_a_program_over_the_declared_ceiling_refuses_naming_both(self):
        mapping = self._carrying()
        census = carry_record_from_mapping(mapping, 32, VERBATIM)
        assert census is not None
        with pytest.raises(ValueError) as excinfo:
            enforce_declared_buffer_capacity(
                mapping, 32, VERBATIM, census.peak_live_bytes - 1, SPIKING,
            )
        message = str(excinfo.value)
        assert str(census.peak_live_bytes) in message
        assert str(census.peak_live_bytes - 1) in message
        assert "pass_buffer_capacity_bytes" in message

    def test_a_program_at_the_ceiling_passes(self):
        mapping = self._carrying()
        census = carry_record_from_mapping(mapping, 32, VERBATIM)
        assert census is not None
        enforce_declared_buffer_capacity(
            mapping, 32, VERBATIM, census.peak_live_bytes, SPIKING,
        )

    def test_zero_means_undeclared_and_gates_nothing(self):
        enforce_declared_buffer_capacity(self._carrying(), 32, VERBATIM, 0, SPIKING)
        enforce_declared_buffer_capacity(self._carrying(), 32, VERBATIM, None, SPIKING)

    def test_a_carry_free_program_never_gates(self):
        """No pass boundary, no buffer requirement — a declared ceiling on a
        fused program is simply idle."""
        enforce_declared_buffer_capacity(_fused(_deep_lif_ir()), 32, VERBATIM, 1, SPIKING)

    @pytest.mark.parametrize("transfer", [COLLAPSE, VERBATIM])
    def test_a_value_domain_program_needs_its_live_values_at_the_grid(self, transfer):
        mapping, platform = self._carrying(), {"core_semantics": "mvm", "activation_bits": 4}
        census = carry_record_from_mapping(mapping, 32, transfer)
        assert census is not None
        values = census.peak_live_bytes // carried_wire_bytes(1, 32, transfer)
        need = value_bytes(values, 4)
        assert need < census.peak_live_bytes
        enforce_declared_buffer_capacity(mapping, 32, transfer, need, platform)
        with pytest.raises(ValueError, match=f"needs {need} B .*activation_bits 4.*pass_buffer_capacity_bytes="):
            enforce_declared_buffer_capacity(mapping, 32, transfer, need - 1, platform)

    def test_a_value_domain_program_without_the_grid_refuses_by_name(self):
        with pytest.raises(ValueError, match="activation_bits undeclared"):
            enforce_declared_buffer_capacity(self._carrying(), 32, COLLAPSE, 1 << 20, {"core_semantics": "mvm"})


class TestTheBufferAxes:
    def test_both_axes_are_registered_after_the_traffic_axis(self):
        keys = [spec.key for spec in OBJECTIVES.all()]
        hops = keys.index("noc_total_hops")
        assert keys.index("carry_peak_live_bytes") > hops
        assert keys.index("carried_raster_bytes") > hops

    def test_the_axes_are_searchable_since_H2(self):
        """[H2] The candidate now sizes its own PLANNED pass structure, so the
        buffer axes price at search time — the cost the schedule_policy axis
        moves stopped being invisible to the search. B's decision stands where
        it was made: buffer CAPACITY is still not a decision variable, and the
        declared-capacity gate still lives at the mapping step."""
        for key in ("carry_peak_live_bytes", "carried_raster_bytes"):
            assert OBJECTIVES.modes_available(key) != ()

    def test_a_sealed_carrying_record_answers_both(self):
        from dataclasses import replace

        from mimarsinan.deployment_record.objectives.views import (
            DeploymentRecordView,
        )
        from mimarsinan.deployment_record.schema import PassCarryRecord

        from unit.deployment_record.record_fixtures import make_full_record

        record = make_full_record()
        carry = PassCarryRecord(
            transfer=VERBATIM, carried_wires=3, carried_bytes=24,
            peak_live_bytes=12, timesteps=32,
        )
        record = replace(record, schedule=replace(record.schedule, carry=carry))
        view = DeploymentRecordView(record=record)
        peak = OBJECTIVES.get("carry_peak_live_bytes")
        carried = OBJECTIVES.get("carried_raster_bytes")
        assert peak.available(view) and peak.value(view) == 12.0
        assert carried.available(view) and carried.value(view) == 24.0

    def test_a_carry_free_record_answers_known_zeros(self):
        """[H2] The schedule is sealed either way: "nothing crosses" is a
        structural zero the search must SEE (a single-pass program is the
        best possible carry, not an unknown), so both axes answer 0."""
        from mimarsinan.deployment_record.objectives.views import (
            DeploymentRecordView,
        )

        from unit.deployment_record.record_fixtures import make_full_record

        view = DeploymentRecordView(record=make_full_record())
        for key in ("carry_peak_live_bytes", "carried_raster_bytes"):
            spec = OBJECTIVES.get(key)
            assert spec.available(view)
            assert spec.value(view) == 0.0
