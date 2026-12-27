"""Every walk that holds a chip's declaration cuts a wide kernel as the build does: the snapshot panel, the wizard's
request, the search's candidate and Soft Core Mapping count the same soft cores and passes."""

from __future__ import annotations

import copy

import pytest

from mimarsinan.mapping.support.wide_layers import WideLayerSplit
from mimarsinan.mapping.verification.layout_request import LayoutMappingRequest
from mimarsinan.mapping.verification.verifier import verify_soft_core_mapping
from mimarsinan.mapping.verification.wizard_layout_verify import verify_planned_mapping_performance
from mimarsinan.search.problems.joint.layout_hook import JointLayoutMixin

from . import vehicles as V

#: No lane runs here (the wizard's walk knows none): kernels of 144 rows x 16 outputs take 6 cores of 48 x 8.
CHIP = dict(count=5, axons=48, neurons=8)
BODY = {"model_type": "mlp_mixer", "input_shape": [3, 8, 8], "num_classes": 10, "model_config": {}}


def _chip(split):
    out = V.platform(("L",), split=split, **CHIP)
    del out["onchip_arithmetic"]
    return out


@pytest.fixture(scope="module")
def network():
    return V.program(V.platform(("L",), split=True, **CHIP))


def test_the_snapshot_panel_states_the_built_program(network):
    repr_ = network.model.get_mapper_repr()
    assert verify_planned_mapping_performance(repr_, _chip(None))["feasible"] is False
    stats = verify_planned_mapping_performance(repr_, _chip(True))
    assert stats["feasible"] is True
    assert stats["schedule_pass_count"] == len(V.neural(V.build(_chip(True), network)))


def test_the_searchs_candidate_counts_the_builds_soft_cores(network):
    hook = object.__new__(JointLayoutMixin)
    walk = hook._walk_candidate(network.model, _chip(True))
    whole = hook._walk_candidate(network.model, _chip(None))
    assert len(walk.softcores) == len(network.ir.get_neural_cores()) > len(whole.softcores)


def test_the_verifier_cuts_by_the_chip_it_is_given(network):
    cut = verify_soft_core_mapping(network.model.get_mapper_repr(), 48, 8, allow_coalescing=True, hardware_bias=True,
                                   wide_layers=WideLayerSplit.of(_chip(True)))
    assert len(cut.softcores) == len(network.ir.get_neural_cores())


def test_the_wizards_request_reads_the_chip_and_keys_its_cache_by_the_cut():
    split = LayoutMappingRequest.from_wizard_body(BODY, chip=_chip(True))
    whole = LayoutMappingRequest.from_wizard_body(BODY, chip=_chip(None))
    inside = LayoutMappingRequest.from_wizard_body({**BODY, **copy.deepcopy(_chip(True))})
    assert split.wide_layers == inside.wide_layers == WideLayerSplit.of(_chip(True)) and whole.wide_layers is None
    assert split.verification_key() != whole.verification_key()
    assert split.model_identity_key() == whole.model_identity_key()
