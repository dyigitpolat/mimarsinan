"""A platform key of no known name is refused by name at both doors (the document validation and the run), where it ran
as an undeclared one before: a misspelled key, a misspelled field of a core type, and either in the wizard's body."""

from __future__ import annotations

import copy

import pytest

from mimarsinan.config_schema.registry.declaration_places import unknown_platform_errors
from mimarsinan.config_schema.resolve import resolve_draft
from mimarsinan.config_schema.validation import validate_deployment_config

from unit.config_schema.test_run_door_judge import _load, _through_the_run

BASE = "sync_simplemlp.json"


def _document(edit):
    document = copy.deepcopy(_load(BASE))
    edit(document["platform_constraints"])
    return document


MISSPELLED = [
    pytest.param(lambda pc: pc.update(min_inference_rate=30.0), "platform_constraints.min_inference_rate",
                 "min_inference_rate_hz", id="key"),
    pytest.param(lambda pc: pc.update(wavefront_group_end=[0]), "platform_constraints.wavefront_group_end",
                 "wavefront_group_ends", id="list"),
    pytest.param(lambda pc: pc["cores"][0].update(max_axon=64), "platform_constraints.cores[0].max_axon", "max_axons",
                 id="core_field"),
]


@pytest.mark.parametrize("edit,path,meant", MISSPELLED)
def test_a_misspelled_declaration_is_refused_alike_at_both_doors(edit, path, meant, tmp_path):
    document = _document(edit)
    (stated,) = validate_deployment_config(document)
    assert stated.startswith(f"{path}: ") and f"did you mean {meant}?" in stated
    assert _through_the_run(document, tmp_path / "run") == [stated]
    assert stated in [row["message"] for row in resolve_draft(document).errors]


def test_a_key_near_no_known_name_is_refused_without_a_suggestion():
    (stated,) = validate_deployment_config(_document(lambda pc: pc.update(zzqx={"a": 1})))
    assert stated == "platform_constraints.zzqx: zzqx is no platform key or core-type field, and nothing reads it: remove it"


@pytest.mark.parametrize("shape", [lambda body: {"mode": "user", "user": body},
                                   lambda body: {"mode": "auto", "auto": {"fixed": body}}], ids=["user", "auto"])
def test_the_wizard_s_body_is_read(shape):
    body = dict(_load(BASE)["platform_constraints"])
    assert unknown_platform_errors(shape(body)) == []
    (stated,) = unknown_platform_errors(shape({**body, "weight_bit": 4}))
    assert stated.startswith("platform_constraints.weight_bit: ") and "weight_bits" in stated
    cores = [{**body["cores"][0], "counts": 3}]
    (stated,) = unknown_platform_errors(shape({**body, "cores": cores}))
    assert stated.startswith("platform_constraints.cores[0].counts: ") and "did you mean count?" in stated


@pytest.mark.parametrize("extra", [
    {"weight_bit": None}, {"lr": 0.01}, {"_note": "a comment"}, {"platform_constraints": {"has_bias": True}},
    {"cores": [{"max_axons": 8, "max_neurons": 8, "count": 1, "counts": None}]}],
    ids=["null", "other_section", "comment", "bias_object", "null_field"])
def test_an_unset_key_and_a_key_with_a_reader_of_its_own_are_no_unknown_ones(extra):
    assert unknown_platform_errors({**_load(BASE)["platform_constraints"], **extra}) == []
