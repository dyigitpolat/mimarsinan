"""The declarations the builder injects into entries declared beside other concerns, consumer readings included."""

from __future__ import annotations

from typing import Any, Mapping, Optional

from mimarsinan.config_schema.registry.core_type_schema import CORE_TYPE_SCHEMA
from mimarsinan.config_schema.registry.decision_classes import FUNCTION_BEARING
from mimarsinan.config_schema.registry.types import FieldType as T
from mimarsinan.config_schema.registry.value_schema import ValueSchema, enum_legal_set
from mimarsinan.data_handling.preprocessing import PreprocessingSpec, interpolation_mode_names
from mimarsinan.tuning.orchestration.temporal_allocation import (
    S_ALLOCATION_EXPLICIT,
    S_ALLOCATION_MODES,
    S_ALLOCATION_SUPPORTED_MODES,
    S_ALLOCATION_UNIFORM,
    TemporalAllocationResolver,
    resolve_s_allocation_mode,
)


def s_allocation_as_read(config: Mapping[str, Any]) -> str:
    """The allocation mode as its consumer reads it: ``resolve_s_allocation_mode`` (which lowercases), and
    an explicit per-depth map whose consumer allocation is uniform (``TemporalAllocation.is_uniform``: every
    entry equals simulation_steps) is the uniform declaration it states. No door knows the cascade depth, so
    the map is read at its own length; a map the consumer cannot read leaves the explicit mode. The consumer
    casts each entry with int(); the map's own value schema (``INJECTED_DECLARATIONS``) refuses at both doors
    every map that is no non-empty list of JSON ints >= 1 (the registry's INT rule, as for simulation_steps), and
    so every map the cast would change: no admitted document is read through the cast."""
    mode = resolve_s_allocation_mode(config)
    if mode != S_ALLOCATION_EXPLICIT:
        return mode
    try:
        resolver = TemporalAllocationResolver.from_config(config)
        if resolver.explicit is None:
            return mode
        allocation = resolver.resolve(depth=len(resolver.explicit))
    except (ArithmeticError, TypeError, ValueError):
        return mode
    return S_ALLOCATION_UNIFORM if allocation.is_uniform else mode


#: The one field of ``preprocessing`` whose consumers read a non-canonical spelling differently: the FFCV writer
#: lowercases ``Bilinear`` to bilinear, the torchvision transform falls back to bicubic
#: (``data_handling/preprocessing.py``), so its legal set is the spellings both read alike, judged as written. The
#: other fields stay the parser's (``PREPROCESSING_FIELDS``).
PREPROCESSING_SCHEMA = ValueSchema(
    kind=T.JSON,
    fields={"interpolation": ValueSchema(
        kind=T.ENUM, options=interpolation_mode_names(), decision_class=FUNCTION_BEARING,
        doc="the resize filter of the inputs the network trains and computes on",
        absent_means=PreprocessingSpec().interpolation)},
    closed=False,
)


def _recipe_field(kind: str, *, listed: bool = False, low: Optional[float] = None, high: Optional[float] = None,
                  high_exclusive: bool = False, length: Optional[int] = None, nullable: bool = False) -> ValueSchema:
    """One recipe field as ``TrainingRecipe`` reads it: ``build_recipe`` passes a null field to the dataclass as
    None, which only an Optional field (``nullable``) reads as its own value; every other None fails at training,
    so it is judged as a value. ``low``/``high`` (of each item, ``listed``) and ``length`` are the bounds the
    consumer applies (torch's optimizers, ``_betas_pair``, the loss)."""
    scalar = ValueSchema(kind=kind, low=low, high=high, high_exclusive=high_exclusive)
    return ValueSchema(kind=T.JSON if listed else kind, item=scalar if listed else None,
                       low=None if listed else low, high=None if listed else high,
                       high_exclusive=False if listed else high_exclusive,
                       min_length=length or 0, max_length=length, null_unset=nullable,
                       decision_class=FUNCTION_BEARING, doc="a training-recipe field the trainer reads",
                       absent_means="the TrainingRecipe default")


#: The fields a recipe's consumer reads (``model_training.training_recipe.TrainingRecipe``, which ``build_recipe``
#: takes them into, silently dropping every other one), with their types and the bounds the consumer applies (torch's
#: Adam/AdamW betas in [0, 1), exactly two (``_betas_pair``); a weight decay and an SGD momentum >= 0; a gradient-clip
#: norm >= 0 (``clip_grad_norm_`` reverses the gradients below 0); a label smoothing in [0, 1] (the loss); a warmup
#: ratio in [0, 1] of the steps); closed, so both doors refuse a field it
#: does not read and a recipe that is no object by name, and a null field but the Optional ``label_smoothing``. A
#: test pins the fields to the consumer's.
RECIPE_SCHEMA = ValueSchema(kind=T.RECIPE, fields={
    "optimizer": _recipe_field(T.STR), "weight_decay": _recipe_field(T.FLOAT, low=0.0),
    "betas": _recipe_field(T.FLOAT, listed=True, low=0.0, high=1.0, high_exclusive=True, length=2),
    "momentum": _recipe_field(T.FLOAT, low=0.0),
    "scheduler": _recipe_field(T.STR), "warmup_ratio": _recipe_field(T.FLOAT, low=0.0, high=1.0),
    "grad_clip_norm": _recipe_field(T.FLOAT, low=0.0), "layer_wise_lr_decay": _recipe_field(T.FLOAT),
    "no_decay_keywords": _recipe_field(T.STR, listed=True),
    "label_smoothing": _recipe_field(T.FLOAT, low=0.0, high=1.0, nullable=True),
})

#: Declared attributes of keys whose entries live beside other concerns, injected by the builder: the core-type
#: schema of ``cores``, the absent meaning of the platform bias mode (``platform_bias_mode``), the
#: interpolation legal set of ``preprocessing``, the recipes' fields, and the legal sets taken from their consumers: a value the
#: consumer refuses is no option, a value it names but no run implements is reserved, and both doors refuse
#: either by name (``enum_legal_set``; the per-depth S map takes the list its consumer parses). A consumer that
#: normalizes what it reads gives the key its reading (``consumer_reading``), by reference. An entry never
#: declares a different value of an attribute injected here (a value nothing would read).
INJECTED_DECLARATIONS: Mapping[str, Mapping[str, Any]] = {
    # sanafe/arch_synth/floorplan.resolve_floorplan refuses a platform of no cores (a capacity below 1), and
    # every core type counts at least one core: a non-empty list.
    "cores": {"value_schema": ValueSchema(kind=T.CORES, item=CORE_TYPE_SCHEMA, min_length=1)},
    "has_bias": {"empty_means": "true — every core type declaring no has_bias gets a bias lane; a flat "
                                "config's nested platform_constraints.has_bias, when present, is taken "
                                "instead"},
    "preprocessing": {"value_schema": PREPROCESSING_SCHEMA},
    "training_recipe": {"value_schema": RECIPE_SCHEMA},
    "tuning_recipe": {"value_schema": RECIPE_SCHEMA},
    # tuning/orchestration/temporal_allocation.py: three modes are named, read lowercased; only uniform
    # is threaded.
    "s_allocation": {**enum_legal_set(S_ALLOCATION_SUPPORTED_MODES, reserved=tuple(
        mode for mode in S_ALLOCATION_MODES if mode not in S_ALLOCATION_SUPPORTED_MODES)),
        "consumer_reading": s_allocation_as_read},
    # temporal_allocation._parse_explicit: a non-empty per-depth list of positive ints, judged as written
    # (the consumer's int() cast reads 32.9 and "32" as 32; 32.0, equal in value, is refused by the INT rule,
    # as simulation_steps: 32.0 is).
    "s_allocation_explicit": {"value_schema": ValueSchema(
        kind=T.INT_LIST, item=ValueSchema(kind=T.INT, low=1), min_length=1)},
}
