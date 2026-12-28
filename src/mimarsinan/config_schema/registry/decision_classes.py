"""Registry decision classes: what changing a key changes (outputs, admissibility or only cost), one table per topic.

The rule (owner_review.md, Class Rule): a key takes the class of what its consumers on this tree do with
it, for a fixed program (a search mode picks the program by cost and floors). A measurement-protocol key
takes the class of the strongest decision that reads the measured number: a tuner's target, accept or
rollback (function), a refusing gate (admissibility), a priced cost (cost), a report or log (none). A
key no run reads is not_a_decision; a Wave 1 key carries the class of its key contract (plan section 4).
"""

from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterable, Mapping, Set, Tuple

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.config_schema.registry.key_classes import (
    chip_keys, conversion_keys, converter_keys, neuron_keys, odin_keys, partition_keys, rate_store_keys, run_keys,
)
from mimarsinan.config_schema.registry.key_classes.groups import GROUP_CLASSES as GROUP_CLASSES
from mimarsinan.config_schema.registry.key_classes.vocabulary import (
    ADMISSIBILITY_BEARING as ADMISSIBILITY_BEARING, COMPOSITE as COMPOSITE, COST_ONLY as COST_ONLY,
    DECISION_CLASSES as DECISION_CLASSES, FUNCTION_BEARING as FUNCTION_BEARING, LEAF_JOIN_ORDER as LEAF_JOIN_ORDER,
    NOT_A_DECISION as NOT_A_DECISION,
)
from mimarsinan.config_schema.registry.value_schema import ValueSchema, nested_schemas


def merged(tables: Iterable[Mapping[str, Tuple[str, str]]]) -> Dict[str, Tuple[str, str]]:
    """One table of the topics' rows; a key classified by two topics refuses by name."""
    rows: Dict[str, Tuple[str, str]] = {}
    for table in tables:
        twice = sorted(set(rows) & set(table))
        if twice:
            raise ValueError(f"two topics classify the same keys: {twice}")
        rows.update(table)
    return rows


KEY_CLASSES: Mapping[str, Tuple[str, str]] = merged(topic.KEY_CLASSES for topic in (
    run_keys, chip_keys, neuron_keys, converter_keys, rate_store_keys, conversion_keys, partition_keys, odin_keys,
))


class DecisionClassError(ToolchainRefusal, ValueError):
    """A key path with no leaf decision class: unknown, or composite until its value names the keys it sets."""


def join(classes: Iterable[str]) -> str:
    """The most decisive of ``classes`` (``not_a_decision`` for none); a composite has no join."""
    leaves = list(classes)
    if COMPOSITE in leaves:
        raise DecisionClassError("a composite class joins only over the keys its value sets")
    return max(leaves, key=LEAF_JOIN_ORDER.index, default=NOT_A_DECISION)


def with_decision_class(entry: Any) -> Any:
    """``entry`` with its class and reason from the tables, checked against its nested fields' classes."""
    cls, reason = KEY_CLASSES.get(entry.flat_key) or GROUP_CLASSES[entry.group]
    nested = list(nested_schemas(entry.value_schema, entry.flat_key)) if entry.value_schema else []
    classes = [str(schema.decision_class) for _, schema in nested]
    for (path, _), field_class in zip(nested, classes):
        if field_class not in DECISION_CLASSES:
            raise ValueError(f"{path}: a nested field must declare its decision class")
    if nested and cls != COMPOSITE and join(classes) != cls:
        raise ValueError(f"{entry.flat_key}: class {cls!r} is not the join of its nested fields")
    return dataclasses.replace(entry, decision_class=cls, decision_reason=reason)


def _child(schema: ValueSchema, name: str, path: str) -> ValueSchema:
    while schema.item is not None:
        schema = schema.item
    if schema.entries is not None:
        return schema.entries
    if name not in schema.fields:
        raise DecisionClassError(f"{path}: no such nested field")
    return schema.fields[name]


def class_of_path(entries: Mapping[str, Any], path: str) -> str:
    """The decision class of ``key`` or of a nested ``key.field`` path."""
    key, _, rest = path.partition(".")
    if key not in entries:
        raise DecisionClassError(f"{path}: not a registry key")
    entry = entries[key]
    if not rest:
        return entry.decision_class
    if entry.value_schema is None:
        raise DecisionClassError(f"{path}: {key} declares no nested fields")
    schema = entry.value_schema
    for name in rest.split("."):
        schema = _child(schema, name, path)
    if schema.decision_class is None:
        raise DecisionClassError(f"{path}: names no classified field (a map entry or a list item)")
    return str(schema.decision_class)


def effective_class_in(entries: Mapping[str, Any], keys: Iterable[str]) -> str:
    """The join over ``keys`` (key or nested paths); a composite member refuses by name."""
    classes = []
    for path in keys:
        cls = class_of_path(entries, path)
        if cls == COMPOSITE:
            raise DecisionClassError(f"{path} is composite: pass the keys its value sets instead")
        classes.append(cls)
    return join(classes)


def declared_paths_in(entries: Mapping[str, Any], values: Mapping[str, Any]) -> Tuple[str, ...]:
    """The sorted key paths a mapping of declarations sets.

    A declared value replaces its key's whole value: the nested fields it names take their values and
    the rest their absent meanings (a ``cores`` list without ``has_bias`` resets every core's bias to
    the resolver's fallback). So a key with nested fields contributes every nested leaf path of its
    schema, whatever the value names, and a key without them (or declared None) contributes itself.
    """
    paths: Set[str] = set()
    for key, value in values.items():
        entry = entries.get(key)
        schema = None if entry is None or value is None else entry.value_schema
        leaves = set() if schema is None else {
            path for path, sub in nested_schemas(schema, key)
            if not (sub.fields or sub.item or sub.entries)
        }
        paths |= leaves or {key}
    return tuple(sorted(paths))


def _path_value(values: Mapping[str, Any], path: str) -> Any:
    key, *fields = path.split(".")
    value = values.get(key)
    for name in fields:
        value = (tuple(item.get(name) if isinstance(item, Mapping) else None for item in value)
                 if isinstance(value, list) else value.get(name) if isinstance(value, Mapping) else None)
    return value
