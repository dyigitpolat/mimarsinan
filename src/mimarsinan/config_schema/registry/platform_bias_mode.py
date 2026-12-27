"""The platform bias mode: where a config declares it, and the rule both doors apply to it."""

from __future__ import annotations

from typing import Any, List, Mapping, Optional, Tuple

from mimarsinan.config_schema.registry.types import ConfigKeySchema as _E
from mimarsinan.config_schema.registry.value_schema import schema_of, value_errors

#: Where a flat config declares the platform bias mode: the flat key, then the nested object's field.
PLATFORM_BIAS_PATHS = ("has_bias", "platform_constraints.has_bias")


def platform_bias_declarations(config: Mapping[str, Any]) -> Tuple[Any, Any]:
    """The platform bias mode as declared: the flat ``has_bias`` and the nested
    ``platform_constraints.has_bias`` a flat config may carry (None where absent)."""
    nested = config.get("platform_constraints")
    return config.get("has_bias"), (nested.get("has_bias") if isinstance(nested, Mapping) else None)


def platform_bias_mode(config: Mapping[str, Any]) -> Any:
    """The bias mode of every core type that declares no ``has_bias`` of its own: the flat ``has_bias``
    first, then the nested ``platform_constraints.has_bias``, else true (a bias lane)."""
    flat, nested = platform_bias_declarations(config)
    return flat if flat is not None else nested if nested is not None else True


def conflicting_platform_bias_error(config: Mapping[str, Any]) -> Optional[str]:
    """Why the platform bias mode is ambiguous, or None: a flat and a nested boolean that disagree. A
    non-boolean is the BOOL schema's to refuse (``platform_bias_errors`` judges it first)."""
    flat, nested = platform_bias_declarations(config)
    if not (isinstance(flat, bool) and isinstance(nested, bool)) or flat == nested:
        return None
    return (f"has_bias={flat!r} and platform_constraints.has_bias={nested!r} declare the platform bias "
            f"mode twice and disagree: declare it once")


def platform_bias_errors(config: Mapping[str, Any], bias_entry: _E) -> List[str]:
    """Why the platform bias declarations of ``config`` refuse, else [] (the one rule both doors call: the run
    door over its flat config, the document door over the layout a run gives its two sections): each
    declaration, flat and nested, judged by ``bias_entry``'s value schema (the registry's BOOL) at its own
    path, then a flat and a nested boolean that disagree (``conflicting_platform_bias_error``)."""
    schema = schema_of(bias_entry)
    errors = [message for path, value in zip(PLATFORM_BIAS_PATHS, platform_bias_declarations(config))
              if value is not None and schema is not None for message in value_errors(schema, value, path)]
    conflict = conflicting_platform_bias_error(config)
    return errors if conflict is None else [*errors, conflict]
