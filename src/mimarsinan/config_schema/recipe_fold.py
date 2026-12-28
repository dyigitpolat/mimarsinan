"""Fold the ConversionPolicy recipe into deployment parameters (+ paired knobs)."""

from __future__ import annotations

from typing import Any, FrozenSet, Iterable, Mapping, MutableMapping, Optional, Set

from mimarsinan.chip_simulation.activation_semantics import is_streamed_lif
from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.chip_simulation.spiking_point import SpikingPoint
from mimarsinan.chip_simulation.spiking_semantics import (
    is_default_firing_mode,
    is_lif,
)
from mimarsinan.config_schema.defaults import CONFIG_KEYS_SET
from mimarsinan.tuning.orchestration.conversion_policy import ConversionPolicy
from mimarsinan.tuning.orchestration.mvm_conversion import derive_mvm_recipe

# Registry keys the recipe owns OUTRIGHT (correctness mechanisms, never
# knobs): an explicit value is overwritten, so none is ever honored/stored.
RECIPE_OWNED_CORRECTNESS_KEYS = frozenset({"cycle_accurate_lif_forward"})


def resolve_backend_enable(
    *, supported: bool, declared: Any, opt_in: bool,
) -> bool:
    """The ONE backend-enable rule, shared by the fold and the wizard rows.

    A capability-off backend is off. A supported backend that needs a DEVICE is
    on only when the document declares it; every other supported backend is on
    unless the document declares it off.
    """
    if not supported:
        return False
    return declared is True if opt_in else declared is not False


def _fold_sim_enables(
    dp: MutableMapping[str, Any],
    sim_enables: Mapping[str, bool],
    point: SpikingPoint,
    explicit_keys: Set[str],
    opt_in: FrozenSet[str] | Set[str] = frozenset(),
    off_reasons: Mapping[str, str] | None = None,
) -> None:
    """Backend enables, three states, in this order.

    Capability OFF is authoritative (an explicit ON is rejected loudly, naming
    the value of the resolved point the backend does not execute). A
    supported backend that needs a DEVICE is opt-in: it derives off and an
    explicit ON is honored — capability admits it, availability declares it.
    Everything else defaults ON per the recipe, and a declared OFF is honored:
    a legitimate, stored override.
    """
    for key, supported in sim_enables.items():
        declared = dp.get(key) if key in explicit_keys else None
        if not supported:
            if declared is True:
                reason = (off_reasons or {}).get(key, "")
                if reason.startswith("spiking_mode=") or not reason:
                    raise ValueError(
                        f"{key}=true contradicts the mode capability: the backend "
                        f"cannot run spiking_mode={point.spiking_mode!r} (schedule="
                        f"{dp.get('ttfs_cycle_schedule')!r}). Remove the explicit "
                        f"key to accept the capability derivation."
                    )
                raise ValueError(
                    f"{key}=true contradicts the resolved point: the backend does not "
                    f"execute {reason}. Remove the explicit key to accept the "
                    f"capability derivation.")
            dp[key] = False
        else:
            dp[key] = resolve_backend_enable(
                supported=True, declared=declared, opt_in=key in opt_in)


def _soma_law_denies_membrane_readout(law: SomaLaw) -> Optional[str]:
    """The membrane decode ``Q_T = theta*c_T + m_T`` needs a lossless membrane."""
    if law.leak is not None:
        return (f"membrane_leak={law.membrane_leak!r} takes charge from the membrane every step, so the residual "
                f"membrane is not the unemitted charge")
    bounds = law.membrane_bounds
    if bounds is None:
        return None
    low, high = bounds
    return (
        f"membrane_arithmetic={law.membrane_arithmetic!r} "
        f"(membrane_bits={law.membrane_bits}) confines the membrane to "
        f"[{low:.0f}, {high:.0f}], and a fixed-width register cannot hold the "
        f"residual charge in general, so the residual membrane is NOT the "
        f"unemitted charge and the decode Q_T = theta*c_T + m_T reports a "
        f"fiction. A per-deployment no-saturation bound is proved at "
        f"GENERATION time against a mapped network, which this config-level "
        f"fold cannot see"
    )


# Knobs whose THEOREM the resolved soma point denies. Same contract as
# ``_fold_sim_enables``: the point is authoritative, so the knob derives OFF,
# and an EXPLICIT arm is a keyed contradiction rather than a late crash deep
# in the executor that refuses it.
_SOMA_DENIED_KNOBS = (
    ("lif_membrane_readout", _soma_law_denies_membrane_readout),
)


def _fold_soma_denied_knobs(
    dp: MutableMapping[str, Any], explicit: Set[str],
) -> None:
    """Derive off every knob the resolved soma point's physics denies."""
    law = SomaLaw.resolve(dp)
    for key, denial_of in _SOMA_DENIED_KNOBS:
        reason = denial_of(law)
        if reason is None:
            continue
        if key in explicit and dp.get(key) is True:
            raise ValueError(
                f"{key}=true contradicts the resolved soma point: {reason}. "
                f"Remove the explicit key to accept the derivation, or deploy "
                f"an unbounded membrane."
            )
        dp[key] = False


def _pair_lif_exact_qat_retiming(
    dp: MutableMapping[str, Any], explicit: Set[str],
) -> None:
    """[lif_exact_qat_program §6.1(5)] ``lif_exact_qat`` arms per-hop re-timing:
    under exact-QAT the trained staircase IS the per-hop twin, and staircase
    deployment WITHOUT re-timing is the measured Goodhart hole (−2.5 pp).
    A RECIPE-DEFAULT arm yields to conflicts (Novena capability, an explicit
    retiming opt-out) by downgrading the pair — the ``_fold_sim_enables``
    contract; an EXPLICIT contradiction fails loud."""
    if not bool(dp.get("lif_exact_qat", False)):
        return
    armed_explicitly = "lif_exact_qat" in explicit
    # The RESOLVED reset, not the raw key: a per_event document that stays
    # silent resolves to Novena, and reading 'Default' here would arm exact-QAT
    # against a law whose zero reset breaks its charge identity.
    novena = not is_default_firing_mode(SomaLaw.resolve(dp).firing_mode)
    retiming_opt_out = "lif_per_hop_retiming" in explicit and not bool(
        dp.get("lif_per_hop_retiming", False)
    )
    if not armed_explicitly and (novena or retiming_opt_out):
        dp["lif_exact_qat"] = False
        return
    if not is_lif(str(dp.get("spiking_mode", "lif"))):
        raise ValueError(
            f"lif_exact_qat=true is only meaningful for spiking_mode='lif'; "
            f"got spiking_mode={dp.get('spiking_mode')!r}. Remove the key."
        )
    if novena:
        raise ValueError(
            "lif_exact_qat requires firing_mode='Default' (P-L5): Novena's zero "
            "reset breaks the Theorem-0 charge identity."
        )
    if retiming_opt_out:
        raise ValueError(
            "lif_exact_qat=true contradicts the explicit lif_per_hop_retiming="
            "false: the exact-QAT arm deploys as the per-hop RE-TIMED pair "
            "(raw-cascade staircase deployment measured −2.5 pp, "
            "lif_exact_qat_program.md §5). Drop the explicit key to accept the "
            "auto-pairing."
        )
    if is_streamed_lif(dp):
        # [P3] streamed lif: exact-QAT trains the RAW streaming cascade — the
        # deployed forward — so the windowed re-timing pair never arms.
        return
    dp["lif_per_hop_retiming"] = True


def _pair_lif_exact_qat_kd(
    dp: MutableMapping[str, Any], explicit: Set[str],
) -> None:
    """[lif_exact_qat_program §8] ``lif_exact_qat_kd`` rides the exact-QAT arm:
    it distils the exact endpoint to the post-structural float teacher. A
    RECIPE-DEFAULT KD arm downgrades with the exact arm (which itself downgrades
    on Novena / opt-out); an EXPLICIT KD arm without an active exact arm is a
    contradiction and fails loud. Runs AFTER ``_pair_lif_exact_qat_retiming``
    so it reads the resolved ``lif_exact_qat``."""
    if not bool(dp.get("lif_exact_qat_kd", False)):
        return
    if bool(dp.get("lif_exact_qat", False)):
        return
    if "lif_exact_qat_kd" in explicit:
        raise ValueError(
            "lif_exact_qat_kd=true requires lif_exact_qat to resolve on; it "
            "resolved off (non-lif mode, Novena's broken charge identity, or an "
            "explicit retiming opt-out). Drop the KD key or fix the exact-QAT "
            "precondition."
        )
    dp["lif_exact_qat_kd"] = False


def fold_mvm_recipe(
    dp: MutableMapping[str, Any],
    explicit_keys: Optional[Iterable[str]] = None,
) -> None:
    """Fold the value-domain (mvm) recipe into ``dp``: WQ knobs only, spiking
    simulators structurally off (an explicit ON is a domain contradiction)."""
    explicit: Set[str] = set(dp) if explicit_keys is None else set(explicit_keys)
    recipe = derive_mvm_recipe()
    for key, supported in recipe.sim_enables.items():
        assert not supported
        if key in explicit and dp.get(key) is True:
            raise ValueError(
                f"{key}=true: spiking simulators cannot run the value-domain "
                f"(core_semantics='mvm') family. Remove the explicit key."
            )
        dp[key] = False
    dp["optimization_driver"] = recipe.driver
    for key, value in recipe.knobs.items():
        if key in CONFIG_KEYS_SET and key in explicit:
            continue
        dp[key] = value


def fold_conversion_recipe(
    dp: MutableMapping[str, Any],
    point: SpikingPoint,
    explicit_keys: Optional[Iterable[str]] = None,
) -> None:
    """Fold the ConversionPolicy SSOT recipe of the resolved ``point`` into ``dp``
    (the axes fold resolved it, window firing included, before this runs).

    Two-tier contract: INTERNAL recipe knobs (non-config keys) and the
    recipe-owned correctness keys are written authoritatively; REGISTRY
    knobs take the recipe value as their mode-aware default — an explicit
    document value wins (the registry's 'explicit value wins' contract).
    ``explicit_keys`` names the document-declared keys; ``None`` treats every
    present key as declared (dict-as-document callers).
    """
    explicit: Set[str] = set(dp) if explicit_keys is None else set(explicit_keys)
    recipe = ConversionPolicy.derive(point)
    _fold_sim_enables(
        dp, recipe.sim_enables, point, explicit, set(recipe.sim_opt_in),
        recipe.sim_off_reasons)
    dp["optimization_driver"] = recipe.driver
    for key, value in recipe.knobs.items():
        if (
            key in CONFIG_KEYS_SET
            and key in explicit
            and key not in RECIPE_OWNED_CORRECTNESS_KEYS
        ):
            continue
        dp[key] = value
    _fold_soma_denied_knobs(dp, explicit)
    _pair_lif_exact_qat_retiming(dp, explicit)
    _pair_lif_exact_qat_kd(dp, explicit)
