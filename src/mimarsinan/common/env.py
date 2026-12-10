"""Single source of truth for MIMARSINAN_* (and IMAGENET_ROOT, AGENT_EVOLVE_*, OPENROUTER_API_KEY) environment variables; every accessor reads ``os.environ`` at call time so tests can monkeypatch it."""

from __future__ import annotations

import os
from pathlib import Path

CUDA_DEBUG_VAR = "MIMARSINAN_CUDA_DEBUG"
VRAM_PROBE_VAR = "MIMARSINAN_VRAM_PROBE"
RESOURCE_DEBUG_VAR = "MIMARSINAN_RESOURCE_DEBUG"
NF_SCM_PARITY_DEBUG_VAR = "MIMARSINAN_NF_SCM_PARITY_DEBUG"
DISABLE_FFCV_VAR = "MIMARSINAN_DISABLE_FFCV"
SKIP_CUDNN_INIT_VAR = "MIMARSINAN_SKIP_CUDNN_INIT"
FFCV_CACHE_DIR_VAR = "MIMARSINAN_FFCV_CACHE_DIR"
LOIHI_QUIET_VAR = "MIMARSINAN_LOIHI_QUIET"
LOIHI_WAVE_WORKERS_VAR = "MIMARSINAN_LOIHI_WAVE_WORKERS"
GUI_NO_BROWSER_VAR = "MIMARSINAN_GUI_NO_BROWSER"
GUI_RESOURCE_RENDER_VAR = "MIMARSINAN_GUI_RESOURCE_RENDER"
RUNS_ROOT_VAR = "MIMARSINAN_RUNS_ROOT"
TEMPLATES_DIR_VAR = "MIMARSINAN_TEMPLATES_DIR"
TEST_CUDA_VAR = "MIMARSINAN_TEST_CUDA"
MP_START_METHOD_VAR = "MIMARSINAN_MP_START_METHOD"
MBH_LEDGER_VAR = "MIMARSINAN_MBH_LEDGER"
SIMULATION_STEP_TIMEOUT_VAR = "MIMARSINAN_SIMULATION_STEP_TIMEOUT_S"
UNSAFE_QUANT_OVERRIDES_VAR = "MIMARSINAN_UNSAFE_QUANT_OVERRIDES"
DEGENERATE_ROUTING_DEBUG_VAR = "MIMARSINAN_DEGENERATE_ROUTING_DEBUG"
COHORT_TOKEN_VAR = "MIMARSINAN_COHORT_TOKEN"
HW_SIM_BIN_VAR = "MIMARSINAN_HW_SIM_BIN"
NEVRESIM_ROOT_VAR = "MIMARSINAN_NEVRESIM_ROOT"
IMAGENET_ROOT_VAR = "IMAGENET_ROOT"
AGENT_EVOLVE_PYTHON_VAR = "AGENT_EVOLVE_PYTHON"
AGENT_EVOLVE_SRC_VAR = "AGENT_EVOLVE_SRC"
OPENROUTER_API_KEY_VAR = "OPENROUTER_API_KEY"

#: Where the RTL simulators (iverilog, vvp, verilator) live when the operator
#: has not said otherwise. The suite ships none of them: the RTL gates skip
#: LOUDLY, naming this path, rather than passing quietly on a host without it.
DEFAULT_HW_SIM_BIN_DIR = "build/tools/oss-cad-suite/bin"


# ``<repo>/src/mimarsinan/common/env.py`` -> ``<repo>``: the package's own
# location, so the default holds wherever the process is started from and
# under an editable install. A wheel install off the tree has no sibling
# ``nevresim/``; that deployment sets NEVRESIM_ROOT_VAR.
_PACKAGE_DIR = Path(__file__).resolve().parents[1]
_DERIVED_NEVRESIM_ROOT = _PACKAGE_DIR.parents[1] / "nevresim"


def nevresim_root() -> str:
    """Absolute path to the nevresim C++ tree (headers the simulator compiles against).

    ``MIMARSINAN_NEVRESIM_ROOT`` wins when set; otherwise the ``nevresim/``
    directory beside the package's own repository root. A cwd-relative
    ``./nevresim`` is used only as a last resort, and only when it exists --
    the historical behaviour, kept so a checkout laid out differently still
    resolves. Existence of the result is NevresimDriver's contract to enforce,
    not this accessor's.
    """
    override = os.environ.get(NEVRESIM_ROOT_VAR, "").strip()
    if override:
        return str(Path(override).expanduser().resolve())
    if _DERIVED_NEVRESIM_ROOT.is_dir():
        return str(_DERIVED_NEVRESIM_ROOT)
    cwd_relative = Path("nevresim")
    if cwd_relative.is_dir():
        return str(cwd_relative.resolve())
    return str(_DERIVED_NEVRESIM_ROOT)


def cuda_debug_enabled() -> bool:
    """Synchronous CUDA debug checks are on (value exactly "1")."""
    return os.environ.get(CUDA_DEBUG_VAR) == "1"


def set_cuda_debug(enabled: bool = True) -> None:
    """Set or clear the CUDA debug flag for this process and its children."""
    if enabled:
        os.environ[CUDA_DEBUG_VAR] = "1"
    else:
        os.environ.pop(CUDA_DEBUG_VAR, None)


def vram_probe_enabled() -> bool:
    """Opt-in VRAM/RSS probes are on (value exactly "1")."""
    return os.environ.get(VRAM_PROBE_VAR) == "1"


def resource_debug_enabled() -> bool:
    """Per-step process resource snapshots are on (value exactly "1")."""
    return os.environ.get(RESOURCE_DEBUG_VAR) == "1"


def nf_scm_parity_debug_enabled() -> bool:
    """Verbose NF-SCM parity-gate diagnostics are on (value exactly "1")."""
    return os.environ.get(NF_SCM_PARITY_DEBUG_VAR) == "1"


def degenerate_routing_debug_enabled() -> bool:
    """Per-channel degenerate-bias routing telemetry is on (value exactly "1").
    Off by default: the effective-bias transform re-routes every training step,
    so the message otherwise floods WQ endpoint recovery (thousands of lines)."""
    return os.environ.get(DEGENERATE_ROUTING_DEBUG_VAR) == "1"


def ffcv_disabled() -> bool:
    """FFCV data loading is force-disabled (value exactly "1")."""
    return os.environ.get(DISABLE_FFCV_VAR) == "1"


def skip_cudnn_init() -> bool:
    """Skip the startup cudnn-warmup conv (value exactly "1"): some hosts'
    driver/toolkit combos abort in cublasLt during that first conv (seen on one
    of our A100 servers)."""
    return os.environ.get(SKIP_CUDNN_INIT_VAR) == "1"


def ffcv_cache_dir() -> str | None:
    """Override for the FFCV beton cache root; None when unset or empty."""
    return os.environ.get(FFCV_CACHE_DIR_VAR) or None


def loihi_quiet() -> bool:
    """Per-core Lava-Loihi runner logging is silenced (value exactly "1")."""
    return os.environ.get(LOIHI_QUIET_VAR) == "1"


def loihi_wave_workers() -> int:
    """Wave-parallel Lava worker count: defaults to ``os.cpu_count()``, explicit values are clamped to [1, cpu_count], invalid values fail loud."""
    cpu_cap = max(1, os.cpu_count() or 1)
    raw = os.environ.get(LOIHI_WAVE_WORKERS_VAR, "").strip()
    if not raw:
        return cpu_cap
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(
            f"{LOIHI_WAVE_WORKERS_VAR} must be an integer; got {raw!r}"
        ) from exc
    if value < 1:
        raise ValueError(f"{LOIHI_WAVE_WORKERS_VAR} must be >= 1; got {value}")
    return min(value, cpu_cap)


def gui_no_browser() -> bool:
    """GUI server skips opening a browser ("1"/"true"/"yes", case/space-insensitive)."""
    return os.environ.get(GUI_NO_BROWSER_VAR, "").strip().lower() in ("1", "true", "yes")


GUI_RESOURCE_RENDER_VALUES = ("eager", "deferred")


def gui_resource_render_override() -> str | None:
    """Operator override of the run mode's GUI resource-render policy; None when unset.

    ``eager`` renders each step's resources during the run, ``deferred`` persists
    only their source data for a monitor to render on attach. Anything else fails
    loud rather than silently picking a policy.
    """
    raw = os.environ.get(GUI_RESOURCE_RENDER_VAR, "").strip().lower()
    if not raw:
        return None
    if raw not in GUI_RESOURCE_RENDER_VALUES:
        raise ValueError(
            f"{GUI_RESOURCE_RENDER_VAR} must be one of "
            f"{', '.join(GUI_RESOURCE_RENDER_VALUES)}; got {raw!r}"
        )
    return raw


def runs_root() -> str:
    """Directory holding past pipeline runs; defaults to "./generated"."""
    return os.environ.get(RUNS_ROOT_VAR, "./generated")


def templates_dir() -> str:
    """Directory holding saved config templates; defaults to "./templates"."""
    return os.environ.get(TEMPLATES_DIR_VAR, "./templates")


def test_cuda_enabled() -> bool:
    """Test suite may use CUDA (value exactly "1"); read by tests/conftest.py."""
    return os.environ.get(TEST_CUDA_VAR) == "1"


def mbh_ledger_enabled() -> bool:
    """Verbose per-rung [MBH] fast-ladder diagnostics are on (value exactly "1").

    Diagnostics only: the default D-hat gate probes run regardless; this flag
    adds the alignment (rho) measurement and the per-attempt stdout lines.
    """
    return os.environ.get(MBH_LEDGER_VAR) == "1"


def unsafe_quant_overrides_enabled() -> bool:
    """Explicit AQ/WQ config values may contradict the mode derivation (value exactly "1").

    Research escape only: contradictions are honored verbatim and logged with a
    loud [UNSAFE-OVERRIDE] line instead of raising the quantization contract error.
    """
    return os.environ.get(UNSAFE_QUANT_OVERRIDES_VAR) == "1"


def mp_start_method() -> str | None:
    """Multiprocessing start-method override read by the src/init.py bootstrap."""
    return os.environ.get(MP_START_METHOD_VAR)


def simulation_step_timeout_override() -> float | None:
    """Operator override (seconds) of the external-simulator wall cap; None when unset/blank."""
    raw = os.environ.get(SIMULATION_STEP_TIMEOUT_VAR, "").strip()
    return float(raw) if raw else None


def hw_sim_bin_dir() -> str:
    """Directory holding the RTL simulator binaries; defaults to the vendored suite.

    Blank or unset means the default, so an operator who exports an empty value
    gets the documented path rather than a lookup in the process ``PATH``.
    """
    return os.environ.get(HW_SIM_BIN_VAR, "").strip() or DEFAULT_HW_SIM_BIN_DIR


def imagenet_root() -> str:
    """ILSVRC2012 root directory, stripped; empty string when unset."""
    return os.environ.get(IMAGENET_ROOT_VAR, "").strip()


def agent_evolve_python() -> str | None:
    """Interpreter of the environment that holds the AgentEvolve package, stripped; None when unset or blank."""
    return os.environ.get(AGENT_EVOLVE_PYTHON_VAR, "").strip() or None


def agent_evolve_src() -> str | None:
    """The AgentEvolve package's source folder (put on the package process's PYTHONPATH); None when unset or blank."""
    return os.environ.get(AGENT_EVOLVE_SRC_VAR, "").strip() or None


def openrouter_api_key() -> str:
    """The model provider's key the repair layer's chat client sends, stripped; empty string when unset."""
    return os.environ.get(OPENROUTER_API_KEY_VAR, "").strip()


def set_cohort_token(token: str) -> None:
    """Mark this process so every process it later execs joins ``token``'s cohort.

    ``putenv`` rewrites the array ``execve`` passes on, not this process's own
    ``/proc/self/environ`` region -- so the mark reaches children (and their fork
    descendants) but never retroactively claims the process that set it.
    """
    os.environ[COHORT_TOKEN_VAR] = token
