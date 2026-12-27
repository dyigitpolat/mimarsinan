"""Compile cache for nevresim segment binaries keyed by mapping + policy hash."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from mimarsinan.chip_simulation.soma_law import SomaLaw
from mimarsinan.code_generation.cpp_chip_model import SpikeSource
from mimarsinan.mapping.packing.softcore.hard_core_mapping import HardCoreMapping


def _serialize_spike_source(src: SpikeSource) -> tuple:
    return (
        int(src.core_),
        int(src.neuron_),
        bool(src.is_input_),
        bool(src.is_off_),
        bool(src.is_always_on_),
    )


def mapping_connectivity_hash(hcm: HardCoreMapping) -> str:
    """Hash connectivity topology (axon sources + output taps), not weights."""
    parts: list[Any] = [
        int(hcm.axons_per_core),
        int(hcm.neurons_per_core),
        len(hcm.cores),
    ]
    for core in hcm.cores:
        parts.append(tuple(_serialize_spike_source(s) for s in core.axon_sources))
    parts.append(tuple(_serialize_spike_source(s) for s in hcm.output_sources))
    payload = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def simulator_source_fingerprint(nevresim_path: str | Path | None) -> str:
    """sha256 over the simulator's include tree (each file's path and bytes): a binary compiled from other simulator
    sources is another program (W33 changed when a core reads its stage input), so it never answers a cache lookup."""
    if not nevresim_path:
        return ""
    root = Path(nevresim_path) / "include"
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def policy_hash(
    *,
    spiking_mode: str,
    spike_generation_mode: str,
    firing_mode: str,
    thresholding_mode: str,
    weight_type_name: str,
    threshold_type_name: str,
    simulation_length: int,
    latency: int,
    connectivity_mode: str = "compile_time",
    simulator_source: str = "",
    soma_law: SomaLaw | None = None,
) -> str:
    """Hash the FULL compile policy: everything that changes the emitted C++, and the simulator sources it compiles
    against.

    A binary is served on this key alone, so an axis that changes the program and not the key hands a caller a stale
    binary of DIFFERENT physics with no diagnostic. The soma point therefore rides along — as a sub-object that is
    omitted entirely at the default point, so every key of a default point is byte-identical to the key without the
    axis and no existing cache is invalidated.
    """
    fields: dict[str, Any] = {
        "simulator_source": simulator_source,
        "spiking_mode": spiking_mode,
        "spike_generation_mode": spike_generation_mode,
        "firing_mode": firing_mode,
        "thresholding_mode": thresholding_mode,
        "weight_type": weight_type_name,
        "threshold_type": threshold_type_name,
        "simulation_length": int(simulation_length),
        "latency": int(latency),
        "connectivity_mode": connectivity_mode,
    }
    if soma_law is not None and not soma_law.is_default_point:
        fields["semantics_point"] = {
            "firing_granularity": soma_law.firing_granularity,
            "membrane_arithmetic": soma_law.membrane_arithmetic,
            "membrane_bits": int(soma_law.membrane_bits),
            **({} if soma_law.leak is None else {"leak": soma_law.leak.tag()}),
        }
    payload = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def cache_key(mapping_hash: str, policy_hash_value: str) -> str:
    return f"{mapping_hash[:16]}_{policy_hash_value[:16]}"


class NevresimCompileCache:
    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, key: str) -> Path:
        return self.cache_dir / key

    def get_binary(self, key: str) -> Path | None:
        candidate = self._entry_dir(key) / "simulator"
        return candidate if candidate.is_file() else None

    def store_binary(self, key: str, binary_path: str | Path, metadata: dict | None = None) -> Path:
        dest_dir = self._entry_dir(key)
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / "simulator"
        shutil.copy2(binary_path, dest)
        if metadata is not None:
            (dest_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
        return dest

    def invalidate(self, key: str | None = None) -> None:
        if key is None:
            if self.cache_dir.exists():
                shutil.rmtree(self.cache_dir)
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            return
        entry = self._entry_dir(key)
        if entry.exists():
            shutil.rmtree(entry)
