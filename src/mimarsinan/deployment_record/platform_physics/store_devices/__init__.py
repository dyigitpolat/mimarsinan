"""Shipped memory devices of a chip-owned backing store: their self-refresh and active power and their rate, as data.

A store that declares its devices (``backing_store.devices``: the device's name and how many) adds three physics rows
the chip lacks (``store_device_rows``), each stating the arithmetic and the sources it rests on:

- ``p_store_idle``: every device in self refresh, over every priced chip time;
- ``e_store_active_per_byte``: the devices' and ports' power above self refresh while one byte streams;
- ``t_store_per_byte``: the time one byte takes over all devices.

So the store draws self refresh over the whole time and active power while its bytes move. The declaration decides who
pays: a store without devices, or of 0 devices, adds no row and prices nothing.

A shipped description whose own store is DRAM and that states no devices takes ``DEFAULT_DEVICES`` where the run restates
no store (``resolve.resolve_platform_physics``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.common.refusal.format_version import is_version

STORE_DEVICE_FORMAT_VERSION = 1
DEVICES_FIELD = "devices"
#: The physics rows a declared store adds, in the vocabulary's order.
STORE_DEVICE_ROWS = ("p_store_idle", "e_store_active_per_byte", "t_store_per_byte")
_FIELDS = frozenset({"format_version", "name", "display_name", "devices_per_port", "rows"})
#: The rows a device file states, each with its unit.
_ROWS = {"self_refresh": "mW", "active": "mW", "port_active": "mW", "time_per_byte": "ns"}
_ENDS = ("low", "nominal", "high")


class StoreDeviceError(ToolchainRefusal, ValueError):
    """A store's device declaration, or a device file, that names no shipped device or states a wrong field."""


@dataclass(frozen=True)
class StoreDevices:
    """The memory devices a chip-owned store declares: a shipped device and how many of it."""

    device: str
    count: int

    def to_dict(self) -> Dict[str, Any]:
        return {"device": self.device, "count": self.count}


@dataclass(frozen=True)
class StoreDevice:
    name: str
    display_name: str
    devices_per_port: int
    rows: Mapping[str, Mapping[str, Any]]

    def ends(self, row: str) -> Tuple[float, float, float]:
        """(low, nominal, high) of ``row``, a point where it states one value."""
        data = self.rows[row]
        low, nominal, high = (float(data.get(end, data["nominal"])) for end in _ENDS)
        return low, nominal, high


#: The devices of a shipped chip's own DRAM where neither its description nor the run states any: one DDR4 device, as the
#: paper prices the chips of its co-design study. They stand here and not in the profiles, because recorded documents hold
#: the digests of the profiles. A chip that holds every weight needs no DRAM, so they are priced only for a program that
#: writes weights in a period (``BackingStore.devices_for_writes``). A run that states its store decides itself, also
#: with 0 devices.
DEFAULT_DEVICES: Dict[str, StoreDevices] = {
    name: StoreDevices("ddr4_2400_x16", 1) for name in ("study_compass", "study_isaac_like", "study_vr_like")}


def store_device_names() -> Tuple[str, ...]:
    return tuple(sorted(path.stem for path in Path(__file__).parent.glob("*.json")))


def load_store_device(name: str) -> StoreDevice:
    """The shipped device ``name``, refused by name when unknown or malformed."""
    path = Path(__file__).with_name(f"{name}.json")
    if name not in store_device_names():
        raise StoreDeviceError(f"{name!r} is no shipped store device; known: {list(store_device_names())}")
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data.get("rows") or {}
    if set(data) != _FIELDS or data["name"] != name or not is_version(data["format_version"],
                                                                      STORE_DEVICE_FORMAT_VERSION):
        raise StoreDeviceError(f"store device {path.name}: fields {sorted(data)}, format_version "
                               f"{data.get('format_version')!r}, name {data.get('name')!r}")
    if {key: row.get("unit") for key, row in rows.items()} != _ROWS or not all(row.get("citation") for row in
                                                                               rows.values()):
        raise StoreDeviceError(f"store device {name!r} states each of {_ROWS} in its unit with its citation")
    return StoreDevice(name=name, display_name=str(data["display_name"]),
                       devices_per_port=int(data["devices_per_port"]), rows=rows)


def store_devices(data: Any, where: str) -> StoreDevices:
    """The declared devices judged: a shipped device and a whole count of at least 0."""
    if not isinstance(data, Mapping) or set(data) != {"device", "count"}:
        raise StoreDeviceError(f"{where}: {DEVICES_FIELD} states a device and its count, got {data!r}")
    count = data["count"]
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise StoreDeviceError(f"{where}: {DEVICES_FIELD} count {count!r} is no whole number of at least 0")
    return StoreDevices(device=load_store_device(str(data["device"])).name, count=count)


def _row(low: float, nominal: float, high: float, unit: str, derivation: str, citation: str, label: str
         ) -> Dict[str, Any]:
    return {"low": low, "nominal": nominal, "high": high, "unit": unit, "evidence_kind": "derived",
            "citation": citation, "derivation": derivation, "note": f"[store devices {label}]"}


def store_device_rows(devices: Optional[StoreDevices], declared: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """The physics rows of ``devices`` that ``declared`` (the profile's and the overrides' constants) lacks: the
    active power above self refresh takes the ends of a difference, so its low end pairs the least active power with
    the most self refresh."""
    if devices is None or devices.count == 0:
        return {}
    device, n = load_store_device(devices.device), devices.count
    ports = -(-n // device.devices_per_port)
    rest, active, port, byte = (device.ends(row) for row in ("self_refresh", "active", "port_active", "time_per_byte"))
    cite = {row: str(device.rows[row]["citation"]) for row in _ROWS}
    label = f"{n} x {device.name}"
    above = [n * a + ports * p - n * r for a, p, r in zip(active, port, reversed(rest))]
    above[0] = max(0.0, above[0])
    each = [t / n for t in byte]
    rows = {
        "p_store_idle": _row(n * rest[0], n * rest[1], n * rest[2], "mW",
                             f"{n} devices x {rest[1]:g} mW of self refresh", cite["self_refresh"], label),
        "e_store_active_per_byte": _row(
            above[0] * each[0], above[1] * each[1], above[2] * each[2], "pJ",
            f"({n} devices x {active[1]:g} mW + {ports} ports x {port[1]:g} mW - {n} x {rest[1]:g} mW of self refresh) "
            f"x {each[1]:.6g} ns per byte", "; ".join(dict.fromkeys(cite.values())), label),
        "t_store_per_byte": _row(each[0], each[1], each[2], "ns", f"{byte[1]:.6g} ns per byte and device / {n} devices",
                                 cite["time_per_byte"], label),
    }
    return {key: row for key, row in rows.items() if key not in declared}
