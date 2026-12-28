"""[U-J3] The declaration of a chip's backing store: where it lives, its source and its devices.

Three stores: the chip's own DRAM (``chip``), the host's memory over the host-chip link (``host``), or none (``none``:
the chip holds every weight and keeps every carried value in its on-chip buffer; ``hosts.store.store_refusal`` refuses
a program that writes weights or does not fit). ``devices`` names the memory devices a chip-owned store declares
(``store_devices``: their power and rate), ``devices_for_writes`` that they are there only for a program that writes
weights in a period (a description's default). ``beside_link`` states a store that applies where the physics prices the
host-chip link: without one the chip's own channel rows are its one store place, as undeclared."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from mimarsinan.common.refusal import ToolchainRefusal
from mimarsinan.deployment_record.platform_physics.area_components import load_component
from mimarsinan.deployment_record.platform_physics.store_devices import DEVICES_FIELD, StoreDevices, store_devices

STORE_FIELD = "backing_store"
CHIP, HOST, NONE = "chip", "host", "none"
STORES = (CHIP, HOST, NONE)
BESIDE_LINK, FOR_WRITES = "beside_link", "devices_for_writes"
#: A store's source fields; a declaration's top level holds one store, a block's note, the departure mark, the store's
#: devices and whether it applies beside the link only.
_SOURCE_FIELDS = frozenset({"citation", "derivation", "note"})
_TOP_FIELDS = frozenset(STORES) | {"note", "overridden", DEVICES_FIELD, BESIDE_LINK, FOR_WRITES}
_MEMORY_PHY, _LINK_PHY = "memory_phy", "link_phy"


class BackingStoreError(ToolchainRefusal, ValueError):
    """A backing-store declaration stating both stores or none, an unknown field or no source, or one the chip's
    area components or a host attach row contradict."""


@dataclass(frozen=True)
class BackingStore:
    """Where the chip's backing store lives (``CHIP``, ``HOST`` or ``NONE``), its source, its devices, and whether a
    run restated it."""

    store: str
    citation: str = ""
    derivation: str = ""
    note: str = ""
    #: A run's restatement (a declared departure from the chip description).
    overridden: bool = False
    #: The memory devices of a chip-owned store, None where the chip states none (no idle power is priced).
    devices: Optional[StoreDevices] = None
    #: The store applies only where the physics prices the host-chip link.
    beside_link: bool = False
    #: The devices are there only for a program that writes weights in a period (``store_devices.DEFAULT_DEVICES``).
    devices_for_writes: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {self.store: {"citation": self.citation, "derivation": self.derivation, "note": self.note},
                **({} if self.devices is None else {DEVICES_FIELD: self.devices.to_dict()}),
                **({BESIDE_LINK: True} if self.beside_link else {}),
                **({FOR_WRITES: True} if self.devices_for_writes else {}),
                **({"overridden": True} if self.overridden else {})}


def store_from_declaration(data: Any, where: str, *, overridden: bool = False) -> BackingStore:
    """The declaration ``data`` judged: one store with its source; both, none, an unknown field or no source refuse."""
    if not isinstance(data, Mapping):
        raise BackingStoreError(f"{where}: {STORE_FIELD} is a mapping of one store ({list(STORES)}) to its source")
    if unknown := sorted(set(data) - _TOP_FIELDS):
        raise BackingStoreError(f"{where}: {STORE_FIELD} fields {unknown} are not among {sorted(_TOP_FIELDS)}")
    stated = [store for store in STORES if store in data]
    if len(stated) > 1:
        raise BackingStoreError(f"{where}: {STORE_FIELD} states both stores {stated}: a chip's backing store is its "
                                "own DRAM or the host's memory, never both (or none)")
    if not stated:
        raise BackingStoreError(f"{where}: {STORE_FIELD} states no store: declare {list(STORES)}")
    source = data[stated[0]]
    if not isinstance(source, Mapping) or set(source) - _SOURCE_FIELDS:
        raise BackingStoreError(f"{where}: {STORE_FIELD} {stated[0]!r} states its source as {sorted(_SOURCE_FIELDS)}, "
                                f"got {source!r}")
    text = {key: str(source.get(key) or "") for key in sorted(_SOURCE_FIELDS)}
    block = str(data.get("note") or "")
    if not any(text.values()) and not (overridden and block):
        raise BackingStoreError(f"{where}: {STORE_FIELD} {stated[0]!r} states no source (a citation, derivation or "
                                "note): where a store lives is a declaration with its source, never assumed")
    note = " ".join(part for part in (block, text["note"]) if part)
    devices = store_devices(data[DEVICES_FIELD], where) if DEVICES_FIELD in data else None
    if devices is not None and stated[0] != CHIP:
        raise BackingStoreError(f"{where}: {STORE_FIELD} declares memory devices on a store that is {stated[0]!r}: "
                                "only the chip's own store has devices of its own (the host's memory is the host's)")
    beside, for_writes = (data.get(field, False) for field in (BESIDE_LINK, FOR_WRITES))
    for field, value in ((BESIDE_LINK, beside), (FOR_WRITES, for_writes)):
        if not isinstance(value, bool):
            raise BackingStoreError(f"{where}: {STORE_FIELD} {field} is true or false, got {value!r}")
    if for_writes and devices is None:
        raise BackingStoreError(f"{where}: {STORE_FIELD} states {FOR_WRITES} and no {DEVICES_FIELD}")
    return BackingStore(store=stated[0], citation=text["citation"], derivation=text["derivation"], note=note,
                        overridden=overridden or bool(data.get("overridden")), devices=devices, beside_link=beside,
                        devices_for_writes=for_writes)


def store_block(store: str, note: str, citation: str = "", devices: Optional[StoreDevices] = None
                ) -> Dict[str, Dict[str, Any]]:
    """A run's named block restating the store (``resolve.merge_override_blocks`` merges it), with its ``devices``
    where the run states them: a declared departure."""
    return {STORE_FIELD: {store: {"citation": citation, "note": note},
                          **({} if devices is None else {DEVICES_FIELD: devices.to_dict()})}}


def _kind(decl: Any) -> str:
    return load_component(decl.component).kind


def _kinds(components: Sequence[Any]) -> Dict[str, Tuple[Any, ...]]:
    out: Dict[str, Tuple[Any, ...]] = {}
    for decl in components:
        out[_kind(decl)] = out.get(_kind(decl), ()) + (decl,)
    return out


def judged_store(store: Optional[BackingStore], components: Sequence[Any], where: str) -> None:
    """The chip's area components agree with its store where it declares them: a memory PHY exactly when the store
    is the chip's, and a host-owned store over a link PHY to the host; refused by name otherwise."""
    if not components:
        return
    kinds = _kinds(components)
    memory = [d.component for d in kinds.get(_MEMORY_PHY, ())]
    if store is None and memory:
        raise BackingStoreError(f"{where}: the chip declares a memory PHY {memory} and no {STORE_FIELD}: a memory PHY "
                                "is the chip's own DRAM interface, so declare its store chip-owned (with its source)")
    if store is not None and store.store == CHIP and not memory:
        raise BackingStoreError(f"{where}: the store is chip-owned, and the chip's components declare no memory "
                                "PHY: a chip's own DRAM is reached through its memory PHY (declare it among "
                                "chip_components)")
    if store is not None and store.store != CHIP and memory:
        whose = "host-owned" if store.store == HOST else "none"
        raise BackingStoreError(f"{where}: the store is {whose}, and the chip declares a memory PHY {memory}: its area "
                                "would price a DRAM interface the chip does not use")
    if store is not None and store.store == HOST:
        if not any((d.link or {}).get(HOST) for d in kinds.get(_LINK_PHY, ())):
            raise BackingStoreError(f"{where}: the store is host-owned, and the chip's components declare no link PHY "
                                    "to the host: a host-owned store is reached over the host-chip link")


def restated_store(components: Tuple[Any, ...], declaration: Any, where: str) -> Tuple[BackingStore, Tuple[Any, ...]]:
    """A run's restatement: the store it declares (marked overridden) and the chip components that store keeps (a
    host-owned store, or none, drops the chip's memory PHYs)."""
    new = store_from_declaration(declaration, where, overridden=True)
    if new.store != CHIP:
        components = tuple(d for d in components if _kind(d) != _MEMORY_PHY)
    return new, components
