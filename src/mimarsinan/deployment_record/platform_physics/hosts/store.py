"""[U-J3] Where a chip's backing store lives: the chip's own DRAM through its memory PHY, or the host's memory over the
host-chip link.

A chip description states it (the profile's ``backing_store``: ``{"chip": {<source>}}`` or ``{"host": {<source>}}``, the
source a citation, derivation or note), and a run may restate it as a declared departure (a ``backing_store`` entry
among its ``platform_physics_overrides``, a named block of ``resolve.merge_override_blocks``, ``store_block``): the
restatement is marked overridden and travels with the resolved physics every record seals. A declaration stating both
stores or none, or a field outside its closed set, or no source, refuses by name (``BackingStoreError``). The chip's
area components agree with it where the chip declares them (``area_components``): a memory PHY exactly when the store
is the chip's, and a host-owned store is reached over a link PHY to the host. A host-owned restatement drops the
chip's memory PHYs, so its ``area_global_fixed`` is the sum of the rest; a chip-owned one needs the chip's own; a host
attach row (a chip channel fed over the host link, ``hosts.description.host_attach_block``) on a chip-owned store
refuses by name: its write port reads the chip's own DRAM.

The store takes the store traffic: what a program moves between its passes and its weights' home, the pass carry
(``carry_in_bytes``, ``carry_out_bytes``) and the write law's backing-store payload (a period's ``payload_bytes`` over
K), and a program load's payload. On a chip-owned store the chip's rows price it alone (the carry's re-injection and
read-back ``e_dma_per_byte`` and ``e_readout_per_byte``, the write transfer ``e_dma_per_byte``, the chip's write port,
the memory PHY's area); on a host-owned store the host's rows do (``LINK_ROWS``: the link and host memory per
byte, the slower of their per-byte times, one transfer latency per carried pass boundary and per written pass), and
none of the chip's store rows. What the program itself sends across the boundary (the segment I/O at the network's
input and output and at host operators, host-sourced operand payloads) crosses the link on either store.

[U-J4] One rule for every byte that crosses the host-chip link, in either direction: where the physics prices the
link, it pays the link and host-memory rows and never the chip's backing-store rows (``e_dma_per_byte`` in,
``e_readout_per_byte`` out). So a host-sourced payload's transfer is the link's on either store (``PAYLOAD_NOTE``), as a
host-owned store's carry, write transfer and program load are; a crossing byte whose link or host-memory row the
physics does not declare is named unpriced (``cost.host_terms``; [U-J4 targeted] N2's lowering price too,
``unpriced_link_row``). The chip's own end of the link is priced by no row of the vocabulary: the link's energy names it
unpriced where the host's row leaves it out ([U-J5 L-2] ``hosts.link_ends``, a boundary). [U-J5 L-1] The rule drops
only the chip's backing-store rows: a transfer row its chip description places in a chip-internal buffer every
arriving byte passes (``hosts.transfer``) is paid by the crossing byte too, as by the host-owned store's traffic.

[U-J4] The declared rule of the store's scope (U-J3's departure D2, accepted by the conductor on 2026-10-30,
vetoable): the no-store refusal applies only where the physics prices the host-chip link. There a chip that states no
store refuses its store traffic by name, because the same bytes would be priced on both stores or on neither
(``store_refusal``); a host-owned store without the link refuses its store traffic by name too. A chip with no link
rows has one store place, its own channel rows (``e_dma_per_byte`` in, ``e_readout_per_byte`` out, its write port), so
no byte can be priced twice or on neither, and without a declaration it prices as it always has (as on RC1)."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Optional, Sequence, Tuple

from mimarsinan.deployment_record.platform_physics.hosts.store_declaration import (
    CHIP as CHIP, HOST as HOST, NONE as NONE, STORE_FIELD as STORE_FIELD, STORES as STORES,
    BackingStore as BackingStore, BackingStoreError as BackingStoreError, judged_store as judged_store,
    restated_store as restated_store, store_block as store_block, store_from_declaration as store_from_declaration)
from mimarsinan.deployment_record.platform_physics.hosts.transfer import chip_buffer
from mimarsinan.deployment_record.platform_physics.store_devices import STORE_DEVICE_ROWS
from mimarsinan.deployment_record.schema.provenance import Band

#: The edge host's link and host-memory rows (the vocabulary's HOST group): a host-owned store's rows too.
LINK_ROWS = ("e_link_per_byte", "t_link_per_byte", "t_link_transfer", "e_host_mem_per_byte", "t_host_mem_per_byte")
#: [U-J4] The per-byte energy rows a link-crossing byte pays (the link, then host memory).
LINK_ENERGY_ROWS = ("e_link_per_byte", "e_host_mem_per_byte")
#: The store traffic a view states as quantities: the pass carry, both directions.
CARRY_QUANTITIES = ("carry_in_bytes", "carry_out_bytes")
#: The chip's store rows of the energy table: the carry's re-injection and read-back (``formulas.ENERGY_COMPONENTS``
#: labels), which a host-owned store does not charge.
CHIP_CARRY_LABELS = ("carry_inject", "carry_readout")
#: The rows of a chip-owned store's declared devices (``store_devices``), and the on-chip buffer that takes the place
#: of a store the chip declares it does not have: its access energy, its declared capacity and the live carry it holds
#: (at the value grid on a value-domain program, at the transfer's size on a spiking one).
STORE_ACTIVE, STORE_TIME = "e_store_active_per_byte", "t_store_per_byte"
BUFFER_ACCESS, BUFFER_CAPACITY, PEAK_LIVE = ("e_carry_buffer_per_byte", "carry_buffer_capacity_bytes",
                                             "carry_peak_live_bytes")
PEAK_LIVE_VALUES = "carry_peak_live_value_bytes"
#: The weights a program writes in one period: 0 where the chip holds them all, absent without a declared batch.
PERIOD_WRITES = "period_rewrite_bytes"
#: The write law's note for a host-owned store's write transfer (``PlatformPhysics.store_transfer_note``).
TRANSFER_NOTE = ("the write transfer streams from the host-owned store over the host-chip link: priced there "
                 "(energy_host_link_mj, energy_host_mem_mj), refused by name without the link")
#: [U-J4] The write law's note for a host-sourced payload beside the link (``PlatformPhysics.payload_link_note``).
PAYLOAD_NOTE = ("the host-sourced payload crosses the host-chip link: priced there (energy_host_link_mj, "
                "energy_host_mem_mj), never on the chip's backing-store rows")
#: [U-J4, U-J5 L-5] A host-sourced payload's link time is the write law's producer walls (``cost.compute_time``);
#: where the physics prices the link and declares neither per-byte stage, it is named unpriced (``host_link_time``).
PAYLOAD_TIME_UNPRICED = ("t_link_per_byte, t_host_mem_per_byte(host-sourced payload: the physics prices the link and "
                         "declares neither per-byte stage, so its transfer over the link is timed by no term)")
#: [U-J5 L-5] Where the physics declares no transfer latency, the payload's one transfer per pass is named unpriced.
PAYLOAD_TRANSFER_UNPRICED = ("t_link_transfer(host-sourced payload: one transfer per pass carrying it; the physics "
                             "prices the link and declares no t_link_transfer)")


def attach_refusal(store: Optional[BackingStore], fed: Sequence[str]) -> Optional[str]:
    """Why chip channel rows fed over the host link (``fed``: non-host rows naming a host) do not stand, or None."""
    if store is None or store.store != CHIP or not fed:
        return None
    return (f"{sorted(fed)}: a chip channel fed over the host-chip link (a host attach row) on a chip whose "
            f"{STORE_FIELD} is chip-owned: its write port reads the chip's own DRAM, never the host link")


def prices_host_link(physics: Any) -> bool:
    """Whether ``physics`` declares the host-chip link or host memory (an edge host block)."""
    return physics is not None and any(physics.has(key) for key in LINK_ROWS)


def owner(physics: Any) -> Optional[str]:
    """The store the physics declares (``CHIP``, ``HOST``, ``NONE``) or None where it states none that applies."""
    store = getattr(physics, STORE_FIELD, None)
    if store is None or (store.beside_link and not prices_host_link(physics)):
        return None
    return store.store


def with_program_devices(physics: Any, quantities: Any) -> Any:
    """``physics`` as a program is priced on it: devices declared for writing programs only (``devices_for_writes``) stay
    where the program writes weights in a period, and leave with their rows where the chip holds every weight, or where
    the view states no period."""
    store = getattr(physics, STORE_FIELD, None)
    if store is None or not store.devices_for_writes:
        return physics
    if quantities.has(PERIOD_WRITES) and quantities.get(PERIOD_WRITES).value > 0:
        return replace(physics, backing_store=replace(store, devices_for_writes=False))
    kept = {key: row for key, row in physics.constants.items() if key not in STORE_DEVICE_ROWS or row.overridden}
    return replace(physics, constants=kept, backing_store=replace(store, devices=None, devices_for_writes=False))


def host_owned(physics: Any) -> bool:
    return owner(physics) == HOST


def crosses_link(physics: Any) -> bool:
    """Whether the pass carry leaves the chip over the host-chip link: not to a store of the chip's own, nor where the
    chip declares none and keeps it in its on-chip buffer."""
    return owner(physics) not in (CHIP, NONE)


def store_refusal(ctx: Any) -> Optional[str]:
    """Why a pricing view's store traffic cannot be priced, or None: beside the host-chip link a chip that states no
    store (the traffic would be priced on both stores or on neither), or a host-owned store without the link. ``ctx``
    states ``physics``, ``quantities`` and the write law's crossing (``write_link_bytes``: its ``store`` part)."""
    store, link, q = owner(ctx.physics), prices_host_link(ctx.physics), ctx.quantities
    if store == NONE:
        return _without_a_store(ctx)
    if store == CHIP or (store is None and not link) or (store == HOST and link):
        return None
    crossing = getattr(ctx, "write_link_bytes", None)
    traffic = [kind for kind, there in (
        ("the pass carry", any((q.has(k) and q.get(k).value) or q.withheld_reason(k) for k in CARRY_QUANTITIES)),
        ("the write law's backing-store payload", bool(crossing and crossing.store))) if there]
    if not traffic:
        return None
    if store is None:
        return (f"{STORE_FIELD}: the physics prices the host-chip link and the chip states no backing store, so "
                f"{' and '.join(traffic)} would be priced on both stores or on neither; declare where it lives "
                f"({CHIP}: the chip's own DRAM through its memory PHY; {HOST}: the host's memory over the link)")
    return (f"{STORE_FIELD}: the chip's store is host-owned (the host's memory over the host-chip link), and the "
            f"physics declares no host-chip link ({', '.join(LINK_ROWS)}): {' and '.join(traffic)} cannot be priced")


def _without_a_store(ctx: Any) -> Optional[str]:
    """Why a program does not run on a chip that declares no backing store, or None: it writes weights in a period, or
    the values it carries do not fit the declared on-chip buffer."""
    q, crossing = ctx.quantities, getattr(ctx, "write_link_bytes", None)
    if crossing and crossing.store:
        return (f"{STORE_FIELD}: the chip declares no backing store, and the program writes {crossing.store:g} B of "
                "weights per inference: its weights exceed what the cores hold at once")
    keeps = any(q.has(k) and q.get(k).value for k in CARRY_QUANTITIES)
    sized = CARRY_QUANTITIES + ((PEAK_LIVE_VALUES,) if keeps else ())
    held = next((q.withheld_reason(k) for k in sized if q.withheld_reason(k)), None)
    if held:
        return f"{STORE_FIELD}: the chip declares no backing store, and the values it keeps have no size: {held}"
    if not keeps:
        return None
    room = q.get(BUFFER_CAPACITY).value if q.has(BUFFER_CAPACITY) else 0
    key, how = ((PEAK_LIVE_VALUES, "at the value grid") if q.has(PEAK_LIVE_VALUES)
                else (PEAK_LIVE, "at the size the passes transfer"))
    live = q.get(key).value if q.has(key) else None
    if live is not None and live <= room:
        return None
    size = "of no stated size" if live is None else f"{live:.0f} B at most, {how}"
    return (f"{STORE_FIELD}: the chip declares no backing store, and the values it keeps between passes ({size}) do "
            f"not fit its on-chip carry buffer of {room:.0f} B")


def chip_store_table(physics: Any, table: Any) -> Any:
    """An energy table with the carry's rows on the declared store. Host-owned: without the chip's own store rows,
    [U-J5 L-1] a chip-internal buffer row staying (``hosts.transfer``: every byte entering the buffer pays it). None:
    both directions access the on-chip buffer. A chip-owned store of declared devices: their active power beside each
    transfer."""
    store = owner(physics)
    if store == NONE:
        return tuple((BUFFER_ACCESS,) + tuple(row[1:]) if row[2] in CHIP_CARRY_LABELS else row for row in table)
    if store == CHIP and physics.has(STORE_ACTIVE):
        return tuple(table) + tuple((STORE_ACTIVE, row[1], f"store_{row[2]}") for row in table
                                    if row[2] in CHIP_CARRY_LABELS)
    if store != HOST:
        return table
    return tuple(row for row in table if row[2] not in CHIP_CARRY_LABELS or chip_buffer(physics, row[0]))


def _ends(fn, *bands: Band) -> Tuple[float, float, float]:
    return tuple(fn(*(getattr(b, end) for b in bands)) for end in ("low", "nominal", "high"))  # type: ignore


def carry_time_table(physics: Any, table: Any) -> Any:
    """A latency table with the carry's time on a chip-owned store of declared devices, each direction serial."""
    if owner(physics) != CHIP or not physics.has(STORE_TIME):
        return table
    return tuple(table) + tuple((STORE_TIME, (key,), f"store {key}") for key in CARRY_QUANTITIES)


def store_stage(physics: Any) -> Optional[Band]:
    """A byte's time out of the declared store into the chip's port: the host-chip link's stage on a host-owned store
    (``link_stage``), the devices' on a chip-owned one that declares them, None elsewhere."""
    if host_owned(physics):
        return link_stage(physics)
    return physics.band(STORE_TIME) if owner(physics) == CHIP and physics.has(STORE_TIME) else None


def link_stage(physics: Any, what: str = "the host-owned store's stage") -> Optional[Band]:
    """A byte's time over the host-chip link (a host-owned store's, [U-J5] a host-sourced payload's: ``what``): the
    slower of the declared per-byte stages (the pipelined bound, as the link prices every crossing byte), None where
    the physics declares neither."""
    stages = [key for key in ("t_link_per_byte", "t_host_mem_per_byte") if physics.has(key)]
    if not stages:
        return None
    return Band(*_ends(max, *(physics.band(key) for key in stages)),
                f"the slower of {' and '.join(stages)} per byte ({what})")


def unpriced_link_row(physics: Any, row: str, what: str) -> str:
    """[U-J4] A link energy row the physics does not declare, named unpriced for ``what`` (the bytes it would price):
    the headline's text (``cost.host_terms``) and [U-J4 targeted] the lowering price's (``operand_price``)."""
    why = "the physics prices the link and declares no" if prices_host_link(physics) else "the physics declares no"
    return f"{row}({what}: {why} {row})"


def undeclared_link_energy(physics: Any, what: str) -> Tuple[str, ...]:
    """[U-J4 targeted] Every link energy row (``LINK_ENERGY_ROWS``) the physics does not declare, named for ``what``."""
    return tuple(unpriced_link_row(physics, row, what) for row in LINK_ENERGY_ROWS if not physics.has(row))


def store_byte_energy(physics: Any, what: str = "the host-owned store's bytes") -> Optional[Band]:
    """A byte's energy over the host-chip link: the link plus host memory where declared, None where neither is (a
    host-owned store's bytes, and [U-J4] every other crossing byte, ``what``)."""
    rows = [key for key in LINK_ENERGY_ROWS if physics.has(key)]
    if not rows:
        return None
    return Band(*_ends(lambda *v: sum(v), *(physics.band(key) for key in rows)), " + ".join(rows) + f" ({what})")


def payload_time_unpriced(physics: Any) -> Tuple[str, ...]:
    """[U-J5 L-5] The rows a host-sourced payload's link time needs beside the link and the physics does not declare."""
    if link_stage(physics) is None:
        return (PAYLOAD_TIME_UNPRICED,)
    return () if physics.has("t_link_transfer") else (PAYLOAD_TRANSFER_UNPRICED,)


def injection_byte_energy(physics: Any) -> Optional[Band]:
    """[U-J4] The energy of one byte re-injected into the chip as the carry is, on the declared store: the link and
    host memory on a host-owned store (``store_byte_energy``), else the chip's ``e_dma_per_byte`` (None undeclared);
    [U-J5 L-1] on a host-owned store a chip-buffer ``e_dma_per_byte`` beside the link and host memory."""
    dma = physics.band("e_dma_per_byte") if physics.has("e_dma_per_byte") else None
    if owner(physics) == NONE:  # a byte kept in the on-chip buffer is read out of it
        return physics.band(BUFFER_ACCESS) if physics.has(BUFFER_ACCESS) else None
    if not host_owned(physics):
        if dma is None or owner(physics) != CHIP or not physics.has(STORE_ACTIVE):
            return dma
        return Band(*_ends(lambda *v: sum(v), dma, physics.band(STORE_ACTIVE)), f"e_dma_per_byte + {STORE_ACTIVE}")
    link = store_byte_energy(physics, "a byte injected from the host-owned store")
    if dma is None or not chip_buffer(physics, "e_dma_per_byte"):
        return link
    return dma if link is None else Band(*_ends(lambda *v: sum(v), link, dma), f"{link.basis} + e_dma_per_byte "
                                                                              "(the chip-internal buffer)")


def slower_port(physics: Any, port: Band) -> Band:
    """The chip's per-byte write port on its store: the port itself, or the slower of the port and the store's stage
    (``store_stage``: the payload streams out of the store into it)."""
    stage = store_stage(physics)
    if stage is None:
        return port
    return Band(*_ends(max, port, stage), f"the slower of the chip's port [{port.basis}] and {stage.basis}")
