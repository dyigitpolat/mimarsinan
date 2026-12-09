#!/usr/bin/env python3
"""A sealed deployment bundle as the flat plan the inference-mode executor reads.

The inference-mode executor (``odin_lean_executor.cpp``) does at run time only what a deployment needs: the
transcode of captured spikes into the next pass's stimulus, the transfers, one launch per pass and the readout.
Everything a deployment knows before its first inference is prepared here, once, ahead of time, through the
package's own modules (the bundle reader, the AER wording and the driver's retargeting): the passes in execution
order with their fabric cores, each pass's routing table with the producers resolved to pass positions, the
spike word of every physical row, the CLEAR prefix and the program retargeted onto the pass's fabric core, and per
sample the entry raster and the frozen expectations (scores, decision, label).

The plan is little-endian 32-bit words (layout in ``odin_lean_executor.cpp``). With ``--with-frozen`` it also
carries each sample's frozen first-pass stimulus, which the executor's check run compares byte for byte with the
stimulus it builds itself.

    python3 make_lean_plan.py --bundle B.json --cores NC [--offset k] [--samples 64] --out plan.lnp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys

_HOST = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _HOST not in sys.path:
    sys.path.insert(0, _HOST)

import odin_board_driver as driver  # noqa: E402
import odin_deployment_bundle as bundle  # noqa: E402
import odin_deployment_encoding as encoding  # noqa: E402

MAGIC = 0x31504E4C  # "LNP1"
VERSION = 2
ROUTE_OFF, ROUTE_INPUT, ROUTE_ALWAYS_ON = -1, -2, -3


class PlanRefusal(RuntimeError):
    """The bundle cannot be flattened into a plan the executor runs exactly."""


def _retarget_prefix(words, fabric_core, what):
    """A CLEAR prefix (no END of its own) moved onto ``fabric_core``."""
    payload = struct.pack(f"<{len(words) + 1}I", *[int(w) for w in words], driver.OP_END)
    moved = driver.retarget_payload(payload, {bundle.PASS_CORE: int(fabric_core)}, what=what)
    return list(struct.unpack(f"<{len(moved) // 4}I", moved))[:-1]


def spread_schedule(document, order, position, units):
    """Each pass's level (its depth in the routing graph) and unit slot, as the spread executor deals them: a level's
    passes round-robin over the units in pass order. Its fabric core is its index among its unit's passes."""
    plans = {int(p["core"]): p for p in document["cores"]}
    level = {}
    for core in order:
        producers = {int(r[0]) for r in plans[core]["routes"] if int(r[0]) >= 0}
        level[core] = 1 + max((level[c] for c in producers), default=-1)
    slot, local = {}, {}
    count = [0] * int(units)
    for L in range(max(level.values()) + 1):
        cores = [c for c in order if level[c] == L]
        for k, core in enumerate(cores):
            slot[core] = k % int(units)
            local[core] = count[slot[core]]
            count[slot[core]] += 1
    return level, slot, local


def build_plan(document, *, cores, offset, samples, with_frozen, spread=0):
    aer = encoding.encoding_of_bundle(document)
    order = [int(c) for c in document["pass_order"]]
    position = {core: k for k, core in enumerate(order)}
    plans = bundle.pass_plans(document)
    cycles = int(document["cycles_per_sample"])
    length = int(document["chip_config"]["simulation_length"])
    shipped = document["samples"][:samples]
    inputs = len(shipped[0]["entry_raster"][0])
    neurons_of = {int(p["core"]): int(p["neurons"]) for p in plans}
    readout_core = int(document["readout"]["core"])
    readout_neurons = [int(n) for n in document["readout"]["neurons"]]
    if str(document["readout"]["rule"]) != bundle.READOUT_ARGMAX:
        raise PlanRefusal(f"readout rule {document['readout']['rule']!r} is not argmax")
    for n in readout_neurons:
        if n >= neurons_of[readout_core]:
            raise PlanRefusal(f"readout neuron {n} outside core {readout_core}")
    words = [MAGIC, VERSION, len(plans), cycles, length, len(shipped), inputs, int(aer.emits_tref),
             int(aer.tref_word), position[readout_core], len(readout_neurons), *readout_neurons,
             int(with_frozen), int(cores), int(offset), int(spread)]
    placement, slots, levels = {}, {}, {}
    if spread:
        level_of, slot_of, local_of = spread_schedule(document, order, position, spread)
    for k, plan in enumerate(plans):
        core = int(plan["core"])
        if spread:
            fabric = (local_of[core] + int(offset)) % int(cores)
            slots[core], levels[core] = slot_of[core], level_of[core]
        else:
            fabric = (k + int(offset)) % int(cores)
            slots[core], levels[core] = 0, 0
        placement[core] = fabric
        routes = plan["routes"]
        kinds, indices = [], []
        for slot, (kind, index) in enumerate(routes):
            kind, index = int(kind), int(index)
            if kind == bundle.SOURCE_OFF:
                kinds.append(ROUTE_OFF), indices.append(0)
            elif kind == bundle.SOURCE_INPUT:
                if not 0 <= index < inputs:
                    raise PlanRefusal(f"core {core} slot {slot} reads input line {index} of {inputs}")
                kinds.append(ROUTE_INPUT), indices.append(index)
            elif kind == bundle.SOURCE_ALWAYS_ON:
                kinds.append(ROUTE_ALWAYS_ON), indices.append(0)
            else:
                if kind not in position or position[kind] >= k:
                    raise PlanRefusal(f"core {core} slot {slot} reads core {kind}, not run before it")
                if not 0 <= index < neurons_of[kind]:
                    raise PlanRefusal(f"core {core} slot {slot} reads neuron {index} of core {kind}")
                kinds.append(position[kind]), indices.append(index)
        slot_rows = {int(s): [int(r) for r in rows] for s, rows in plan["slot_rows"]}
        offsets, row_words = [0], []
        for slot in range(len(routes)):
            for row in slot_rows.get(slot, ()):
                row_words.append(int(aer.spike_word(row)))
            offsets.append(len(row_words))
        program = driver.retarget_payload(
            bundle.decode_payload(plan["program"], what=f"core {core}/program"),
            {bundle.PASS_CORE: fabric}, what=f"core {core}/program")
        program_words = list(struct.unpack(f"<{len(program) // 4}I", program))
        clear = _retarget_prefix(plan["clear_prefix"], fabric, f"core {core}/clear prefix")
        words += [core, fabric, slots[core], levels[core], int(plan["neurons"]), int(plan["latency"]), int(plan["barrier_cycles"]),
                  int(plan["max_stimulus_words"]), len(routes)]
        words += [k & 0xFFFFFFFF for k in kinds] + indices
        words += [len(row_words)] + offsets + row_words
        words += [len(clear)] + clear
        words += [len(program_words)] + program_words
    frozen = {int(r["sample"]): r for r in document["expected"]["final"]}
    first = placement[order[0]]
    if spread and slots[order[0]] != 0:
        raise PlanRefusal("the first pass must sit on unit slot 0")
    for entry in shipped:
        index = int(entry["index"])
        want = frozen[index]
        words += [index, int(want["label"]), int(want["predicted"])]
        words += [int(v) & 0xFFFFFFFF for v in want["scores"]]
        raster = entry["entry_raster"]
        for cycle in range(cycles):
            row = raster[cycle] if cycle < len(raster) else [0] * inputs
            words += [int(v) for v in row]
        if with_frozen:
            stim = driver.retarget_payload(
                bundle.decode_payload(entry["stimulus"], what=f"sample {index}/stimulus"),
                {bundle.PASS_CORE: first}, what=f"sample {index}/stimulus")
            stim_words = list(struct.unpack(f"<{len(stim) // 4}I", stim))
            words += [len(stim_words)] + stim_words
    meta = {"bundle": document["name"], "bundle_self_hash": document["self_hash"], "passes": order,
            "placement": placement, "cycles_per_sample": cycles, "simulation_length": length,
            "samples": [int(e["index"]) for e in shipped], "inputs": inputs, "aer": aer.as_dict(),
            "readout": document["readout"], "cores": int(cores), "offset": int(offset), "spread": int(spread),
            "slots": slots, "levels": levels,
            "neurons": [neurons_of[c] for c in order],
            "program_words": {}, "with_frozen": bool(with_frozen)}
    return words, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--cores", type=int, required=True, help="fabric cores per unit (NC)")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--with-frozen", action="store_true")
    parser.add_argument("--spread", type=int, default=0, help="spread the passes over this many units by level")
    parser.add_argument("--out", required=True)
    options = parser.parse_args(argv)
    document = bundle.load_bundle(options.bundle)
    words, meta = build_plan(document, cores=options.cores, offset=options.offset,
                             samples=options.samples, with_frozen=options.with_frozen, spread=options.spread)
    data = struct.pack(f"<{len(words)}I", *words)
    with open(options.out, "wb") as handle:
        handle.write(data)
    meta["plan_sha256"] = hashlib.sha256(data).hexdigest()
    meta["plan_words"] = len(words)
    with open(options.out + ".json", "w") as handle:
        json.dump(meta, handle, indent=1, default=str)
    print(f"[plan] {options.out}: {len(words)} words, passes {meta['passes']} on fabric {meta['placement']}, "
          f"{len(meta['samples'])} samples, sha256 {meta['plan_sha256'][:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
