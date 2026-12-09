#!/usr/bin/env python3
"""One sealed bundle spread over K compute units: the passes of one level run at the same time.

THE SHAPE. ``odin_deployment_executor.py`` runs a bundle's passes one after another on one session (or the same
whole campaign on N units at once, route D). Here the passes of ONE network are placed on K units. A pass's level
is its depth in the bundle's routing graph (a pass whose slots read only the entry raster is level 0, a pass that
reads level-L producers is level L + 1). Passes of one level read nothing from one another, so they run at the
same time, each on its own unit; the next level starts when every pass of this one is done, because its
stimulus is transcoded from their counts. With K units and n passes in a level the level runs in ceil(n / K)
rounds; with K = 1 every pass runs in turn, which is the archived order.

WHAT EACH UNIT DOES is the archived campaign's own pass: ``ResidentPass.program_once`` (the program streamed once,
and under the resident arm one programming run), then for every sample the transcode from the producers' counts
(``transcode_slots``), the run, the decode, and the per-pass certificate against the bundle's frozen counts
(``Campaign._one_pass``). Nothing is re-derived here. A unit is one process holding one compute unit
(``odin_fpga_kernel_top:{odin_<k>}``), started once and kept for every level; the parent loads the xclbin once.
Units hand counts to the parent and receive the earlier levels' counts through JSON files in the results folder.

THE TIMING. Per level, each unit records the monotonic clock around its work (programming included); the level's
span is the earliest start to the latest end. The time per inference is the sum of the level spans over the
samples. The parent's own wall per level (task files written to the last done file) is reported beside it.

    python3 host/odin_spread_executor.py --bundle B --results R --xclbin X --device-index 0 --samples 64 \\
        --arm resident --chip odin_stock_256x256 --compute-units 10 --slots 4
    ODIN_CU_INDICES=1,2,3,5 ...   # which units the four slots hold (default: odin_0 .. odin_<K-1>)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Sequence

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import odin_board_driver as driver  # noqa: E402
import odin_deployment_bundle as bundle  # noqa: E402
import odin_deployment_executor as ex  # noqa: E402

REPORT_NAME = "spread_report.json"
POLL_S = 0.002
READY_TIMEOUT_S = 300.0
LEVEL_TIMEOUT_S = 1800.0


def pass_levels(document: Dict[str, Any]) -> Dict[int, int]:
    """Each core's level: 0 if it reads only the entry raster, else one more than its deepest producer."""
    plans = {int(plan["core"]): plan for plan in document["cores"]}
    levels: Dict[int, int] = {}
    for core in [int(index) for index in document["pass_order"]]:
        producers = {int(route[0]) for route in plans[core]["routes"] if int(route[0]) >= 0}
        missing = [producer for producer in producers if producer not in levels]
        if missing:
            raise ex.OdinDeploymentRefusal(
                f"core {core} reads core(s) {missing} that the pass order has not run yet")
        levels[core] = 1 + max((levels[p] for p in producers), default=-1)
    return levels


def schedule(document: Dict[str, Any], slots: int) -> List[List[List[int]]]:
    """``[level][slot] -> cores``: a level's passes dealt round-robin over the slots, in pass order."""
    levels = pass_levels(document)
    plan: List[List[List[int]]] = []
    for level in range(max(levels.values()) + 1):
        cores = [int(c) for c in document["pass_order"] if levels[int(c)] == level]
        per_slot: List[List[int]] = [[] for _ in range(int(slots))]
        for position, core in enumerate(cores):
            per_slot[position % int(slots)].append(core)
        plan.append(per_slot)
    return plan


def _dump(path: str, payload: Any) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle)
    os.replace(tmp, path)


def _load(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _wait_for(path: str, deadline_s: float, proc: Any = None, what: str = "") -> None:
    deadline = time.monotonic() + deadline_s
    while not os.path.exists(path):
        if proc is not None and proc.poll() is not None:
            raise ex.OdinDeploymentRefusal(f"{what}: the unit process exited ({proc.poll()}) before {path}")
        if time.monotonic() > deadline:
            raise ex.OdinDeploymentRefusal(f"{what}: no {path} within {deadline_s:.0f} s")
        time.sleep(POLL_S)


# ---------------------------------------------------------------------------
# One unit
# ---------------------------------------------------------------------------


def run_worker(options: Any) -> int:
    slot = int(options.worker_slot)
    spread = options.spread_dir
    document = ex.load_bundle(options.bundle)
    samples = ex.sample_indices(document, options.samples)
    plans = {int(plan["core"]): plan for plan in document["cores"]}
    options.cu = ex.unit_slot_name(slot, int(options.slots))
    session = driver.open_session(options)
    try:
        ex.require_fabric_matches(document, session.capacity, source=options.bundle)
        if options.replay:
            replay = _load(options.replay)
            ex.verify_replay(replay, document, source=options.replay)
            session.arm_fake(deployment=replay)
        campaign = ex.Campaign(document, session, samples=samples, arm=options.arm)
        campaign.quiet = True
        identity = (session.device_stamp() or {}).get("identity")
        _dump(os.path.join(spread, f"ready.{slot}"), {"slot": slot, "unit": options.cu,
                                                       "identity": identity})
        level = 0
        while True:
            task_path = os.path.join(spread, f"task.{slot}.{level}")
            stop_path = os.path.join(spread, "stop")
            while not os.path.exists(task_path):
                if os.path.exists(stop_path):
                    return 0
                time.sleep(POLL_S)
            task = _load(task_path)
            state = _load(task["state"]) if task.get("state") else {"outputs": {}}
            for sample, per_core in state["outputs"].items():
                for core, rows in per_core.items():
                    campaign.outputs[int(sample)][int(core)] = [tuple(row) for row in rows]
            first_pass, first_core, first_cert = (len(campaign.pass_rows), len(campaign.core_rows),
                                                  len(campaign.certificates))
            started = time.monotonic()
            for core in task["cores"]:
                plan = plans[int(core)]
                resident = ex.ResidentPass(
                    session, plan, capture_events=session.capture_capacity, arm=options.arm,
                    fabric_core=campaign.placement[int(core)])
                row = resident.program_once()
                row["unit"] = options.cu
                campaign.core_rows.append(row)
                try:
                    for sample in samples:
                        campaign._one_pass(resident, plan, sample)
                finally:
                    resident.release()
            ended = time.monotonic()
            outputs = {str(s): {str(c): [list(r) for r in campaign.outputs[s][int(c)]]
                                for c in task["cores"]} for s in samples}
            windows = {str(s): {str(c): list(campaign.windows[s][int(c)]) for c in task["cores"]}
                       for s in samples}
            _dump(os.path.join(spread, f"result.{slot}.{level}"), {
                "slot": slot, "unit": options.cu, "level": level, "cores": task["cores"],
                "t_start": started, "t_end": ended, "outputs": outputs, "windows": windows,
                "pass_rows": [dict(r, unit=options.cu) for r in campaign.pass_rows[first_pass:]],
                "core_rows": campaign.core_rows[first_core:],
                "certificates": [dict(c, unit=options.cu) for c in campaign.certificates[first_cert:]],
            })
            with open(os.path.join(spread, f"done.{slot}.{level}"), "w", encoding="utf-8") as handle:
                handle.write(f"{ended}\n")
            level += 1
    except BaseException as exc:  # the parent reads the reason by name
        _dump(os.path.join(spread, f"error.{slot}"), {"slot": slot, "unit": getattr(options, "cu", None),
                                                       "error": f"{type(exc).__name__}: {exc}"})
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# The parent
# ---------------------------------------------------------------------------


def _worker_argv(options: Any, slot: int) -> List[str]:
    argv = [sys.executable, "-B", os.path.abspath(__file__),
            "--bundle", options.bundle, "--results", options.results, "--xclbin", options.xclbin,
            "--device-index", str(options.device_index),
            "--capture-events", str(options.capture_events),
            "--declare-cores", str(options.declare_cores),
            "--capture-ram-events", str(options.capture_ram_events),
            "--run-timeout-ms", str(options.run_timeout_ms),
            "--samples", str(options.samples), "--arm", str(options.arm),
            "--compute-units", str(options.compute_units), "--slots", str(options.slots),
            "--worker-slot", str(slot), "--spread-dir", options.spread_dir]
    if options.chip:
        argv += ["--chip", options.chip]
    if options.fake_pyxrt:
        argv += ["--fake-pyxrt", options.fake_pyxrt]
    if options.replay:
        argv += ["--replay", options.replay]
    return argv


def run_parent(options: Any) -> int:
    slots = int(options.slots)
    document = ex.load_bundle(options.bundle)
    ex.require_protocol_agrees(document, source=options.bundle)
    ex.require_pass_order_is_causal(document)
    samples = ex.sample_indices(document, options.samples)
    plan = schedule(document, slots)
    levels = pass_levels(document)
    names = [driver.compute_unit_name(index) for index in ex.unit_indices(slots)]
    print(f"[spread] bundle {document['name']} ({document['self_hash']}), {len(document['pass_order'])} "
          f"passes over {len(plan)} level(s), {len(samples)} sample(s), arm {options.arm}")
    print(f"[spread] slots {slots}: {', '.join(names)}")
    for level, per_slot in enumerate(plan):
        print(f"[spread] level {level}: " + "; ".join(
            f"{names[s]} <- {cores}" for s, cores in enumerate(per_slot) if cores))
    os.makedirs(options.results, exist_ok=True)
    options.spread_dir = os.path.join(options.results, "spread")
    os.makedirs(options.spread_dir, exist_ok=False)
    started = time.perf_counter()
    session = driver.open_session(options, open_kernel=False)
    try:
        ex.require_fabric_matches(document, session.capacity, source=options.bundle)
        device = session.device_stamp()
    finally:
        session.close()
    load_s = time.perf_counter() - started
    procs = []
    logs = []
    outputs: Dict[str, Dict[str, Any]] = {str(s): {} for s in samples}
    windows: Dict[int, Dict[int, List[int]]] = {s: {} for s in samples}
    pass_rows: List[Dict[str, Any]] = []
    core_rows: List[Dict[str, Any]] = []
    certificates: List[Dict[str, Any]] = []
    level_rows: List[Dict[str, Any]] = []
    try:
        for slot in range(slots):
            log = open(os.path.join(options.spread_dir, f"unit{slot}.log"), "w", encoding="utf-8")
            proc = subprocess.Popen(_worker_argv(options, slot), stdout=log, stderr=subprocess.STDOUT)
            procs.append(proc)
            logs.append(log)
            _wait_for(os.path.join(options.spread_dir, f"ready.{slot}"), READY_TIMEOUT_S, proc,
                      what=names[slot])
        identities = [_load(os.path.join(options.spread_dir, f"ready.{slot}")) for slot in range(slots)]
        for level, per_slot in enumerate(plan):
            state_path = os.path.join(options.spread_dir, f"state.{level}.json")
            _dump(state_path, {"outputs": outputs})
            busy = [slot for slot in range(slots) if per_slot[slot]]
            released = time.monotonic()
            for slot in range(slots):
                _dump(os.path.join(options.spread_dir, f"task.{slot}.{level}"),
                      {"level": level, "cores": per_slot[slot], "state": state_path})
            for slot in range(slots):
                _wait_for(os.path.join(options.spread_dir, f"done.{slot}.{level}"), LEVEL_TIMEOUT_S,
                          procs[slot], what=f"{names[slot]} level {level}")
            finished = time.monotonic()
            results = [_load(os.path.join(options.spread_dir, f"result.{slot}.{level}"))
                       for slot in range(slots)]
            for result in results:
                for sample, per_core in result["outputs"].items():
                    outputs[sample].update(per_core)
                for sample, per_core in result["windows"].items():
                    for core, window in per_core.items():
                        windows[int(sample)][int(core)] = window
                pass_rows += [dict(r, level=level) for r in result["pass_rows"]]
                core_rows += [dict(r, level=level) for r in result["core_rows"]]
                certificates += [dict(c, level=level) for c in result["certificates"]]
            working = [r for r in results if r["cores"]]
            span = (max(r["t_end"] for r in working) - min(r["t_start"] for r in working)) if working else 0.0
            row = {
                "level": level, "cores": sorted(c for cores in per_slot for c in cores),
                "units_busy": len(busy), "rounds": max(len(cores) for cores in per_slot),
                "span_s": span, "parent_wall_s": finished - released,
                "per_unit": [{"unit": r["unit"], "cores": r["cores"],
                              "busy_s": r["t_end"] - r["t_start"]} for r in working],
            }
            level_rows.append(row)
            print(f"[spread] level {level}: {len(row['cores'])} pass(es) on {len(busy)} unit(s), "
                  f"span {span * 1e3:.1f} ms, parent wall {row['parent_wall_s'] * 1e3:.1f} ms")
        with open(os.path.join(options.spread_dir, "stop"), "w", encoding="utf-8") as handle:
            handle.write("stop\n")
        codes = [proc.wait(timeout=120) for proc in procs]
    except BaseException:
        with open(os.path.join(options.spread_dir, "stop"), "w", encoding="utf-8") as handle:
            handle.write("stop\n")
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        errors = [p for p in (os.path.join(options.spread_dir, f"error.{s}") for s in range(slots))
                  if os.path.exists(p)]
        for path in errors:
            print(f"[spread] {_load(path)}", file=sys.stderr)
        raise
    finally:
        for log in logs:
            log.close()
    wall_s = time.perf_counter() - started

    class _NoSession:
        cores_implied = 1

    reader = ex.Campaign(document, _NoSession(), samples=samples, arm=options.arm)
    reader.windows = windows
    readout_rows, accuracy = reader.readout()
    certs_passed = sum(1 for c in certificates if c["passed"])
    frozen_ok = sum(1 for r in readout_rows if r["matches_frozen"])
    compute_s = sum(row["span_s"] for row in level_rows)
    payload = {
        "schema": "odin_spread_report/1",
        "bundle": {"name": document["name"], "self_hash": document["self_hash"]},
        "host": driver.host_stamp(), "device": device, "units": identities,
        "slots": slots, "unit_names": names, "arm": options.arm, "samples": samples,
        "levels": {str(core): level for core, level in levels.items()},
        "schedule": plan, "level_rows": level_rows,
        "time_per_inference_s": compute_s / len(samples),
        "parent_time_per_inference_s": sum(r["parent_wall_s"] for r in level_rows) / len(samples),
        "compute_s": compute_s, "xclbin_load_s": load_s, "wall_s": wall_s,
        "certificates": certificates, "certificates_passed": certs_passed,
        "readout": readout_rows, "readouts_matching_frozen": frozen_ok,
        "accuracy": accuracy, "correct": sum(1 for r in readout_rows if r["correct"]),
        "pass_rows": pass_rows, "core_rows": core_rows, "unit_exit_codes": codes,
        "passed": (certs_passed == len(certificates) and frozen_ok == len(readout_rows)
                   and all(code == 0 for code in codes)),
    }
    path = os.path.join(options.results, REPORT_NAME)
    _dump(path, payload)
    print(f"[spread] certificates {certs_passed}/{len(certificates)} exact, readouts {frozen_ok}/"
          f"{len(readout_rows)} equal to the frozen ones, accuracy {accuracy:.6f} "
          f"({payload['correct']}/{len(samples)})")
    print(f"[spread] time per inference {payload['time_per_inference_s'] * 1e3:.3f} ms "
          f"(parent {payload['parent_time_per_inference_s'] * 1e3:.3f} ms), wall {wall_s:.3f} s")
    print(f"[spread] {'PASS' if payload['passed'] else 'FAIL'}: wrote {path}")
    return 0 if payload["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = ex.build_parser()
    parser.description = __doc__
    parser.add_argument("--slots", type=int, required=True,
                        help="how many compute units the bundle's passes are spread over")
    parser.add_argument("--worker-slot", type=int, default=None, help="(set by the parent)")
    parser.add_argument("--spread-dir", default=None, help="(set by the parent)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    try:
        ex.resolve_sample_bound(options)
        ex.resolve_arm(options)
        ex.resolve_units(options)
        if int(options.slots) < 1 or int(options.slots) > int(options.compute_units):
            raise ex.OdinDeploymentRefusal(
                f"--slots {options.slots} outside 1..{options.compute_units} compute units")
        if options.worker_slot is not None:
            return run_worker(options)
        return run_parent(options)
    except driver.OdinDriverError as exc:
        print(f"REFUSING: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    except bundle.OdinBundleError as exc:
        print(f"REFUSING: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
