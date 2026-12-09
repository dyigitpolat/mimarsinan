#!/usr/bin/env python3
"""Run the certified executor UNCHANGED and keep what its certified campaign captured, pass by pass.

The inference-mode executor's exactness gate compares its captures with the certified executor's on the same
bitstream and bundle. The certified executor keeps every pass's per-cycle counts in memory (``Campaign.outputs``)
but writes only certificates and readouts. This wrapper imports it from the package's host directory, lets its own
``main`` run the campaign exactly as a card session would, and after the first (certified, not quiet) campaign
writes its per-cycle counts, windows, device cycles, capture events and stimulus census to ``$LEAN_CERT_DUMP``.
Nothing the executor sends, checks or reports changes.

    LEAN_CERT_DUMP=dump.json python3 certified_dump.py <host dir> <executor arguments...>
"""

from __future__ import annotations

import json
import os
import sys


def main() -> int:
    host, argv = sys.argv[1], sys.argv[2:]
    target = os.environ["LEAN_CERT_DUMP"]
    sys.path.insert(0, os.path.abspath(host))
    import odin_deployment_executor as executor  # noqa: E402

    original = executor.Campaign.run
    state = {"written": False}

    def run_and_keep(self):
        original(self)
        if state["written"] or self.quiet:
            return
        state["written"] = True
        passes = {f"{row['sample']}/{row['core']}": {
            "device_cycles": int(row["device_cycles"]), "capture_events": int(row["capture_events"]),
            "stimulus_words": int(row["stimulus_words"]), "fabric_core": int(row["fabric_core"]),
            "census": row["census"], "run_s": float(row["run_s"]), "pass_total_s": float(row["pass_total_s"]),
            "transcode_s": float(row["transcode_s"]), "decode_s": float(row["decode_s"])}
            for row in self.pass_rows}
        dump = {
            "bundle": self.document["name"], "bundle_self_hash": self.document["self_hash"],
            "samples": [int(s) for s in self.samples], "pass_order": [int(c) for c in self.document["pass_order"]],
            "placement": {str(k): int(v) for k, v in self.placement.items()},
            "outputs": {str(s): {str(c): [list(map(int, r)) for r in rows] for c, rows in cores.items()}
                        for s, cores in self.outputs.items()},
            "windows": {str(s): {str(c): list(map(int, w)) for c, w in cores.items()}
                        for s, cores in self.windows.items()},
            "passes": passes,
            "certificates": {"total": len(self.certificates),
                             "failed": sum(1 for c in self.certificates if not c["passed"])},
        }
        with open(target, "w") as handle:
            json.dump(dump, handle)
        print(f"[certified-dump] wrote {target}: {len(passes)} passes")

    executor.Campaign.run = run_and_keep
    sys.argv = [os.path.join(host, "odin_deployment_executor.py")] + argv
    return executor.main(argv)


if __name__ == "__main__":
    sys.exit(main())
