import json, sys; from pathlib import Path
D = Path("records/revision/per_event_verification/fpga"); rows = []
for line in (D / "jobs.tsv").read_text().splitlines():
    n = line.split("\t")[0]; f = D / sys.argv[1] / n / "verdict.json"
    if not f.exists(): print(f"{n:18} NO VERDICT"); continue
    d = json.loads(f.read_text()); b = d.get("bundle") or {}; p = d.get("recorded_program") or {}
    print(f"{n:18} every input {str(d.get('verified_for_every_input')):5} cores {d['cores']:3} {str(d['geometry']):16} T {b.get('T')} membrane {(b.get('chip') or {}).get('membrane_bits')} bits, events/step <= {d.get('events_per_step')}, reads {d.get('reads')}, kernel points {d.get('kernel_points')}, check {d['check_seconds']} s, program equal {p.get('equal')} ({p.get('count')}) routes {b.get('routes')} digest {d['digest'][:12]}", d.get("open") or "", d.get("findings") or "", p.get("differences") or "")
