""
import os, subprocess, sys, time; from pathlib import Path
H = Path(__file__).resolve().parent; runs = [(s, c) for s in (0, 1, 2) for c in ("neurram", "hermes_64")]; live, waiting, bad = {}, list(runs), 0; free = [3, 3, 2]
def go(name, card, args):
    f = open(H / "logs" / f"{name}.txt", "a"); p = subprocess.Popen([str(H / "trun.sh"), *args], cwd=H, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "CARD": str(card)}, start_new_session=True)
    open(H / "logs/pids.txt", "a").write(f"{time.strftime('%F %T')} {name} pid {p.pid} card {card}\n"); return p
while waiting or live:
    for k, (p, card, step) in list(live.items()):
        if p.poll() is None: continue
        s, c = k; print(time.strftime("%H:%M:%S"), step, c, s, "exit", p.returncode, flush=True); del live[k]
        if p.returncode == 0 and step == "train": live[k] = (go(f"export_{c}.s{s}", card, ["deploy/export_net.py", str(s), f"train/runs/stored.{c}.s{s}/final.pt", f"nets/tuned.{c}.s{s}.pt"]), card, "export")
        else: free.append(card); bad += p.returncode != 0
    while free and waiting: (s, c), card = waiting.pop(0), free.pop(0); live[(s, c)] = (go(f"train_{c}.s{s}", card, ["train/run_one.py", str(s), "stored", c, "0.06"]), card, "train"); time.sleep(3)
    time.sleep(1)
print("training queue done, failures", bad, flush=True); sys.exit(bad > 0)
