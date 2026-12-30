""
import sys, json, subprocess, os
from pathlib import Path
D = Path(os.environ["PBEST"]) / "out/struct"; arch, Ns = sys.argv[1], sorted(map(int, sys.argv[2].split(","))); f = D / f"{arch}.json"; load = lambda: json.loads(f.read_text()) if f.exists() else {}
def get(ns):
    ns = [n for n in ns if str(n) not in load()]
    if ns: subprocess.run([sys.executable, "-B", os.environ["PBEST"] + "/scripts/extract2.py", arch, ",".join(map(str, ns))], check=True, stdout=subprocess.DEVNULL)
get([Ns[0], Ns[-1]]); todo = [(0, len(Ns) - 1)]
while todo:
    i, j = todo.pop(); m = load()
    if j - i < 2: continue
    if m[str(Ns[i])] == m[str(Ns[j])]: m.update({str(n): m[str(Ns[i])] for n in Ns[i:j + 1]}); f.write_text(json.dumps(m)); continue
    k = (i + j) // 2; get([Ns[k]]); todo += [(i, k), (k, j)]
m = load(); print(arch, [(min(n for n in Ns if m[str(n)] == d), max(n for n in Ns if m[str(n)] == d), d) for d in dict.fromkeys(m[str(n)] for n in Ns)])
