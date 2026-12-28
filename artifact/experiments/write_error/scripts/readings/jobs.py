""
import hashlib, json, os, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
args = [a for a in sys.argv[3:] if a != "--smoke"]; smoke = "--smoke" in sys.argv; record = sys.argv[2] == "true"
M, S, F, C = (1001, 24), (1, 128), (1, 32), (1, 10)
if smoke: M, S, F, C = (1001, 1), (1, 3), (1, 2), (1, 2)
ONE, EACH = ("B5L", "B5m", "W1", "W05"), ("B0", "B2", "L32", "B5"); AGED, SENSITIVE = "neurram_aged_1s", "neurram_aged"; FIRST = [["layer", 0]]
SECONDS = {"M": 20, "S": {"one": 9, "each": 13}, "C": 12, "Z": 60}
programs = ["n5/lib.py", "n5/run.py", "n5/compare.py", "n5/tuned_program.py", "n5/train512.pt"]; own = hashlib.sha256(b"".join((HERE.parent / p).read_bytes() for p in programs)).hexdigest()
groups, compares = {}, []
def put(path, data): tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(data, indent=1)); os.replace(tmp, path)


def add(stage, net, file, plan, id, **spec):
    g = groups.setdefault(f"{net}.{plan}" + ("" if stage == 1 or plan not in ("B5L", "B5m", "B0") else f".stage{stage}"),
                          dict(net=net, plan=plan, stage=stage, **({} if file is None else dict(file=file, file_sha256=hashlib.sha256(Path(file).read_bytes()).hexdigest())), jobs=[]))
    g["stage"] = min(g["stage"], stage)
    j = dict(id=id, **spec); j["key"] = hashlib.sha256(json.dumps([own, g.get("file_sha256"), plan, j, record]).encode()).hexdigest()[:16]; g["jobs"].append(j)


def coupled(stage, net, file, curve, bits, plans):
    ids = [f"C:{net}:{curve}:{bits}:{p}" for p in plans]; compares.append(ids)
    for p, i in zip(plans, ids): add(stage, net, file, p, i, kind="C", curve=curve, bits=bits, first=C[0], count=C[1])


def readings(net, file, curves, form):
    full, rises, mean = form == "full", "neurram" in curves, dict(kind="M", first=M[0], count=M[1]); spread, few = dict(kind="S", first=S[0], count=S[1]), dict(kind="S", first=F[0], count=F[1])
    a = lambda stage, plan, id, **k: add(stage, net, file, plan, id, **k)
    a(1, "B5L", f"Z:{net}:B5L", kind="Z")
    for c in curves: a(1, "B5L", f"M:{net}:{c}:B5L", curve=c, **mean)
    if form == "control": return
    for p in ("B5m", "B0"): a(1, p, f"Z:{net}:{p}", kind="Z")
    for c in curves:
        a(1, "B5L", f"S:{net}:{c}:B5L", curve=c, **spread); a(1, "B0", f"S:{net}:{c}:B0", curve=c, **spread)
        coupled(1, net, file, c, 0, ONE if full and not smoke else ("B5L", "B5m"))
        if full: a(1, "B5L", f"M:{net}:{c}:first:B5L", curve=c, exact_layers=FIRST, **mean)
    if rises and (full or net.startswith("as_trained")):
        for p in ("B5L", "B5m"): a(1, p, f"M:{net}:{AGED}:{p}", curve=AGED, **mean)
        if full: a(1, "B5L", f"M:{net}:{SENSITIVE}:B5L", curve=SENSITIVE, **mean)
        a(2, "B3", f"Z:{net}:B3", kind="Z")
        for c in ("neurram", AGED) + ((SENSITIVE,) if full else ()): a(2, "B3", f"S:{net}:{c}:B3", curve=c, **few)
    if full:
        for c in curves: a(1, "B5m", f"M:{net}:{c}:B5m", curve=c, **mean)
        for p in ONE[2:] + EACH[1:]:
            stage = 2 if p == "B2" else 3 if p in ("L32", "B5") and net != "deployed" else 1
            if smoke and p != "W1": continue
            a(stage, p, f"Z:{net}:{p}", kind="Z")
            for c in curves: a(stage, p, f"M:{net}:{c}:{p}", curve=c, **mean) if p in ONE else a(stage, p, f"S:{net}:{c}:{p}", curve=c, **few)
    for c in curves: coupled(4, net, file, c, 6, ("B5L", "B5m"))


readings("deployed", None, ("neurram", "hermes_64") if not smoke else ("neurram",), "full")
for a in args:
    label, file, curve, form = re.fullmatch(r"([^=]+)=(.+)@(neurram|hermes_64|both)(:full|:main|:control)?", a).groups(); readings(label, str(Path(file).resolve()), ("neurram", "hermes_64") if curve == "both" else (curve,), (form or ":full")[1:])
out = Path(sys.argv[1]).resolve(); spec = out.with_name(out.stem + "_groups.json"); put(spec, dict(record=record, groups=groups)); jobs = []
sec = lambda j, p: 35 + (SECONDS["Z"] if j["kind"] == "Z" else j["count"] * (SECONDS[j["kind"]] if j["kind"] != "S" else SECONDS["S"]["one" if p in ONE else "each"]))
for n, g in groups.items():
    rows = [f"{{OUT}}/rows/{j['id'].replace(':', '__')}.json" for j in g["jobs"]]; one = g["plan"] in ONE
    jobs.append(dict(id=f"run:{n}", argv=["n5/run.py", str(spec), n, "{OUT}", "{DEVICE}"], cpu=2, mem_gb=10 if one else 18, gpu_gb=13.5 if not one else 6.5 if g["plan"][:2] == "B5" and g["stage"] < 4 else 8, est_s=60 + sum(sec(j, g["plan"]) for j in g["jobs"]), stage=g["stage"], needs=[], reads=[g["file"]] if "file" in g else [], writes=rows, inside=[j["key"] for j in g["jobs"]]))
row_of = {j["id"]: n for n, g in groups.items() for j in g["jobs"]}
for ids in compares:
    name = ids[0].rsplit(":", 1)[0].split(":", 1)[1]
    jobs.append(dict(id=f"compare:{name}", argv=["n5/compare.py", "{OUT}/rows", f"{{OUT}}/rows/compare__{name.replace(':', '__')}.json", *ids], cpu=1, mem_gb=12, gpu_gb=0, est_s=150, stage=0, needs=sorted({f"run:{row_of[i]}" for i in ids}), reads=[f"{{OUT}}/rows/{i.replace(':', '__')}.json" for i in ids], writes=[f"{{OUT}}/rows/compare__{name.replace(':', '__')}.json"]))
order = {"B5L": 0, "B5m": 1, "B0": 2}
jobs.sort(key=lambda j: (j["stage"], order.get(j["id"].rsplit(".stage")[0].rsplit(".", 1)[-1], 3), -j["est_s"]))
put(out, dict(record=record, programs=programs, jobs=jobs))
for s in (1, 2, 3, 4): print("stage", s, ":", sum(j["stage"] == s for j in jobs), "processes,", round(sum(j["est_s"] for j in jobs if j["stage"] == s) / 3600, 1), "hours one after another")
print(len(jobs), "processes,", sum(len(g["jobs"]) for g in groups.values()), "readings,", len(compares), "comparisons")
