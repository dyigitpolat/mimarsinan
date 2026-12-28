""
import json, sys, os, math, re
from pathlib import Path
WT = Path("/work/worktrees/frozen-rc3/src/mimarsinan"); T, P = WT / "mapping/platform/targets", WT / "deployment_record/platform_physics/profiles"; O = Path(sys.argv[1]); J = lambda p: json.loads(Path(p).read_text())
sys.path.insert(0, str(WT.parent)); from mimarsinan.mapping.platform import imc_platforms_literature as lit
import mimarsinan.mapping.platform.imc_platforms as imc
BIB = {"frenkel2019odin": "frenkel2018a"}; HAVE = set(re.findall(r"@\w+\{([^,]+),", Path("/work/research/tcad_paper/references.bib").read_text()))
ORDER = [("sram_cim_macro", "SRAM macro", "jiang2023a"), ("neurram", "NeuRRAM", "wan2022a"), ("hermes_64", "HERMES-64", "gallo2022a"), ("generic_estimated_22nm", "Generic 22\\,nm SRAM", None), ("isaac_like", "ISAAC-like", "shafiee2016isaac"), ("study_compass", "COMPASS-geometry", "park2025compass"),
         ("study_isaac_like", "ISAAC-like (SRAM)", "shafiee2016isaac"), ("study_vr_like", "Multi-bit cell", None), ("truenorth", "TrueNorth", "akopyan2015truenorth"), ("loihi", "Loihi", "davies2018loihi"), ("odin", "ODIN", "frenkel2018a")]
def geo(t):
    g = t["geometry"]
    if isinstance(g, dict): return dict(cores=g["cores"], weight_bits=g.get("weight_bits"))
    for m in (imc, lit):
        for v in vars(m).values():
            for x in (v.values() if isinstance(v, dict) else v if isinstance(v, (list, tuple)) else [v]):
                if getattr(x, "name", None) == g: return dict(cores=[c if isinstance(c, dict) else c.__dict__ if hasattr(c, "__dict__") else dict(max_axons=c.max_axons, max_neurons=c.max_neurons, count=c.count) for c in x.cores], weight_bits=getattr(x, "weight_bits", None))
    raise SystemExit(f"geometry {g} not found")
def num(v):
    if v is None: return "?"
    if v >= 1e5: e = math.floor(math.log10(v) + 1e-9); m = v / 10 ** e; return f"$10^{{{e}}}$" if abs(m - 1) < 1e-6 else f"${m:.1f}\\times10^{{{e}}}$"
    s = f"{v:.3g}"; return f"{float(s):,.0f}" if float(s) >= 1000 else s
def band(c, unit=1.0): n = c["nominal"] * unit; lo, hi = c.get("low"), c.get("high"); return num(n) if lo is None or (lo == c["nominal"] == hi) else f"{num(n)} ({num(lo * unit)} to {num(hi * unit)})"
rows, tex, used = [], [], []
def src(*cs):
    k = []
    for c in cs:
        for x in re.findall(r"[a-z]+20\d\d[a-z0-9]*", (c or {}).get("citation") or ""):
            x = BIB.get(x, x); k += [x] if x not in k else []
    return k
for i, name, cite in ORDER:
    t, p = J(T / f"{i}.json"), J(P / f"{i}.json"); c, g, v = p["constants"], geo(t), p["validity"]; core = g["cores"][0]; core = {k: core.get(k) for k in ("max_axons", "max_neurons", "count")}; cb = v["geometry"].get("cell_bits"); r = dict(id=i, name=name, node_nm=v["technology_node_nm"], cores=core["count"], rows=core["max_axons"], columns=core["max_neurons"], stored_bits_per_position=cb)
    E = c.get("endurance_cycles"); pulses = c.get("pulses_per_write")
    if "t_write_setup_per_event" in c:
        s, u, n = c["t_write_setup_per_event"], c["t_write_per_unit"], c["write_verify_iterations"]; b = {e: s[e] + u[e] * n[e] for e in ("low", "nominal", "high")}; unit, wt, ws = "core$^{\\mathrm{b}}$", band(dict(b)) + " ms", (s, u, n); r["write_ns_per_weight"] = b["nominal"] * 1e6 / (core["max_axons"] * core["max_neurons"])
    elif "t_write_per_unit" in c:
        u, n = c["t_write_per_unit"], c.get("write_verify_iterations", dict(nominal=1.0)); f = {"us": 1.0, "ns": 1.0, "ms": 1.0}[u["unit"]]; b = {e: u[e] * n.get(e, n["nominal"]) * f for e in ("low", "nominal", "high")}; unit, wt, ws = "cell", band(b) + (" $\\mu$s" if u["unit"] == "us" else " " + u["unit"]), (u, n); r["write_ns_per_weight"] = b["nominal"] * {"us": 1e3, "ns": 1.0}[u["unit"]]
    elif "t_program_per_byte" in c: u = c["t_program_per_byte"]; unit, wt, ws = "byte", band(u) + " ns", (u,); r["write_ns_per_byte"] = u["nominal"]
    else: u = c["t_core_program"]; unit, wt, ws = "core", band(u) + " ms", (u,)
    st = p.get("backing_store"); store = "DDR4" if st and "chip" in st else "host" if st and "host" in st else "--"; bufs = [x["bytes"] for x in (p.get("carry_buffer") or {}).get("rows", [])]
    if "t_cycle" in c: q = c["t_cycle"]; cyc = band(q) + " " + {"us": "$\\mu$s", "ns": "ns"}[q["unit"]]
    else: q = c["t_synaptic_op"]; cyc = band(q) + " ns"
    keys = src(*ws, c.get("t_cycle") or c.get("t_synaptic_op"), E, pulses); r.update(write_unit=unit, write_time=wt, pulses=pulses and [pulses.get("low"), pulses["nominal"], pulses.get("high")], endurance=E and [E.get("low"), E["nominal"], E.get("high")], store=store, buffer_bytes=bufs, step=cyc, sources=keys, sources_missing_in_bib=[k for k in keys if k not in HAVE], count_is_a_default=i.startswith(("generic", "study")))
    rows.append(r); used += keys
    e_txt = "--" if not E else num(E["nominal"]) if E.get("low") in (None, E["nominal"]) and E.get("high") in (None, E["nominal"]) else f"{num(E['low'])} to {num(E['high'])}"; p_txt = "--" if not pulses else band(pulses)
    cores = f"{core['count']:,}" + ("$^{\\mathrm{a}}$" if r["count_is_a_default"] else ""); cite_txt = ",".join(dict.fromkeys([k for k in ([cite] if cite else []) + keys if k in HAVE]))
    tex.append(f"{name} & {num(v['technology_node_nm'])} & {cores} of {core['max_axons']}$\\times${core['max_neurons']:,} & {cb} & {cyc} & {unit} & {wt} & {p_txt} & {e_txt} & {store} & {'yes' if bufs else '--'} & {chr(92) + 'cite{' + cite_txt + '}' if cite_txt else '--'}\\\\")
head = r"""% generated by cost_analyses/scripts/item3.py from the chip descriptions of the frozen tree (tag tcad-rework-freeze-rc3)
\begin{table*}[tp]
\caption{Constants of the Chip Descriptions, Nominal Value and Range}
\label{supp:tab:chipconstants}
\centering\scriptsize\setlength{\tabcolsep}{1.4pt}
\begin{tabular}{@{}lrlrlllllllp{1.5cm}@{}}
\toprule
Chip & Node & Cores & Bits & Step & Write unit & Write time & Pulses & Endurance & Store & Buffer & Sources\\
 & (nm) & (rows $\times$ columns) & each & & & & per write & (cycles) & & & \\
\midrule
"""
foot = r"""\bottomrule
\end{tabular}
\par\smallskip
\parbox{\textwidth}{\footnotesize Columns count stored values, and the next column gives the bits of each. A 4-bit weight takes two cells on NeuRRAM and one on HERMES-64, a 16-bit weight eight cells on ISAAC-like. A core of the COMPASS-geometry study has 256 $\times$ 256 one-bit cells, four per weight. TrueNorth's one-bit synapses select one of four 9-bit weights per neuron. A step is one matrix-vector product, on spiking chips one time step. On ODIN it is one synaptic event. The write unit is written one after another over the whole chip. $^{\mathrm{a}}$Default count. The comparisons set the number of cores.
Store: DDR4 is the chip's own memory with a rate of 36\,GB/s, or 4.5\,GB/s where we state one device. Buffer: an on-chip buffer of 8, 32 or 1,024\,KB can be declared. $^{\mathrm{b}}$32 cells at once.
Where a source states no weight store, it is host memory over the host link (one DDR4 device for the SRAM macro). NeuRRAM's write is transferred to ISAAC-like, whose source publishes none.
The configuration ports of Loihi and ISAAC-like are scaled from TrueNorth and the generic chip.}
\end{table*}
"""
O.mkdir(parents=True, exist_ok=True); (O / "chips_table.tex").write_text(head + "\n".join(tex) + "\n" + foot); [print(x) for x in tex]

c = J(P / "study_compass.json"); k = c["constants"]; d = J(WT / "deployment_record/platform_physics/store_devices/ddr4_2400_x16.json")["rows"]; a = J("records/revision/cost_analyses/out/area_parts.json")["study constants"]; tile = k["area_per_cell"]["nominal"] * 16384 + k["area_per_neuron_logic"]["nominal"] * 64
L = [("Core", "256 inputs $\\times$ 64 outputs of 4-bit weights in 256 $\\times$ 256 one-bit SRAM cells, exact digital accumulation", "park2025compass"), ("Step", f"{k['t_cycle']['nominal']:.1f}\\,ns (8 cycles for 8 input bits at 91\\,MHz, low {k['t_cycle']['low']:.1f}\\,ns at 1.5\\,GHz)", "jiang2023a"), ("Pass barrier", f"{k['t_sync_barrier']['nominal']:.0f}\\,ns ({k['t_sync_barrier']['low']:.0f} to {k['t_sync_barrier']['high']:,.0f}\\,ns)", "davies2018loihi"),
     ("Multiply-accumulate", f"{k['e_mac']['nominal'] * 1e3:.0f}\\,fJ, a 16\\,nm SRAM macro scaled to 4-bit weights and 8-bit inputs", "jiang2023a"), ("Write port", f"{k['t_program_per_byte']['nominal']:.2f}\\,ns per byte, one row of 32 bytes per cycle at 91\\,MHz (2.9\\,GB/s), low {k['t_program_per_byte']['low']:.3f}\\,ns", "jiang2023a,wang2020shuhai"), ("Cell write", f"{k['e_write_per_cell']['nominal']:.0f}\\,fJ per 4-bit weight (to {k['e_write_per_cell']['high']:.0f}\\,fJ), one pulse, $10^{{16}}$ cycles", "jiang2023a,ielmini2018inmemory"),
     ("DRAM", f"one 16\\,Gb DDR4-2400 device: {1 / d['time_per_byte']['nominal']:.1f}\\,GB/s, {d['self_refresh']['nominal']:.0f}\\,mW in self refresh ({d['self_refresh']['low']} to {d['self_refresh']['high']}), {d['active']['nominal']:.0f}\\,mW active and {d['port_active']['nominal']:.0f}\\,mW for its port, {k['e_dma_per_byte']['nominal']:.1f}\\,pJ per byte", "wang2020shuhai,jouppi2021ten"), ("Buffer", "32\\,KB on chip, 2.5\\,pJ per byte", "jouppi2021ten"),
     ("Static power", f"{k['p_static_per_core']['nominal']:.0f}\\,$\\mu$W per core ({k['p_static_per_core']['low']:.0f} to {k['p_static_per_core']['high']:,.0f}), {k['p_static_global']['nominal']:.0f}\\,mW per chip ({k['p_static_global']['low']} to {k['p_static_global']['high']:.0f})", None),
     ("Area", f"{33.23666180000001 / 242:.3f}\\,mm$^2$ per core: {tile / 1e6:.4f} for the array with its logic, from our routed layout in the open 45\\,nm NanGate library with modeled SRAM macros, {a['area_per_lane']['nominal'] / 1e6:.4f} for the output stage, and its share of the routers and the buffer", None)]
(O / "table6_chip.tex").write_text("% generated by cost_analyses/scripts/item3.py\n\\begin{table}[tp]\n\\caption{The Chip of the Equal-Area Comparison}\n\\label{supp:tab:samechip}\n\\centering\\footnotesize\n\\begin{tabular}{@{}lp{0.52\\columnwidth}l@{}}\n\\toprule\nPart & Nominal value (range) & Source\\\\\n\\midrule\n" + "\n".join(f"{n} & {v} & {chr(92) + 'cite{' + s + '}' if s else 'estimate'}\\\\" for n, v, s in L) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"); print(); [print(x) for x in L]
json.dump(dict(chips=rows, table_vi_chip=[dict(part=n, value=v, source=s) for n, v, s in L], cited=sorted(set(used)), missing_in_bibliography=sorted({x for r in rows for x in r["sources_missing_in_bib"]}), tile_um2=tile), open(O / "chips_table.json", "w"), indent=1); print(sorted({x for r in rows for x in r["sources_missing_in_bib"]}))
