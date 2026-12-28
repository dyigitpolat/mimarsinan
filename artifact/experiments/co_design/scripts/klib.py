""
import sys, os, json, time, math, traceback, importlib.util
from pathlib import Path
sys.dont_write_bytecode = True
RA = Path("records/research_artifacts")
TREE, KDIR = Path(os.environ["WT"]), Path(os.environ["K"]); OUT = Path(os.environ.get("OUT", KDIR / "out"))
ROOT = Path("records/revision"); FILL, BUD = ROOT / "filling_networks/price", ROOT / "replication_pricing"
ROW = RA / "12_tcad_readiness/e2e/routeb/rows_r20/C1.T-INT.b.B5L.256x64/config.json"
STUDY = "study:declared_read+edge_host"; KS = (1, 16, 64)
sys.path.append(str(FILL / "scripts"))


def load_w48():
    spec = importlib.util.spec_from_file_location("w48_pairs_ro", RA / "12_tcad_readiness/e2e/w48/w48_pairs.py")
    W = importlib.util.module_from_spec(spec); spec.loader.exec_module(W); own = W.Toolchain.__init__
    def init(self, tree):
        own(self, tree); import widths; m = self.members_mod; widths.install(m.screen_models, m.headline_models)
    W.Toolchain.__init__ = init
    return W


def buf_e45(b):
    ""
    r = [(8192, 1.25), (32768, 2.5), (1048576, 12.5)]
    if b <= r[0][0]: return 1.25
    for (a, x), (c, y) in zip(r, r[1:]):
        if b <= c: return x * (b / a) ** (math.log(y / x) / math.log(c / a))
    return 12.5


def commit():
    import subprocess
    try: return subprocess.run(["git", "-C", str(TREE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception: return "?"


class Pricer:
    def __init__(s, arch):
        import widths
        from mimarsinan.deployment_record.platform_physics.hosts.store import store_block
        from mimarsinan.deployment_record.platform_physics.store_devices import StoreDevices
        from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks
        s.W = load_w48(); s.tc = s.W.Toolchain(TREE); s.arch = arch; depth, w = arch.split("-"); s.width = widths.width_of(w)
        s.net = s.tc.network(depth, s.width); s.cen = {}; s.host = s.tc.host_block()["host"]; s.merge = merge_override_blocks
        dev = lambda n: store_block("chip", "the chip's own DDR4, its devices declared", devices=StoreDevices("ddr4_2400_x16", n))
        s.store = {"undeclared": None, "one": dev(1), "eight": dev(8), "none": store_block("none", "the chip holds every weight and keeps every value on chip")}

    def buffer_rows(s, buf):
        if buf in (8192, 32768, 1048576) or not buf: return None
        q = dict(nominal=buf_e45(buf), unit="pJ", evidence_kind="derived", citation="jouppi2021ten Table 2 p.3", derivation="45 nm SRAM rows, log-log interpolation at the declared capacity", note="B0")
        return {"e_carry_buffer_per_byte": q}

    def platform(s, chip, store, cores, k, decl, buf, row=ROW, tile="study_compass"):
        if chip == "study":
            blocks = {}
            if s.buffer_rows(buf): blocks["b0_buffer"] = s.buffer_rows(buf)
            if s.store[store] is not None: blocks["store"] = s.store[store]
            return s.tc.priced_point(row, STUDY, tile, cores=cores, k=k, declare=decl, **({"chip_rows": blocks} if blocks else {}))
        blocks = {} if store == "nohost" else {"host": s.host}
        if store == "own": blocks["store"] = s.store["one"]
        return s.tc.platform(row, cores=cores, k=k, declare=decl, overrides=s.merge(blocks) if blocks else None)

    def price(s, keys, variants, cores=242, neurons=64, ks=KS, budget=900.0, axons=256, row=ROW, tile="study_compass"):
        ""
        t0 = time.time(); W, tc = s.W, s.tc; C = [{"count": cores, "has_bias": True, "max_axons": axons, "max_neurons": neurons}]; decl = dict(keys); decl.setdefault("carry_input_slots", 16)
        rec = dict(arch=s.arch, cores=cores, neurons=neurons, keys=keys, k={})
        try:
            row = Path(row); base = tc.platform(row, cores=C, declare=decl); g = (axons, neurons, str(row), bool(decl.get("reduction_core_banks")))
            if g not in s.cen: cen = tc.LD.shape_census(s.net, base); s.cen[g] = (cen, tc.LD.packed_tiles(cen, base))
            cen, tiles = s.cen[g]; sch, mark = tc.schedule(s.net, cen, base, tiles, budget)
            if sch is None or sch.refusal is not None: rec["refusal"] = str(mark or sch.refusal)[:700]; return rec
            buf = int(base.get("carry_buffer_bytes") or 0)
            for chip, store in variants:
                for k in ks:
                    key = f"{chip}|{store}|{k}"
                    try: pl = s.platform(chip, store, C, k, decl, buf, row, tile)
                    except Exception as x: rec["k"][key] = dict(refusal=f"{type(x).__name__}: {x}"[:500]); continue
                    pr, m = tc.price_candidate(s.net, cen, sch, pl, budget)
                    if pr is None: rec["k"][key] = dict(refusal=str(m)[:500]); continue
                    rec["k"][key] = fields(W, tc, sch, pl, pr)
            c = sch.facts.carry or {}; bits = int(base.get("activation_bits") or 4)
            rec["carry"] = {a: int(v) for a, v in c.items() if isinstance(v, (int, float))}; rec["peak_B"] = math.ceil(rec["carry"].get("onchip_peak_live_elements", 0) * bits / 8); rec["steps"] = sch.facts.latency_steps
        except BaseException as x:
            if isinstance(x, KeyboardInterrupt): raise
            rec["error"] = f"{type(x).__name__}: {x}"[:900]; rec["tb"] = traceback.format_exc()[-1500:]
        rec["wall"] = round(time.time() - t0, 2); return rec


def fields(W, tc, sch, pl, pr):
    a = W.candidate_axes(pr); st = tc.store_traffic(sch, pl, pr); law = pr.write_law or {}; t = law.get("terms") or {}; us = lambda v: v and [x * 1e6 for x in v]; uj = lambda v: v and [x * 1e3 for x in v]
    return dict(t_us=us(t.get("e2e_latency_s")), e_uJ=uj(t.get("energy_per_inference_mj")), refused={n: str(v)[:300] for n, v in (law.get("refusals") or {}).items() if n in ("e2e_latency_s", "energy_per_inference_mj")},
                parts_uJ={n[7:-3]: uj(v) for n, v in t.items() if n.startswith("energy_") and n.endswith("_mj") and v and n != "energy_per_inference_mj"},
                parts_us={n[8:-2]: us(v) for n, v in t.items() if n.startswith("latency_") and n.endswith("_s") and v}, area_mm2=a.get("chip_area_mm2"), area_refused=a.get("chip_area_mm2_refusal"), fixed_mm2=tc.fixed_area_mm2(pl),
                carry_in=st.get("carry_in_bytes"), carry_out=st.get("carry_out_bytes"), write_B=st.get("write_payload_bytes"), passes=a["passes"], written=a["written_passes"],
                life_h=t.get("lifetime_hours"), min_batch=getattr(pr, "min_batch", None) if isinstance(getattr(pr, "min_batch", None), dict) else None)
