""
from __future__ import annotations

import math


CONSTANTS = {
    "clock_hz": {"value": 100e6, "source": "every ODIN build so far and wave 1 run the kernel at 100 MHz "
                 "(submit_build.sh default; survey and route D reports, io_clk_freerun_00_clk_p 10.000 ns)"},

    "stock_law": {"sweep": 512, "h_in": 7, "h_out": 12, "t_clear_per_op": 172, "clear_words_per_op": 4,
                  "c0": 219, "as_run_load": 6345252,
                  "source": "card_existing timing_law.json constants 'stock' (published core)"},
    "gen_law": {"h_in": 14, "h_out": 8, "c0_at_1290_clear_words": 1904, "cycles_per_config_word": 1.4,
                "source": "card_existing timing_law.json constants 'wide' (generated 1,024 x 256 core): h_in 14, "
                          "h_out 8, per-pass constant 1,904 with a CLEAR of 1,290 words; as-run load 460,558 cycles "
                          "for 328,971 program words = 1.40 cycles per configuration word. Sweep = n cycles per "
                          "event (odin_gen_core.v S_SWEEP advances one neuron per enabled cycle). For other n the "
                          "per-pass constant is 1,904 - 1.4 x 1,290 + 1.4 x CLEAR words (CLEAR = 5 n + 10 words, "
                          "bundle clear_prefix), an extrapolation this item tests"},
    "gen_program_wall_cycles_per_word": {"value": 2.77, "source": "wide core, card records session_03: programming "
                                         "run_s 9.1 ms for 328,971 words (device 460,558 cycles + 4.5 ms stall "
                                         "waiting for the stream)"},


    "server_host": {
        "stock": {"a_ms": 2.121, "b_us_per_word": 0.964, "c_us_per_event": 1.702},
        "gen1024": {"a_ms": 5.033, "b_us_per_word": 0.778, "c_us_per_event": 1.960},
        "executor_overhead_ms_per_pass": 0.8,
        "as_run_extra_ms": {"stock_per_147565_words": 0.65, "gen_per_328971_words": 5.1, "gen_stall_cycles_per_word": 1.37},
        "program_once_ms": {"stock": 64.3, "gen_fixed": 0.6},
        "source": "least squares on 14,464 stock and 3,200 wide resident passes of card_existing runs session_04, session_05, "
                  "session_03 (this item's scripts/fit_server_host.py); executor overhead = time per inference minus "
                  "(passes + programming) per pass on the same runs (0.6 to 1.1 ms); program_once medians of "
                  "core_program_s (stock 64.3 ms, wide 9.7 ms = 2.77 cycles/word + 0.6 ms)"},

    "jetson": {"t_host_op_overhead_us": 0.273106, "t_link_transfer_us": 0.9, "t_link_per_byte_ns": 0.302084,
               "t_host_mem_per_byte_ns": 0.0189515, "host_macs_per_s": 12.0832e9, "p_host_w": 11.01, "p_host_idle_w": 5.685,
               "e_link_per_byte_pj": 18.6567, "e_host_mem_per_byte_pj": 174.7,
               "source": "deploy-opt src/mimarsinan/deployment_record/platform_physics/hosts/jetson_orin_nano_8gb.json "
                         "(15W mode, nominal corner); one host op (the pass's launch) per pass, one transfer each "
                         "way, 4 bytes per stimulus word and per capture event, energy = (p_host - p_host_idle) x "
                         "host time + (e_link + e_host_mem) x bytes, the toolchain's attribution rule"},
    "card_power_w": {"value": 18.45, "band": [18.1, 18.8],
                     "source": "board power by xrt-smi on card 1 and card 0: 18.22-18.24 W (wide NC1), 18.32-18.34 W "
                               "(stock NC4), 18.50-18.51 W (stock NC1, card 0), 18.66-18.67 W (seven units, idle and "
                               "running); running never resolved above idle (card_power_wide, card_power_multicore, "
                               "card_existing Result 2)"},

    "device": {"lut": 1303680, "ff": 2607360, "bram_tiles": 2016,
               "slr": {"SLR0": {"lut": 439680, "bram": 672, "shell_lut": 38576, "shell_bram": 58},
                       "SLR1": {"lut": 432000, "bram": 672, "shell_lut": 58364, "shell_bram": 100},
                       "SLR2": {"lut": 431680, "bram": 672, "shell_lut": 25388, "shell_bram": 40}},
               "shell_total": {"lut": 122061, "ff": 165374, "bram": 198},
               "cap": 0.70,
               "source": "xcu55c totals and SLR0 capacity/shell from TCAD multicore_fit.json (NC 2 routed: home SLR0 "
                         "used minus unit); SLR1/SLR2 shell LUT from route D r5 slr_util (no kernel there); SLR1/2 shell "
                         "BRAM split of the 140 non-SLR0 shell tiles is an assumption; cap 0.70 per SLR = the earlier "
                         "fit's rule"},
    "stock_unit": {"base": {"lut": 934, "ff": 961, "bram": 15.5}, "per_core": {"lut": 4881, "ff": 4353.5, "bram": 9.5},
                   "source": "routed units of survey builds S1-NC2 (10,696 LUT, 9,668 FF, 34.5 tiles) and S1-NC4 "
                             "(20,459, 18,375, 53.5), the same overlay as wave 1's stock builds (collection.md T1)"},
    "gen_unit": {"base": {"lut": 833, "ff": 632, "bram": 15.5}, "kernel_per_core": {"lut": 248, "ff": 380},
                 "source": "routed units of survey S2-NC2 (23,829 LUT, 9,725 FF, 132.5 tiles) and S2-NC4 (46,825, "
                           "18,818, 249.5): base = unit minus NC x per-core; kernel-per-core = in-kernel per-core "
                           "(11,498 LUT, 4,546 FF) minus the sweep's out-of-context core a1024_n256_w8 (11,250, 4,166)"},
}


def gen_core_bram(a, n, w):
    bits = a * n * w
    tiles = max(0.5, bits / 32768.0)
    if n >= 256:
        tiles += 0.5
    return tiles


def gen_core_ff(n):
    return 16.3 * n + 15


def gen_core_lut(n, sweep_points=None, a=None, w=None):
    ""
    if sweep_points:
        exact = [p for p in sweep_points if p.get("lut") and p["axons"] == a and p["neurons"] == n
                 and p["weight_bits"] == w and p.get("membrane_bits", 16) == 16]
        if exact:
            return float(exact[0]["lut"]), "sweep point"
        same_n = [p["lut"] for p in sweep_points if p.get("lut") and p["neurons"] == n and p.get("membrane_bits", 16) == 16]
        if same_n:
            return sum(same_n) / len(same_n), f"mean of {len(same_n)} sweep points at n={n}"

    return 860.0 * (n / 32.0) ** 1.254, "power law in n (n=32 860, n=512 27,900)"


GEN_IN_KERNEL_V2 = {
    "bits_per_tile": 36864, "kernel_per_core": {"lut": 93, "ff": 120},
    "source": "v2, learned from small_ce_nc16's routed report (unit 29,042 LUT, 19,436 FF, 247.5 tiles for "
              "16 cores of 1,024 x 64 x 8): a core's synapse memory packs 36 Kbit per tile (14.5 tiles for 512 Kbit; "
              "the gated wide kernel's 58.5 for 2 Mbit agrees), and the kernel adds 93 LUT and 120 FF per core over "
              "the out-of-context core (not 248 and 380)"}


def gen_core_bram_v2(a, n, w):
    bits = a * n * w
    return max(0.5, math.ceil(2 * bits / GEN_IN_KERNEL_V2["bits_per_tile"]) / 2.0)


def unit_resources(design, sweep_points=None):
    fam, nc = design["family"], design["cores_per_unit"]
    if design.get("resource_model") == "v2" and fam == "gen":
        a, n, w = design["axons"], design["neurons"], design["weight_bits"]
        lut, how = gen_core_lut(n, sweep_points, a, w)
        b, k = CONSTANTS["gen_unit"]["base"], GEN_IN_KERNEL_V2["kernel_per_core"]
        core = {"lut": lut + k["lut"], "ff": gen_core_ff(n) + k["ff"], "bram": gen_core_bram_v2(a, n, w)}
        return {key: b[key] + nc * core[key] for key in ("lut", "ff", "bram")}, how + " (v2 in-kernel law)"
    if fam == "stock":
        b, c = CONSTANTS["stock_unit"]["base"], CONSTANTS["stock_unit"]["per_core"]
        return {k: b[k] + nc * c[k] for k in ("lut", "ff", "bram")}, "stock unit law"
    a, n, w = design["axons"], design["neurons"], design["weight_bits"]
    lut, how = gen_core_lut(n, sweep_points, a, w)
    b, k = CONSTANTS["gen_unit"]["base"], CONSTANTS["gen_unit"]["kernel_per_core"]
    core = {"lut": lut + k["lut"], "ff": gen_core_ff(n) + k["ff"], "bram": gen_core_bram(a, n, w)}
    return {key: b[key] + nc * core[key] for key in ("lut", "ff", "bram")}, how


def fit_verdict(design, sweep_points=None):
    ""
    dev = CONSTANTS["device"]
    unit, how = unit_resources(design, sweep_points)
    units = design.get("units", 1)
    cap = dev["cap"]
    free = {s: {"lut": cap * v["lut"] - v["shell_lut"], "bram": cap * v["bram"] - v["shell_bram"]}
            for s, v in dev["slr"].items()}
    placement = {s: 0 for s in free}
    extra_used = {s: {"lut": 0.0, "bram": 0.0} for s in free}
    spans = set()
    split_unit = False
    for _ in range(units):
        for s in ("SLR0", "SLR1", "SLR2"):
            if free[s]["lut"] >= unit["lut"] and free[s]["bram"] >= unit["bram"]:
                free[s]["lut"] -= unit["lut"]
                free[s]["bram"] -= unit["bram"]
                placement[s] += 1
                break
        else:
            if design.get("resource_model") == "v2":


                need = dict(unit)
                for s_ in ("SLR0", "SLR1", "SLR2"):
                    if need["lut"] <= 0 and need["bram"] <= 0:
                        break
                    used = {kk: max(0.0, min(need[kk], free[s_][kk])) for kk in ("lut", "bram")}
                    if used["lut"] <= 0 and used["bram"] <= 0:
                        continue
                    for kk in ("lut", "bram"):
                        need[kk] -= used[kk]
                        free[s_][kk] -= used[kk]
                        extra_used[s_][kk] += used[kk]
                    spans.add(s_)
                if need["lut"] > 0 or need["bram"] > 0:
                    split_unit = True
            else:
                split_unit = True
    total = {k: units * unit[k] for k in unit}
    util = {s: {"lut": (dev["slr"][s]["shell_lut"] + placement[s] * unit["lut"] + extra_used[s]["lut"]) / dev["slr"][s]["lut"],
                "bram": (dev["slr"][s]["shell_bram"] + placement[s] * unit["bram"] + extra_used[s]["bram"]) / dev["slr"][s]["bram"]}
            for s in dev["slr"]}
    if spans:
        placement = dict(placement, spanning_unit_slrs=sorted(spans))
    fits = not split_unit
    return {"unit": unit, "total": total, "lut_source": how, "fits": fits, "placement": placement,
            "slr_utilization": util,
            "device_utilization": {"lut": (dev["shell_total"]["lut"] + total["lut"]) / dev["lut"],
                                   "ff": (dev["shell_total"]["ff"] + total["ff"]) / dev["ff"],
                                   "bram": (dev["shell_total"]["bram"] + total["bram"]) / dev["bram_tiles"]}}


def timing_verdict(design, fit, sweep_points=None):
    ""
    reasons = []
    p = 0.9
    if not fit["fits"]:
        return {"closes": False, "p_close": 0.05, "wns_kernel_ns": None, "reasons": ["does not fit under the SLR cap"]}
    if design["family"] == "stock":
        crossings = design.get("units", 1) * design["cores_per_unit"]


        p_cross = 0.97
        p = 0.95 * p_cross ** crossings
        reasons.append(f"{crossings} SCK crossings, each closing with p {p_cross} (survey overlay, D-1 class)")
    else:
        if design["neurons"] >= 512:
            p -= 0.05
            reasons.append("n = 512: out-of-context fmax 181-192 MHz, the slowest core of the sweep")
        reasons.append("clock enable instead of a gated clock (D-6 fixed)")
    if design.get("units", 1) > 10:
        p -= 0.10
        reasons.append(f"{design['units']} compute units: more than any closed build so far (10, route D)")
    slrs_used = sum(1 for k, v in fit["placement"].items() if k.startswith("SLR") and v) \
        + len(fit["placement"].get("spanning_unit_slrs", []))
    if slrs_used > 1 or (fit["placement"].get("SLR0", 0) == 0 and "SLR0" not in fit["placement"].get("spanning_unit_slrs", [])):
        p -= 0.15
        reasons.append("units outside SLR0 cross SLR boundaries to the shell")
    if max(u["lut"] for u in fit["slr_utilization"].values()) > 0.5:
        p -= 0.1
        reasons.append("an SLR above 50% LUT")
    p = max(0.05, min(0.95, p))
    return {"closes": p >= 0.5, "p_close": round(p, 2), "wns_kernel_ns": 0.10 if p >= 0.5 else -0.3,
            "wns_kernel_band_ns": [0.0, 0.6] if p >= 0.5 else [-2.0, 0.0], "wns_design_ns_if_closed": 0.003,
            "reasons": reasons}


def gen_c0(clear_words):
    g = CONSTANTS["gen_law"]
    return g["c0_at_1290_clear_words"] - g["cycles_per_config_word"] * 1290 + g["cycles_per_config_word"] * clear_words


def pass_cycles(family, neurons, census, capture_events, *, arm="resident", program_words=0):
    e_in = census["aer_spikes"] + census["aer_trefs"]
    if family == "stock":
        k = CONSTANTS["stock_law"]
        cyc = (e_in * (k["sweep"] + k["h_in"]) + capture_events * k["h_out"]
               + (census["clear_prefix_words"] // k["clear_words_per_op"]) * k["t_clear_per_op"]
               + census["wait_cycles"] + k["c0"])
        if arm == "as_run":
            cyc += k["as_run_load"]
        return cyc
    k = CONSTANTS["gen_law"]
    cyc = (e_in * (neurons + k["h_in"]) + capture_events * k["h_out"] + gen_c0(census["clear_prefix_words"])
           + census["wait_cycles"])
    if arm == "as_run":
        cyc += k["cycles_per_config_word"] * program_words
    return cyc


HOST_V2 = {"a0_ms_at_1024_axons": 4.452, "b_us_per_word": 0.789, "n_us_per_neuron": 3.036, "c_us_per_event": 1.623,
           "spread_overhead_ms_per_pass": 0.8, "as_run_stall_cycles_per_word": 1.37,
           "first_program_warmup_ms": 55.0,
           "source": "v2, fitted on the plain-executor passes of the runs of the builds run_session_01 "
                     "(n 64) and run_session_02 (n 512) and the K1 spread passes of run_session_03 (n 256): "
                     "4,736 passes; the decode of a pass folds every neuron of the core at every cycle (3.0 us per "
                     "neuron); the spread executor adds 0.8 ms per pass of level handoff, the plain executor none; as "
                     "run adds the program stream's stall and no other host time (scripts/fit_host_v2 in RUNLOG)"}


def server_host_pass_s_v2(axons, neurons, words, events, *, arm="resident", program_words=0, executor="plain"):
    h = HOST_V2
    a0 = h["a0_ms_at_1024_axons"] * (1.15 + 0.003792 * axons) / (1.15 + 0.003792 * 1024)
    t = (a0 * 1e-3 + h["b_us_per_word"] * 1e-6 * words + h["n_us_per_neuron"] * 1e-6 * neurons
         + h["c_us_per_event"] * 1e-6 * events)
    if executor == "spread":
        t += h["spread_overhead_ms_per_pass"] * 1e-3
    if arm == "as_run":
        t += h["as_run_stall_cycles_per_word"] * program_words / CONSTANTS["clock_hz"]["value"]
    return t


def server_host_pass_s(family, axons, words, events, *, arm="resident", program_words=0):
    h = CONSTANTS["server_host"]
    if family == "stock":
        c = h["stock"]
    else:
        c = dict(h["gen1024"])


        c["a_ms"] = 1.15 + 0.003792 * axons
    t = c["a_ms"] * 1e-3 + c["b_us_per_word"] * 1e-6 * words + c["c_us_per_event"] * 1e-6 * events
    t += h["executor_overhead_ms_per_pass"] * 1e-3
    if arm == "as_run":
        x = h["as_run_extra_ms"]
        if family == "stock":
            t += x["stock_per_147565_words"] * 1e-3 * program_words / 147565
        else:
            t += x["gen_per_328971_words"] * 1e-3 * program_words / 328971
            t += x["gen_stall_cycles_per_word"] * program_words / CONSTANTS["clock_hz"]["value"]
    return t


def server_program_once_s(family, program_words):
    h = CONSTANTS["server_host"]
    if family == "stock":
        return h["program_once_ms"]["stock"] * 1e-3
    return (CONSTANTS["gen_program_wall_cycles_per_word"]["value"] * program_words / CONSTANTS["clock_hz"]["value"]
            + h["program_once_ms"]["gen_fixed"] * 1e-3)


def jetson_pass(words, events, *, arm="resident", program_words=0):
    j = CONSTANTS["jetson"]
    nbytes = 4 * words + 4 * (events + 2)
    if arm == "as_run":
        nbytes += 4 * program_words
    t = (j["t_host_op_overhead_us"] * 1e-6 + 2 * j["t_link_transfer_us"] * 1e-6
         + nbytes * (j["t_link_per_byte_ns"] + j["t_host_mem_per_byte_ns"]) * 1e-9)
    e = (j["p_host_w"] - j["p_host_idle_w"]) * t + nbytes * (j["e_link_per_byte_pj"] + j["e_host_mem_per_byte_pj"]) * 1e-12
    return t, e


def jetson_program_once(program_words):
    j = CONSTANTS["jetson"]
    nbytes = 4 * program_words
    t = (j["t_host_op_overhead_us"] + j["t_link_transfer_us"]) * 1e-6 + nbytes * (j["t_link_per_byte_ns"] + j["t_host_mem_per_byte_ns"]) * 1e-9
    e = (j["p_host_w"] - j["p_host_idle_w"]) * t + nbytes * (j["e_link_per_byte_pj"] + j["e_host_mem_per_byte_pj"]) * 1e-12
    return t, e


def deployment(census_doc, design, *, arm="resident", samples=None, campaign_samples=64, host_macs=None,
               host_ops=None):
    ""
    fam = design["family"]
    f = CONSTANTS["clock_hz"]["value"]
    rows = census_doc["pass_rows"]
    if samples is not None:
        rows = [r for r in rows if r["sample"] in samples]
    nsamp = len({r["sample"] for r in rows})
    cores = {c["core"]: c for c in census_doc["cores"]}
    per_core = {}
    for r in rows:
        c = cores[r["core"]]
        cyc = pass_cycles(fam, design.get("neurons", c["neurons"]), r["census"], r["capture_events"], arm=arm, program_words=c["program_words"])
        if design.get("host_model") == "v2" and fam == "gen":
            hs = server_host_pass_s_v2(design.get("axons", 1024), design.get("neurons", c["neurons"]),
                                       r["stimulus_words"], r["capture_events"], arm=arm,
                                       program_words=c["program_words"], executor=design.get("executor", "plain"))
        else:
            hs = server_host_pass_s(fam, design.get("axons", 256), r["stimulus_words"], r["capture_events"], arm=arm,
                                    program_words=c["program_words"])
        jt, je = jetson_pass(r["stimulus_words"], r["capture_events"], arm=arm, program_words=c["program_words"])
        d = per_core.setdefault(r["core"], {"cycles": [], "server_s": [], "jetson_s": [], "jetson_j": []})
        d["cycles"].append(cyc)
        d["server_s"].append(cyc / f + hs)
        d["jetson_s"].append(cyc / f + jt)
        d["jetson_j"].append(je)

    levels = {}
    for c in census_doc["cores"]:
        levels.setdefault(c["latency"], []).append(c["core"])
    units = design.get("units", 1)
    tot = {"server": 0.0, "jetson": 0.0, "device": 0.0}
    first_level = True
    for lat in sorted(levels):
        busy = {"server": [0.0] * units, "jetson": [0.0] * units, "device": [0.0] * units}
        if first_level and design.get("host_model") == "v2" and arm == "resident":
            busy["server"] = [HOST_V2["first_program_warmup_ms"] * 1e-3 / campaign_samples] * units
        first_level = False
        for i, core in enumerate(levels[lat]):
            u = i % units
            d = per_core[core]
            pw = cores[core]["program_words"]
            prog_server = server_program_once_s(fam, pw) if arm == "resident" else 0.0
            prog_jet = jetson_program_once(pw)[0] if arm == "resident" else 0.0
            busy["server"][u] += (sum(d["server_s"]) / nsamp) + prog_server / campaign_samples
            busy["jetson"][u] += (sum(d["jetson_s"]) / nsamp) + (prog_jet + _prog_device_s(fam, pw)) / campaign_samples \
                if arm == "resident" else (sum(d["jetson_s"]) / nsamp)
            busy["device"][u] += sum(d["cycles"]) / nsamp / f
        for k in tot:
            tot[k] += max(busy[k])
    p_card = CONSTANTS["card_power_w"]["value"]
    jet_host_j = sum(sum(d["jetson_j"]) for d in per_core.values()) / nsamp


    hm = census_doc.get("host_macs_per_inference", 0) if host_macs is None else host_macs
    ho = census_doc.get("host_ops_per_inference", 0) if host_ops is None else host_ops
    j = CONSTANTS["jetson"]
    t_enc = ho * j["t_host_op_overhead_us"] * 1e-6 + hm / j["host_macs_per_s"]
    tot["jetson"] += t_enc
    jet_host_j += (j["p_host_w"] - j["p_host_idle_w"]) * t_enc
    out = {
        "passes_per_inference": len(cores), "levels": len(levels), "units": units,
        "device_cycles_median_per_core": {str(k): _median(v["cycles"]) for k, v in sorted(per_core.items())},
        "device_cycles_mean_per_core": {str(k): sum(v["cycles"]) / len(v["cycles"]) for k, v in sorted(per_core.items())},
        "device_time_per_inference_s": tot["device"],
        "time_per_inference_server_s": tot["server"],
        "time_per_inference_jetson_s": tot["jetson"],
        "card_power_w": p_card,
        "card_energy_per_inference_server_j": p_card * tot["server"],
        "energy_per_inference_jetson_j": p_card * tot["jetson"] + jet_host_j,
        "samples_in_census": nsamp,
    }
    return out


def _prog_device_s(fam, words):
    if fam == "stock":
        return CONSTANTS["stock_law"]["as_run_load"] / CONSTANTS["clock_hz"]["value"]
    return CONSTANTS["gen_law"]["cycles_per_config_word"] * words / CONSTANTS["clock_hz"]["value"]


def _median(v):
    s = sorted(v)
    m = len(s) // 2
    return s[m] if len(s) % 2 else (s[m - 1] + s[m]) / 2
