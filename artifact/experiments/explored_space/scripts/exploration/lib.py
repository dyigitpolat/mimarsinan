""
from __future__ import annotations

import contextlib, copy, dataclasses, functools, hashlib, io, json, math, os, resource, sys, time, warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
WT = Path(os.environ["WT"]).resolve()
sys.path[:0] = [str(WT / "scripts"), str(WT / "tests")]
import mimarsinan

if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
    raise SystemExit(f"REFUSED: mimarsinan is read from {mimarsinan.__file__}, not from {WT}")
import scaling_ladder as SL
import torch
from mimarsinan.common.refusal import refusal_in_chain
from mimarsinan.deployment_record.introspection import scaling_ladder as LD
from mimarsinan.deployment_record.platform_physics.hosts.store import store_block
from mimarsinan.deployment_record.platform_physics.resolve import merge_override_blocks
from mimarsinan.deployment_record.platform_physics.store_devices import StoreDevices

torch.set_num_threads(1)
RA = Path("records/research_artifacts")
E2E = RA / "12_tcad_readiness" / "e2e"
STORE_BLOCKS = RA / "11_wave2" / "consts" / "blocks"
ACTIVITY = RA / "11_wave2" / "final_units" / "us" / "census" / "activity_declarations.json"
RATE_HZ, LIFETIME_HOURS = SL.RATE_HZ, SL.LIFETIME_HOURS
KS = (1, 16, 64)
PASS_BUDGET = 1 << 20
UNBOUNDED = 400_000
ORDERS = {"turn": {}, "shared": {"pipelined_multiplexing": True}}
LOSSLESS = {"adc_bits": 32, "mult_bits": 24, "output_law": "identity", "range": "calibrated"}
SPIKING = ("loihi", "truenorth", "odin")


CHIPS = {
    "generic_estimated_22nm": {"declare": {"readout_law": LOSSLESS}},
    "neurram": {"granularity": "cell"}, "hermes_64": {"granularity": "core"}, "isaac_like": {"granularity": "cell"},
    "sram_cim_macro": {"granularity": "cell"}, "study_compass": {}, "study_isaac_like": {}, "study_vr_like": {},
    "loihi": {}, "truenorth": {}, "odin": {},
}


@functools.lru_cache(maxsize=None)
def host_block():
    from mimarsinan.deployment_record.platform_physics.hosts.description import host_description_block
    return host_description_block("jetson_orin_nano_8gb")


@functools.lru_cache(maxsize=None)
def profile(chip: str) -> dict:
    from mimarsinan.deployment_record.platform_physics.registry import profile_path
    return json.loads(profile_path(chip).read_text())


EDGE = "_beside_host"


@functools.lru_cache(maxsize=None)
def profile_name(chip: str) -> str:
    ""
    from mimarsinan.deployment_record.platform_physics import registry
    from mimarsinan.deployment_record.platform_physics.loader import load_profile
    shipped = profile(chip)
    if not shipped.get("chip_components") or shipped.get("backing_store"):
        return chip
    name = chip + EDGE
    known = registry.load_profiles_in(registry.profiles_dir())
    if name not in known:
        data = {k: v for k, v in shipped.items() if k not in ("chip_components", "area_rule")}
        folder = Path(os.environ.get("EXP1_TMP", HERE / "out" / "profiles")); folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{name}.json"
        prose = folder / str(data["description_file"])
        if not prose.exists():
            prose.write_text((registry.profiles_dir() / prose.name).read_text())
        text = json.dumps({**data, "name": name}, indent=1, sort_keys=True)
        if not path.exists() or path.read_text() != text:
            tmp = path.with_suffix(f".{os.getpid()}.tmp"); tmp.write_text(text); os.replace(tmp, path)
        known[name] = load_profile(path)
    return name


STORES = ("own", "ddr4")
_FILE = {"ddr4": "ddr4"}
_ONE_DDR4 = StoreDevices("ddr4_2400_x16", 1)


def stores_of(chip: str) -> tuple:
    ""
    if chip == "sram_cim_macro":
        return ("ddr4",)
    if "chip" in (profile(chip).get("backing_store") or {}):
        return ("own",)
    return STORES


def store_overrides(chip: str, store: str, host: bool = True):
    ""
    blocks = {"host": host_block()} if host else {}
    states = profile(chip).get("backing_store") or {}
    if store == "own":
        if "chip" in states:
            blocks["store"] = store_block("chip", "EXP-1: the chip's own DDR4, one device", devices=_ONE_DDR4)
        elif not states and host:
            blocks["store"] = store_block("host", "EXP-1: the description states no store, so the weights and the kept "
                                                  "values lie in the host's memory, over the link")
    else:
        blocks["store"] = store_block("chip", f"EXP-1: the chip's own store, {store}",
                                      devices=_ONE_DDR4)
        blocks["store_constants"] = json.loads((STORE_BLOCKS / f"{_FILE[store]}.json").read_text())
    return merge_override_blocks(blocks) if blocks else None


RANDOM = ("lenet5", "resnet18_w1q", "resnet20", "vit_leaf", "vit_lite_cct", "vgg16_bn", "resnet56", "resnet110",
          "resnet164_preact", "densenet_bc100", "tv_resnet18", "tv_resnet50", "vit_b16")


TRAINED = {"C1": "C1.T-INT.b", "S1": "S1.T-INT.b", "ViT": "ViT.T-VAL8-INT.b"}
TRAINED_CHIP = "generic_estimated_22nm"


class Refused(Exception):
    ""

    def __init__(self, mark):
        super().__init__(json.dumps(mark)[:600]); self.mark = mark


def by_name(work, stage):
    ""
    result, mark = SL.attempt(None, lambda clock: (clock.enter(stage), work())[1])
    if mark is not None:
        raise Refused(mark["refusal"])
    return result


class Case:
    ""

    def __init__(self, network: str, chip: str, coalescing_departure: bool = False):
        self.name, self.chip, self.departure = network, chip, bool(coalescing_departure)
        self.spec = SL.target_spec(chip)
        entry = CHIPS[chip]
        self.core_fields = {"write_granularity": entry["granularity"]} if "granularity" in entry else {}
        self.declared = {"max_schedule_passes": PASS_BUDGET, "position_multiplexing": True, "split_wide_layers": True,
                         "platform_physics_profile": profile_name(chip), **entry.get("declare", {})}
        lanes = self.spec["keys"].get("onchip_arithmetic") or {}
        if "P" in (lanes.get("classes") or ()):
            if network == "densenet_bc100":
                self.declared["onchip_arithmetic"] = {**lanes, "classes": [c for c in lanes["classes"] if c != "P"]}
            elif self.declared.get("readout_law") or self.spec["keys"].get("readout_law"):
                self.declared["reduction_core_banks"] = True
        if self.departure:
            self.declared["allow_coalescing"] = True
        if chip in SPIKING:
            block = json.loads(ACTIVITY.read_text())["networks"].get(network)
            if block:
                self.declared.update(activity_factor=float(block["activity_factor"]), simulation_steps=int(block["simulation_steps"]))
        self.document = None
        if network in TRAINED:
            if chip != TRAINED_CHIP:
                raise SystemExit(f"REFUSED: {network} has no verified deployment on {chip}")
            self.document = json.loads((HERE / "rows" / TRAINED[network] / "config.json").read_text())
            state = HERE / "rows" / TRAINED[network] / "quantizer_state.json"
            held = self.document["platform_constraints"]["quantizer_state"]
            if hashlib.sha256(state.read_bytes()).hexdigest() != held["sha256"]:
                raise SystemExit(f"REFUSED: {state} is not the row's state")
            held["file"] = str(state)


    def platform(self, cores: int, order: str = "turn", store=None, k=None, host: bool = True, **extra):
        over = None if store is None else store_overrides(self.chip, store, host)
        priced = {} if k is None else {"inference_batch_K": int(k), "inference_rate_hz": RATE_HZ,
                                       "min_lifetime_hours": LIFETIME_HOURS, "min_inference_rate_hz": RATE_HZ}
        if self.document is None:
            return {**SL.resolved_platform(self.chip, f"c:{int(cores)}", None, {**self.declared, **ORDERS[order], **extra},
                                           self.core_fields, over), **priced}
        from mimarsinan.config_schema.runtime import run_config
        from mimarsinan.pipelining.core.platform_constraints_resolver import build_platform_constraints_resolved
        doc = copy.deepcopy(self.document); pc = doc["platform_constraints"]
        for key in ("pipelined_multiplexing",):
            pc.pop(key, None)
        pc.update({"max_schedule_passes": PASS_BUDGET, "position_multiplexing": True, "split_wide_layers": True,
                   **ORDERS[order], **extra})
        pc["target_overrides"]["cores"]["value"][0]["count"] = int(cores)
        if over:
            pc["platform_physics_overrides"] = over
        return {**build_platform_constraints_resolved(run_config(dict(doc["deployment_parameters"]), pc)), **priced}


    @functools.cached_property
    def network(self):
        if self.document is None:
            return by_name(lambda: SL.build_network(self.name, None, self.spec["packaging"]), "convert")
        model, self.checkpoint = trained_model(self.name)
        from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING
        from mimarsinan.mapping.verification.onchip_fraction import estimate_onchip_fractions
        from mimarsinan.torch_mapping.converter import convert_torch_model
        shape, classes = (3, 32, 32), 100
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            flow = convert_torch_model(model, shape, classes, packaging=MVM_PACKAGING, strict=False).eval()
            p, m, o = estimate_onchip_fractions(flow, shape, classes, metrics=("params", "macs", "ops"))
        return LD.LadderNetwork(
            name=self.name, mapper_repr=flow.get_mapper_repr(), resolution=shape,
            total_params=float(sum(x.numel() for x in flow.parameters())),
            host_census={"host_macs": m.host, "onchip_macs": m.onchip, "compute_op_count": o.host, "host_params": p.host,
                         "onchip_params": p.onchip},
            conversion=LD.certificate_record(getattr(flow, "conversion_certificate", None)))


    def census(self, cores: int):
        return by_name(lambda: LD.shape_census(self.network, self.platform(cores)), "layout")

    def plan(self, census, cores: int, order: str, tiles: int = 1):
        scheduled = by_name(lambda: LD.schedule_program(self.network, census, self.platform(cores, order),
                                                        SL.program_facts, tiles=tiles), "schedule")
        if scheduled.refusal is not None:
            raise Refused({**scheduled.refusal, "stage": "schedule"})
        return scheduled


def trained_model(key: str):
    ""
    for p in (E2E / "driver", E2E / "driver" / "members"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    import inventory, loader
    row = json.loads((E2E / "routeb" / "rows_r20" / f"{TRAINED[key]}.B0.256x256" / "result.json").read_text())
    member = inventory.member(row["member"])
    held = {c.path: c for c in (member.float_ckpt, *member.qat.values()) if c is not None}
    ckpt = held[row["K0"]["checkpoint"]]
    if ckpt.sha256 != row["K0"]["sha256"]:
        raise SystemExit(f"REFUSED: the checkpoint of {key} is not the row's")
    with contextlib.redirect_stdout(io.StringIO()):
        model, split, k0 = loader.load_checkpoint(member, ckpt)
    return model.eval(), {"checkpoint": ckpt.path, "sha256": k0["sha256"]}


def digest_of(scheduled) -> str:
    ""
    return hashlib.sha256(repr((scheduled.noc.pass_programs, scheduled.noc.pass_placements)).encode()).hexdigest()[:16]


def content_of(scheduled) -> str:
    ""
    rows = [(p.core_cells, bool(p.resident), p.core_tile_cells, p.core_geometry, p.schedule_resident_cores, tuple(sorted(p.dark_cores or ())))
            for p in scheduled.noc.pass_programs]
    return hashlib.sha256(repr((rows, scheduled.noc.pass_placements)).encode()).hexdigest()[:16]


def loaded(scheduled) -> dict:
    ""
    passes = scheduled.noc.pass_programs
    loads = [p for p in passes if not p.resident]
    return {"passes": len(passes), "loading_passes": len(loads), "cores_loaded": sum(int(p.tiles) for p in loads),
            "cells_loaded": sum(sum(p.core_cells) for p in loads), "widest_pass": max(int(p.tiles) for p in passes)}


def own_cells(network) -> dict:
    ""
    out = {}
    for node in network.mapper_repr.execution_order():
        index = getattr(node, "perceptron_index", None)
        if index is None or not hasattr(node, "owned_perceptron_groups"):
            continue
        for p in (p for group in node.owned_perceptron_groups() for p in group):
            w = p.layer.weight
            out.setdefault(int(index), {})[id(p)] = int(w.numel()) + int(w.shape[0])
    return {k: sum(v.values()) for k, v in out.items()}


def stored_copies(network, census) -> dict:
    ""
    own, stored, seen, pool = own_cells(network), {}, set(), 0
    for s in census.softcores:
        cells = (int(s.input_count) - int(getattr(s, "operand_axons", 0) or 0)) * int(s.output_count)
        key = None if s.bank_id is None else (int(s.bank_id), int(s.input_count), int(s.output_count))
        if key is not None and key in seen:
            continue
        seen.add(key)
        index = s.perceptron_index
        if index is None or int(index) not in own:
            pool += cells
        else:
            stored[int(index)] = stored.get(int(index), 0) + cells
    ratio = {i: stored[i] / own[i] for i in stored}
    worst = max(ratio, key=ratio.get) if ratio else None
    return {"most_copies": None if worst is None else ratio[worst], "of_layer": worst, "stored_cells": sum(stored.values()),
            "reduction_cells": pool, "layers": len(ratio), "layers_above_one": sum(r > 1.0 + 1e-9 for r in ratio.values())}


SHARES = {"1": 1.0, "2^-1/4": 2 ** -0.25, "2^-1/2": 2 ** -0.5, "2^-3/4": 2 ** -0.75, "1/2": 0.5, "1/4": 0.25, "1/8": 0.125,
          "1/16": 0.0625}

ROW_COUNTS = {"C1": {"row W1": 205}}


def core_counts(m1: int, weight_cells: int, core_cells: int, chip_count: int, network: str = "") -> dict:
    ""
    out = {}
    wanted = {k: max(1, math.floor(f * m1)) for k, f in SHARES.items()}
    wanted.update({"chip": chip_count, "w1/2": max(1, math.ceil(weight_cells / (2 * core_cells))), **ROW_COUNTS.get(network, {})})
    for label, n in wanted.items():
        out.setdefault(int(n), []).append(label)
    return dict(sorted(out.items(), reverse=True))


LARGE = ("vit_leaf", "vit_lite_cct", "vgg16_bn", "resnet56", "resnet110", "resnet164_preact", "densenet_bc100", "tv_resnet18",
         "tv_resnet50", "vit_b16", "S1", "ViT")
TURN_LABELS = ("1", "1/2", "1/8")


def orders_at(network: str, labels) -> tuple:
    ""
    return ("shared", "turn") if network not in LARGE or any(l in TURN_LABELS for l in labels) else ("shared",)


def code_state() -> dict:
    ""
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True, timeout=300).stdout.strip()
    h = hashlib.sha256()
    for root in ("src/mimarsinan", "scripts", "tests/unit/chip_simulation/value_run", "tests/unit/mapping/lanes"):
        for p in sorted((WT / root).rglob("*")):
            if p.suffix in (".py", ".json", ".md") and p.is_file():
                h.update(str(p.relative_to(WT)).encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    own = hashlib.sha256()
    for name in ("lib.py", "run.py", "build.py"):
        own.update((HERE / name).read_bytes())
    for p in sorted((HERE / "rows").rglob("*.json")):
        own.update(p.read_bytes())
    return {"commit": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"),
            "changed": git("status", "--porcelain", "--ignore-submodules=all", "--untracked-files=no", "--", "src", "scripts", "tests"),
            "files_sha256": h.hexdigest(), "programs_sha256": own.hexdigest()}


def write_json(path: Path, data) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(data, indent=1, default=str)); os.replace(tmp, path)
