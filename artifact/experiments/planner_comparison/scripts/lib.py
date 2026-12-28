""
import contextlib, functools, hashlib, importlib.util, io, json, os, resource, sys, time, warnings
from pathlib import Path
HERE = Path(__file__).resolve().parent
WT = Path(os.environ["WT"]).resolve()
TIERS = Path("records/tiers/paper_locks/thru/e3")
import mimarsinan
if not str(Path(mimarsinan.__file__).resolve()).startswith(str(WT) + os.sep):
    raise SystemExit(f"REFUSED: mimarsinan is read from {mimarsinan.__file__}, not from {WT}")
CHIPS = {"S": 144, "M": 256, "L": 576}
NETS = {"r18": "resnet18", "vgg": "vgg16"}
ORDER = ("layerwise", "greedy", "genetic", "exact", "stationary")
CHIP, BUFFER, DEVICE, SEEDS = "study_compass", 1 << 20, "ddr4_2400_x16", 8
AXONS, NEURONS = 256, 64
rss = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def write_json(path, data):
    data = {"record": os.environ.get("CAMPAIGN_RECORD") == "yes", **data}
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp"); tmp.write_text(json.dumps(data, indent=1, default=str)); os.replace(tmp, path)


@functools.lru_cache(maxsize=None)
def driver():
    ""
    s = importlib.util.spec_from_file_location("w0_ro", TIERS / "w0_price.py"); W0 = importlib.util.module_from_spec(s)
    sys.modules["w0_ro"] = W0; s.loader.exec_module(W0); return W0


@functools.lru_cache(maxsize=None)
def template():
    ""
    W0 = driver(); return W0.WP.with_pipelined_arm(W0.W48.route_members())[W0.SOURCE_MEMBER]["arms"]["B5m"]


class Bench:
    ""

    def __init__(self, net, cores, size=224):
        import torch, torchvision
        torch.set_num_threads(1)
        self.net, self.cores = net, int(cores); W0 = driver()
        if net != "r18":
            torchvision.models.resnet18 = getattr(torchvision.models, NETS[net])
        self.tc = W0.W0Toolchain(WT); self.tc.count = self.cores; self.W48 = W0.W48
        from mimarsinan.deployment_record.quantities import batch_rounds as BR
        if "lane_ops" in BR.PER_RUN:
            raise SystemExit("REFUSED: this tree divides the lane work by the batch slots (pricing fix F1 is missing)")
        self.row = template()


    def declare(self, B, keys=None, slots=True):
        d = {"max_schedule_passes": 1 << 22, "pipelined_multiplexing": True, "carry_buffer_bytes": BUFFER, "carry_input_slots": max(16, B), **(keys or {})}
        if B > 1 and slots:
            d["batch_pipeline_slots"] = B
        return {k: v for k, v in d.items() if v is not None}

    def blocks(self, host=True, devices=1):
        from mimarsinan.deployment_record.platform_physics.hosts.store import store_block
        from mimarsinan.deployment_record.platform_physics.store_devices import StoreDevices
        out = {}
        if devices is not None:
            out["store"] = store_block("chip", f"F4: the chip's own DRAM, {devices} device(s) {DEVICE}", devices=StoreDevices(DEVICE, devices))
        return out, "study:shipped+host" if host else "study:shipped"

    def point(self, declare, B, host=True, devices=1):
        rows, variant = self.blocks(host, devices)
        over = self.tc.chip_overrides(variant.split(":")[1], CHIP)
        cores = None
        own = self.tc.platform(self.row, cores=cores, k=B, declare=declare, overrides=self.W48.with_chip_rows(over, rows))
        on_chip = dict(declare)
        if int(on_chip.get("carry_input_slots") or 0) > 16:
            held = json.loads(Path(self.row).read_text())["platform_constraints"].get("target_overrides") or {}
            on_chip["target_overrides"] = {**held, "carry_input_slots": {"value": on_chip.pop("carry_input_slots"), "note": "F4: batch 64 keeps the values of 64 inputs apart in the chip's DRAM and buffer; COMPASS evaluates up to 16"}}
        chip = self.tc.platform(self.row, cores=cores, k=B, declare=on_chip, chip=CHIP, overrides=self.W48.with_chip_rows(over, rows))
        return self.W48.physics_swap(own, chip)


    @functools.cached_property
    def network(self):
        return self.tc.network(None, None)

    @functools.cached_property
    def census(self):
        return self.tc.LD.shape_census(self.network, self.tc.platform(self.row, declare=self.declare(1)))

    @functools.cached_property
    def packed(self):
        return self.tc.LD.packed_tiles(self.census, self.tc.platform(self.row, declare=self.declare(1)))


    def times(self, B, host=True, devices=1):
        from mimarsinan.deployment_record.platform_physics import PlatformPhysics
        from mimarsinan.search.problems.partition import PlanTimes
        p = self.point(self.declare(B), B, host, devices)
        return PlanTimes.of(PlatformPhysics.from_dict(p["platform_physics_resolved"]), value_bits=int(p["activation_bits"])), p

    def problem(self, B, devices=1):
        from mimarsinan.mapping.layout.layout_types import LayoutHardCoreType
        from mimarsinan.mapping.support.pipelined_multiplexing import census_producers
        from mimarsinan.search.problems.partition import ChipCores, PartitionProblem
        times, p = self.times(B, devices=devices); c = self.census; wires = wires_of(c); soft = list(c.softcores)
        return PartitionProblem(soft, census_producers(wires, len(soft)), ChipCores(LayoutHardCoreType(AXONS, NEURONS, self.cores), int(p["weight_bits"]),
                                bool(p["allow_coalescing"]), bool(p["allow_neuron_splitting"]), carry_buffer=True), times, B, wires.spec_runs)


    def schedule(self, declare):
        t0 = time.time(); base = self.tc.platform(self.row, declare=declare)
        sch, mark = self.tc.schedule(self.network, self.census, base, self.packed, None)
        if sch is None or sch.refusal is not None:
            return None, mark or sch.refusal, time.time() - t0
        return sch, None, time.time() - t0

    def price(self, sch, declare, B, host=True, devices=1):
        platform = self.point(declare, B, host, devices); pr, mark = self.tc.price_candidate(self.network, self.census, sch, platform, None)
        if pr is None:
            return {"refusal": mark}
        a = self.W48.candidate_axes(pr); st = self.tc.store_traffic(sch, platform, pr); t = a["e2e_latency_s"]; nom = lambda v, f=1e6: None if v is None else v[1] * f
        host_t = {k: nom(v) for k, v in (a.get("host_time_at_K") or {}).items()}
        law = pr.write_law or {}
        return dict(per_s=None if t is None else 1 / t[1], us=nom(t), us_band=None if t is None else [v * 1e6 for v in t], refusal=a["e2e_latency_s_refusal"], write_us=nom(a["latency_write_exposed_s"]),
                    compute_us=nom(a["compute_only"]["e2e_latency_s"]), host_us=host_t, energy_mj=(a["energy_per_inference_mj"] or [None] * 2)[1], energy_refusal=a["energy_per_inference_mj_refusal"],
                    energy_parts_mj={k: (v or [None, None])[1] for k, v in (a["energy_parts_at_K"] or {}).items()}, passes=a["passes"], written_passes=a["written_passes"],
                    write_bytes=st.get("write_payload_bytes"), carry_in=st.get("carry_in_bytes"), carry_out=st.get("carry_out_bytes"), peak_live=(pr.carry or {}).get("peak_live_bytes") if isinstance(pr.carry, dict) else None,
                    latency_terms={k: nom(v) for k, v in (law.get("terms") or {}).items() if isinstance(v, (list, tuple)) and k.endswith("_s") and len(v) == 3})


def wires_of(census):
    w = getattr(census, "wire_census", None)
    return w if w is not None else next(getattr(census, k) for k in vars(census) if hasattr(getattr(census, k), "pair_wires"))


def plan_record(q, B, wall):
    return dict(us=q.time_ns_per_run / B / 1e3, passes=q.passes, written_bytes=q.written_bytes, ends=list(q.ends), stationary=list(q.stationary), resident=q.resident, declaration=q.declaration(),
                groups=[(g.unit, g.first, g.end, g.tiles, g.kept_tiles, g.passes, g.written_bytes, g.crossing) for g in q.groups], wall_s=round(wall, 2))


def same_as(plans, planner):
    ""
    mine = json.dumps(plans["planners"][planner]["declaration"], sort_keys=True)
    return next(n for n in ORDER if json.dumps(plans["planners"][n]["declaration"], sort_keys=True) == mine)


def code_state():
    import subprocess
    git = lambda *a: subprocess.run(["git", "-C", str(WT), *a], capture_output=True, text=True).stdout.strip()
    own = hashlib.sha256()
    for n in ("lib.py", "run.py", "build.py", "fine.py"):
        if (HERE / n).exists(): own.update((HERE / n).read_bytes())
    return {"commit": git("rev-parse", "HEAD"), "tree": git("rev-parse", "HEAD^{tree}"), "changed": git("status", "--porcelain", "--ignore-submodules=all", "--untracked-files=no", "--", "src", "scripts", "tests"), "programs_sha256": own.hexdigest()}
