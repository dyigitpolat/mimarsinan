""
import ctypes, gc, io, os, pickle, sys, tempfile
from pathlib import Path


class Children:
    def __init__(self, procs, folder): self.procs, self.folder, self.live, self.code, self.n = procs, Path(folder), {}, {}, 0
    def start(self, work):
        ""
        while len(self.live) >= self.procs: self._reap()
        if not self.live:
            gc.collect()
            try: ctypes.CDLL("libc.so.6").malloc_trim(0)
            except OSError: pass
            gc.freeze()
        sys.stdout.flush(); sys.stderr.flush(); self.n += 1; f = self.folder / f"{os.getpid()}_{self.n}.pkl"; pid = os.fork()
        if pid == 0:
            code = 1
            try:
                sys.stdout = io.StringIO()
                try: out = (True, work())
                except Exception as exc: out = (False, exc)
                with open(f, "wb") as h: pickle.dump(out, h, protocol=pickle.HIGHEST_PROTOCOL)
                code = 0
            finally: os._exit(code)
        self.live[pid] = f; return f
    def _reap(self): pid, status = os.waitpid(-1, 0); f = self.live.pop(pid, None); self.code[f] = status
    def result(self, f):
        while f in self.live.values(): self._reap()
        if self.code.pop(f): raise MemoryError(f"a child of the slot-wise run ended without a result ({f.name})")
        with open(f, "rb") as h: ok, out = pickle.load(h)
        f.unlink()
        if not ok: raise out
        return out


class Later:
    ""
    def __init__(self, children, f): object.__setattr__(self, "_c", children); object.__setattr__(self, "_f", f); object.__setattr__(self, "_r", None)
    def _get(self):
        if self._r is None: object.__setattr__(self, "_r", self._c.result(self._f))
        return self._r
    def __getattr__(self, name): return getattr(self._get(), name)


def install(procs):
    import torch
    from mimarsinan.certification.program_check import check as C
    from mimarsinan.chip_simulation.hybrid_run.hybrid_execution import input_slot_runs, scatter_rows
    from mimarsinan.chip_simulation.names_seam import armed_names_run
    from mimarsinan.mapping.support.wavefront_stages import serves_slot
    from mimarsinan.chip_simulation.value_run.value_flow import ValueHybridCoreFlow as V
    folder = tempfile.mkdtemp(prefix="slots_", dir=os.environ["ROOT"] + "/tmp"); own_check, own_run = C.check_program, V._by_input_slot; count = {"projections": 0, "reads": 0}; reading = {"on": False}

    def check_program(program, **kw):
        if kw.get("residency", True): return own_check(program, **kw)
        count["projections"] += 1; c = install.children; return Later(c, c.start(lambda: own_check(program, **kw)))

    def by_input_slot(self, x, *, retain_state):
        runs = input_slot_runs(self.hybrid_mapping.stages, int(x.shape[0]))
        if not reading["on"] or len(runs) < 2 or retain_state or self.stage_count_recorder is not None or armed_names_run() is not None: return own_run(self, x, retain_state=retain_state)
        def one(b, rows):
            with torch.no_grad(): return self._execute(x[rows], retain_state=False, input_slot=b)[0].numpy()
        count["reads"] += 1; c = install.children; files = [(rows, c.start(lambda b=b, rows=rows: one(b, rows))) for b, rows in runs]
        return scatter_rows([(rows, torch.from_numpy(c.result(f))) for rows, f in files], int(x.shape[0])), None, None
    own_execute = V._execute
    def execute(self, x, *, retain_state, input_slot=None):
        out = own_execute(self, x, retain_state=retain_state, input_slot=input_slot)
        if input_slot is not None:
            self._plan_cache.clear()
            for s in self.hybrid_mapping.stages:
                if s.kind == "neural" and serves_slot(s, input_slot):
                    for core in s.hard_core_mapping.cores: core._axon_source_spans = None
        return out
    V._execute = execute
    from mimarsinan.pipelining.pipeline_steps.mapping import hard_core_mapping_step as H
    own_metric = H.run_value_mapping_metric
    def metric(*a, **k):
        reading["on"] = True
        try: return own_metric(*a, **k)
        finally: reading["on"] = False
    install.children = Children(procs, folder); C.check_program, V._by_input_slot, H.run_value_mapping_metric = check_program, by_input_slot, metric; return count
