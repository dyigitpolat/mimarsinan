""
import gc, hashlib, os, pickle, sys
import numpy as np


class Sources:
    def __init__(self): self.pool, self.seen = {}, 0
    def share(self, sources):
        if type(sources) is not list: return sources
        pool = self.pool; self.seen += len(sources); out = []
        for s in sources: k = (type(s), s.core_, s.neuron_, s.is_input_, s.is_off_, s.is_always_on_, type(s.core_), type(s.neuron_)); out.append(pool.setdefault(k, s))
        return out


def share_program(m):
    ""
    q = Sources()
    for stage in m.stages:
        if stage.kind != "neural": continue
        for h in [stage.hard_core_mapping, *[x.hard_core_mapping for x in (getattr(stage, "retimed_level_stages", None) or [])]]:
            for core in h.cores:
                if type(core.axon_sources) is list: core.axon_sources[:] = q.share(core.axon_sources)
            o = h.output_sources
            if isinstance(o, np.ndarray) and o.dtype == object: flat = o.reshape(-1); flat[:] = q.share(list(flat)) if all(hasattr(v, "core_") for v in flat) else flat
    gc.collect()
    try: import ctypes; ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError: pass
    return dict(sources=q.seen, different=len(q.pool))


class shared_reads:
    ""
    def __enter__(self):
        from mimarsinan.mapping.packing.softcore.hard_core import HardCore
        from mimarsinan.mapping.packing.softcore.matrix_placement import MatrixPlacement
        q, blocks = Sources(), {}; self.own = own = HardCore.__setstate__; self.classes = HardCore, MatrixPlacement
        def core_state(self, state): own(self, state); self.axon_sources = q.share(self.axon_sources)
        def placement_state(self, state):
            slots = state[1] if isinstance(state, tuple) else state
            for k, v in slots.items():
                if k == "source" and isinstance(v, np.ndarray) and v.dtype != object: v = blocks.setdefault((v.dtype.str, v.shape, hashlib.sha256(np.ascontiguousarray(v).tobytes()).digest()), v)
                setattr(self, k, v)
        HardCore.__setstate__ = core_state; MatrixPlacement.__setstate__ = placement_state; return q
    def __exit__(self, *_): HardCore, MatrixPlacement = self.classes; HardCore.__setstate__ = self.own; del MatrixPlacement.__setstate__


def install_build(folder, marker=None):
    ""
    from mimarsinan.pipelining.core import hybrid_mapping_consumer as C
    own = C.build_hybrid_mapping_for_pipeline
    def build(*a, **k):
        f = folder / f"built_{os.getpid()}.pickle"; sys.stdout.flush(); sys.stderr.flush(); pid = os.fork()
        if pid == 0:
            code = 1
            try:
                try: out = (True, own(*a, **k))
                except Exception as exc: out = (False, exc)
                with open(f, "wb") as h: pickle.dump(out, h, protocol=pickle.HIGHEST_PROTOCOL)
                code = 0
            finally: sys.stdout.flush(); os._exit(code)
        if os.waitpid(pid, 0)[1]: raise MemoryError("the build ended without a program")
        with shared_reads() as q, open(f, "rb") as h: ok, m = pickle.load(h)
        f.unlink()
        if not ok: raise m
        print("[lean]", dict(sources=q.seen, different=len(q.pool)), flush=True)
        if marker: marker.write_text("built\n")
        return m
    C.build_hybrid_mapping_for_pipeline = build
