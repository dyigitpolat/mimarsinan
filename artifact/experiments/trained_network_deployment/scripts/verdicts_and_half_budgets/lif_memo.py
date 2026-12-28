""
import os
from contextlib import contextmanager

CHECK = os.environ.get("EARLY_MEMO_CHECK") == "1"
STATS = {"plain": 0, "kept": 0, "checked": 0, "elements": 0}
PAUSED = [False]


@contextmanager
def paused():
    PAUSED[0] = True
    try: yield
    finally: PAUSED[0] = False


def install():
    import torch
    from mimarsinan.models.spiking.hybrid.stage_io import HybridStageIOMixin as M
    from mimarsinan.mapping.packing.pass_timing import replay_delays
    from mimarsinan.spiking import segment_boundary as SB
    build, assemble, widths, kept = M._encode_segment_input, M._assemble_segment_input, {}, {}

    def assembled(input_map, state_buffer, batch_size, device):
        for s in input_map: widths[int(s.node_id)] = int(state_buffer[s.node_id].shape[1])
        return assemble(input_map, state_buffer, batch_size, device)

    def encode(self, stage, rates, spikes, *, T, batch_size, device, carried=None, reads_counts=False):
        cfg = self._boundary_config; slices = stage.input_map
        plain = (PAUSED[0] or carried or cfg.phase_dither or not cfg.use_cycle_accurate_trains or len(slices) != 1 or int(slices[0].offset) != 0
                 or spikes.get(int(slices[0].node_id)) is not None or replay_delays(stage) or int(slices[0].size) != rates.shape[1])
        if plain:
            STATS["plain"] += 1
            return build(self, stage, rates, spikes, T=T, batch_size=batch_size, device=device, carried=carried, reads_counts=reads_counts)
        node, n, width = int(slices[0].node_id), rates.shape[1], widths[int(slices[0].node_id)]
        k = kept.get("node")
        if k is None or k[:5] != (id(self), node, int(T), int(batch_size), width) or not torch.equal(kept["rates"][:, :min(n, kept["len"])], rates[:, :kept["len"]]):
            kept.clear(); kept.update(node=(id(self), node, int(T), int(batch_size), width), flow=self, len=0, rates=torch.zeros(batch_size, width, dtype=rates.dtype, device=device),
                                      train=torch.zeros(T, batch_size, width, dtype=cfg.compute_dtype, device=device))
        lo = kept["len"]
        if n > lo:
            kept["rates"][:, lo:n] = rates[:, lo:]; kept["train"][:, :, lo:n] = SB._encode_uniform(rates[:, lo:], T, cfg); kept["len"] = n; STATS["elements"] += n - lo
        STATS["kept"] += 1; train = kept["train"][:, :, :n]
        if CHECK:
            STATS["checked"] += 1
            if not torch.equal(build(self, stage, rates, spikes, T=T, batch_size=batch_size, device=device, carried=carried, reads_counts=reads_counts), train): raise AssertionError(f"the kept input train of {stage.name} differs from a fresh one")
        return train
    M._assemble_segment_input, M._encode_segment_input = staticmethod(assembled), encode
