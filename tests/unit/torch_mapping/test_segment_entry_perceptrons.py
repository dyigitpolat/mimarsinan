"""segment_entry_perceptrons: first on-chip perceptron of each neural segment."""

import torch
import torch.nn as nn

from mimarsinan.mapping.support.compute_modules import ComputeAdapter as _CA
from mimarsinan.mapping.mappers.compute_op_mapper import ComputeOpMapper
from mimarsinan.mapping.mappers.perceptron_mapper import PerceptronMapper
from mimarsinan.mapping.mappers.structural import ConcatMapper, EinopsRearrangeMapper, InputMapper
from mimarsinan.mapping.model_representation import ModelRepresentation
from mimarsinan.models.perceptron_mixer.perceptron import Perceptron
from mimarsinan.torch_mapping.encoding_layers import host_fed_segment_entries, segment_entry_perceptrons


def _perceptron(out_f, in_f):
    return Perceptron(out_f, in_f, normalization=nn.Identity(),
                      base_activation_name="ReLU")


def _chain(*, mark_first_host=False, with_compute_op=False):
    p1 = _perceptron(6, 16)
    p2 = _perceptron(4, 6)
    p1.is_encoding_layer = bool(mark_first_host)
    p2.is_encoding_layer = False

    inp = InputMapper((1, 4, 4))
    flat = EinopsRearrangeMapper(inp, "... c h w -> ... (c h w)")
    m1 = PerceptronMapper(flat, p1)
    src = m1
    if with_compute_op:
        src = ComputeOpMapper(m1, _CA(torch.relu))
    m2 = PerceptronMapper(src, p2)
    return ModelRepresentation(m2), p1, p2


class TestSegmentEntryPerceptrons:
    def test_offload_style_first_perceptron_is_entry(self):
        repr_, p1, p2 = _chain()
        entries = segment_entry_perceptrons(repr_)
        assert entries == [p1], (
            "with no host encoder, the raw-input-fed perceptron starts segment 0"
        )

    def test_subsume_style_entry_is_first_on_chip_after_host_encoder(self):
        repr_, p1, p2 = _chain(mark_first_host=True)
        entries = segment_entry_perceptrons(repr_)
        assert entries == [p2], (
            "a host encoding layer is not on-chip; the q(x) seam is the NEXT "
            "perceptron's input (the value entering the first NeuralCore)"
        )

    def test_compute_op_starts_a_new_segment(self):
        repr_, p1, p2 = _chain(with_compute_op=True)
        entries = segment_entry_perceptrons(repr_)
        assert entries == [p1, p2], (
            "a ComputeOp is a hybrid stage barrier; its consumer perceptron "
            "reads a freshly grid-snapped stage input"
        )

    def test_structural_mappers_are_transparent(self):
        # The Einops between input and p1 must not hide the entry.
        repr_, p1, _ = _chain()
        assert p1 in segment_entry_perceptrons(repr_)


def _joined(first_on_host: bool, second_on_host: bool, *, encoder: bool = False):
    """A head that reads a concatenation of two branches, each a perceptron with or without a host op behind it."""
    inp = EinopsRearrangeMapper(InputMapper((1, 4, 4)), "... c h w -> ... (c h w)")
    a, b, head = _perceptron(6, 16), _perceptron(6, 16), _perceptron(4, 12)
    a.is_encoding_layer = encoder
    branches = [PerceptronMapper(inp, p) for p in (a, b)]
    branches = [ComputeOpMapper(m, _CA(torch.relu)) if host else m
                for m, host in zip(branches, (first_on_host, second_on_host))]
    joined = ConcatMapper(branches, dim=1, rank=2)
    return ModelRepresentation(PerceptronMapper(joined, head)), branches, (a, b, head)


class TestConcatenations:
    def test_a_concatenation_of_host_values_feeds_an_entry(self):
        repr_, branches, (a, b, head) = _joined(True, True)
        assert segment_entry_perceptrons(repr_) == [a, b, head]
        producers = next(found for p, found in host_fed_segment_entries(repr_) if p is head)
        assert producers == branches, "one producer per branch, in the order of the inputs"

    def test_a_branch_on_a_core_leaves_no_entry(self):
        for hosts in ((True, False), (False, True), (False, False)):
            repr_, _, (a, b, head) = _joined(*hosts)
            assert segment_entry_perceptrons(repr_) == [a, b], hosts

    def test_a_host_op_that_a_lane_absorbs_is_a_core(self):
        repr_, branches, (a, b, _) = _joined(True, True)
        assert segment_entry_perceptrons(repr_, frozenset({id(branches[1])})) == [a, b]

    def test_an_encoder_branch_beside_a_host_value(self):
        repr_, branches, (_, b, head) = _joined(False, True, encoder=True)
        assert segment_entry_perceptrons(repr_) == [b, head]
        assert [p for p, _ in host_fed_segment_entries(repr_)] == [b, head]
