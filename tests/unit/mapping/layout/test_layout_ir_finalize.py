"""LayoutIRMapping finalizes latency tags and residency classes."""

from __future__ import annotations

from mimarsinan.mapping.layout.layout_ir_mapping import LayoutIRMapping
from mimarsinan.mapping.layout.layout_types import LayoutSoftCoreSpec


def test_finalize_sets_latency_and_residency_classes():
    layout = LayoutIRMapping(max_axons=8, max_neurons=8)
    node_id = 0
    layout._node_input_node_ids[node_id] = set()
    layout._node_is_neural[node_id] = True
    layout._node_id_to_softcore_idx[node_id] = 0
    layout._sc_idx_to_perceptron_index[0] = 0
    layout.layout_softcores.append(
        LayoutSoftCoreSpec(
            input_count=2,
            output_count=2,
            residency_class_id=0,
        )
    )
    layout._finalize_softcores()

    sc = layout.layout_softcores[0]
    assert sc.latency_tag is not None
    assert sc.segment_id is not None
    assert sc.residency_class_id == 0
    assert layout.layout_preview is not None
    assert "neural_segments" in layout.layout_preview


def _walk_of(count: int) -> LayoutIRMapping:
    layout = LayoutIRMapping(max_axons=8, max_neurons=8)
    for _ in range(count):
        layout._node_is_neural[layout._alloc_node_id()] = True
    return layout


def test_the_program_order_is_the_emission_order_and_leaves_no_record_where_nothing_moves():
    layout = _walk_of(4)
    assert layout.program_order() == [0, 1, 2, 3]
    assert vars(layout).keys() == vars(LayoutIRMapping(max_axons=8, max_neurons=8)).keys()


def test_a_moved_node_runs_after_the_last_node_it_reads():
    layout = _walk_of(5)
    layout.run_after(4, {0, 2})
    assert layout.program_order() == [0, 1, 2, 4, 3]
    for _ in range(2):
        layout._node_is_neural[layout._alloc_node_id()] = True
    layout.run_after(6, {4})  # it reads a moved node: right after it, before the nodes emitted in between
    assert layout.program_order() == [0, 1, 2, 4, 6, 3, 5]


def test_a_moved_node_without_a_producer_runs_where_it_was_emitted():
    layout = _walk_of(3)
    layout.run_after(1, set())
    assert layout.program_order() == [0, 1, 2]
