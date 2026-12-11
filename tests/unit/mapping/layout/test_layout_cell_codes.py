"""The wire census reads cell codes; it equals the census of ``IRSource`` objects for every view operation.

A ``LayoutSourceView`` makes its cells by one program of numpy structural operations, in either encoding: ``IRSource``
objects or int64 cell codes. ``source_cell_census`` reads a view's cells from its codes, so it never makes the
objects; before, it materialised the objects of the producers' whole outputs on every call, once per slice of one
producer. These tests
hold the census to its earlier object form (``_reference_census``, the function as it was, copied verbatim) on views
made by every view operation (reshape, flatten, copy, transpose, basic indexing, stack, concatenation), on materialised
arrays (advanced indexing, padding, patch gathers, constants, mixed arrays), on random programs of operations, and on
whole layout walks of small networks; and they pin the growth law: a producer's codes are made once, however many
of its slices are read.
"""

from __future__ import annotations

import random
import warnings
from typing import Dict

import numpy as np
import pytest
import torch

import mimarsinan.mapping.noc.wire_census as wire_census
from mimarsinan.mapping.ir import IRSource
from mimarsinan.mapping.ir.source import cell_code_nodes, cell_codes, cell_codes_of
from mimarsinan.mapping.layout import layout_source_view as lsv
from mimarsinan.mapping.layout.layout_ir_mapping import LayoutIRMapping
from mimarsinan.mapping.layout.layout_source_view import LayoutSourceView
from mimarsinan.mapping.layout.layout_source_view_ops import concat_source_views, stack_source_views
from mimarsinan.mapping.mappers.conv_helpers import gather_conv_patches, pad_source_grid
from mimarsinan.mapping.noc.wire_census import census_of_walk, source_cell_census

OFF = IRSource(-1, 0)
ON = IRSource(-3, 0)


def _reference_census(input_sources):
    """``source_cell_census`` before cell codes (mimarsinan 7c45b986), verbatim."""
    if input_sources is None:
        return {}, 0, 0
    arr = np.asarray(input_sources, dtype=object).ravel()
    seen: set = set()
    pairs: Dict[int, int] = {}
    input_cells = 0
    on_cells = 0
    for src in arr:
        if not isinstance(src, IRSource):
            continue
        key = (src.node_id, src.index)
        if key in seen:
            continue
        seen.add(key)
        if src.node_id >= 0:
            pairs[src.node_id] = pairs.get(src.node_id, 0) + 1
        elif src.is_input():
            input_cells += 1
        elif src.is_always_on():
            on_cells += 1
    return pairs, input_cells, on_cells


def _same_census(got, want) -> None:
    """Equal counts and the same producer order (the walk's records keep it)."""
    assert list(got[0].items()) == list(want[0].items())
    assert got[1:] == want[1:]


def _leaf(node, shape):
    return LayoutSourceView.from_producer(producer_node_id=node, shape=shape)


def _catalogue():
    """Inputs a consumer can read: views made by every view operation, and materialised arrays."""
    p, q = _leaf(7, (4, 6)), _leaf(9, (4, 6))
    cube = _leaf(3, (2, 3, 4))
    inputs = _leaf(-2, (6,))
    views = {
        "leaf": p,
        "reshape": p.reshape(3, 8),
        "reshape -1": p.reshape(-1, 2),
        "reshape tuple": p.reshape((2, 12)),
        "flatten": p.flatten(),
        "ravel": p.ravel(),
        "copy": p.copy(),
        "transpose": p.transpose(),
        "T": p.T,
        "transpose axes": cube.transpose((1, 0, 2)),
        "transpose of a reshape": cube.reshape(6, 4).T,
        "slice": p[1:3],
        "slice with a step": p[:, ::2],
        "negative steps": p[::-1, 5:1:-2],
        "int index": p[2],
        "int in a tuple": p[:, 3],
        "new axis": p[None, :, 1:4],
        "column of a transpose": p.T[:, 2].flatten(),
        "empty slice": p[2:2],
        "empty leaf": _leaf(11, (0,)),
        "stack": stack_source_views([p, q], axis=1),
        "stack, negative axis": stack_source_views([p, q], axis=-1),
        "concat": concat_source_views([p, q], axis=0),
        "concat axis 1": concat_source_views([p, q], axis=1),
        "concat of overlapping slices": concat_source_views([p[0:2], p[1:3], p[3:4]]),
        "a view twice": concat_source_views([p, p]),
        "stack of columns": stack_source_views([p[:, i] for i in range(6)], axis=1),
        "a chain": stack_source_views([concat_source_views([p[:, i], q[:, i]]) for i in range(6)],
                                      axis=1).reshape(8, 6).T[1:5],
        "network-input leaf": inputs,
        "input cells beside a producer": concat_source_views([inputs, p.flatten(), inputs[1:3]]),
        "off leaf": _leaf(-1, (3,)),
        "always-on leaf": _leaf(-3, (2,)),
    }
    arrays = {
        "one cell (int tuple)": p[1, 2],
        "advanced index": p[np.array([0, 2, 2]), :],
        "advanced index, duplicates": p[np.array([[1, 1], [3, 0]]), np.array([[5, 5], [0, 5]])],
        "padded grid": pad_source_grid(np.asarray(cube), ((0, 0), (1, 1), (1, 1))),
        "patch gather": gather_conv_patches(_leaf(5, (3, 4, 4)), (2, 2), (1, 1), (1, 1), (3, 3)),
        "mixed array": np.concatenate([
            np.asarray(p).ravel(), np.array([ON] * 3, dtype=object),
            np.array([IRSource(-2, i) for i in (0, 1, 2, 3, 1)], dtype=object), np.array([OFF] * 5, dtype=object),
            np.asarray(q[0]), np.asarray(p[1])]),
        "constants": np.full((3,), ON, dtype=object),
        "entries of other types": [IRSource(4, 1), None, 3, IRSource(4, 1), OFF, "x", IRSource(-2, 7)],
        "stack beside an array": stack_source_views([p, np.asarray(q)]),
        "concat beside an array": concat_source_views([p, np.asarray(q)]),
        "empty list": [],
        "None": None,
    }
    return views, arrays


VIEWS, ARRAYS = _catalogue()


@pytest.mark.parametrize("name", sorted(VIEWS))
def test_codes_are_the_objects_encoded(name):
    view = VIEWS[name]
    assert isinstance(view, LayoutSourceView)
    codes = view.cell_codes()
    objects = np.asarray(view, dtype=object)
    assert codes.shape == objects.shape == view.shape
    assert codes.ravel().tolist() == cell_codes_of(objects).tolist()


@pytest.mark.parametrize("name", sorted(VIEWS) + sorted(ARRAYS))
def test_census_equals_the_object_census(name):
    value = VIEWS.get(name, ARRAYS.get(name))
    _same_census(source_cell_census(value), _reference_census(value))


def test_cell_codes_round_trip_and_refuse_what_they_cannot_hold():
    nodes = np.array([0, 5, -1, -2, -3, 2 ** 31 - 1, -(2 ** 31)])
    index = np.array([0, 7, 0, 3, 0, 2 ** 32 - 1, 1])
    codes = cell_codes(nodes, index)
    assert cell_code_nodes(codes).tolist() == nodes.tolist()
    assert (codes & (2 ** 32 - 1)).tolist() == index.tolist()
    assert len(set(codes.tolist())) == len(codes)
    with pytest.raises(ValueError, match="index"):
        cell_codes(1, 2 ** 32)
    with pytest.raises(ValueError, match="index"):
        cell_codes(1, -1)
    with pytest.raises(ValueError, match="node id"):
        cell_codes(2 ** 31, 0)


def test_codes_are_kept_read_only_and_shared_by_basic_views():
    p = _leaf(4, (5, 3))
    codes = p.cell_codes()
    assert p.cell_codes() is codes
    assert not codes.flags.writeable
    column = p[:, 1]
    assert np.shares_memory(column.cell_codes(), codes)
    with pytest.raises(ValueError):
        column.cell_codes()[0] = 0


def _op(rng: random.Random, view, pool):
    """One random view operation on ``view`` (``pool``: other views to stack or concatenate with)."""
    kind = rng.choice(["reshape", "transpose", "slice", "flatten", "concat", "stack", "copy", "int", "newaxis"])
    shape = view.shape
    if kind == "reshape" and view.size:
        dims = [d for d in range(1, view.size + 1) if view.size % d == 0]
        first = rng.choice(dims)
        return view.reshape(first, -1)
    if kind == "transpose" and view.ndim > 1:
        axes = list(range(view.ndim))
        rng.shuffle(axes)
        return view.transpose(axes)
    if kind == "slice" and view.ndim:
        items = []
        for d in shape:
            start, stop = sorted(rng.randint(-d, d) for _ in range(2)) if d else (0, 0)
            step = rng.choice([1, 1, 2, -1, -2, 3])
            items.append(slice(stop, start, step) if step < 0 else slice(start, stop, step))
        return view[tuple(items)]
    if kind == "int" and view.ndim > 1 and shape[0]:
        return view[rng.randrange(shape[0])]
    if kind == "newaxis":
        return view[None]
    if kind == "flatten":
        return view.flatten()
    if kind == "copy":
        return view.copy()
    if kind in ("concat", "stack") and view.ndim:
        partners = [v for v in pool if v.ndim == view.ndim]
        if kind == "stack":
            partners = [v for v in partners if v.shape == view.shape]
            return stack_source_views([view] + partners[:2] + [view], axis=rng.randrange(-view.ndim - 1, view.ndim + 1))
        axis = rng.randrange(view.ndim)
        partners = [v for v in partners if all(a == b for i, (a, b) in enumerate(zip(v.shape, shape)) if i != axis)]
        return concat_source_views([view] + partners[:2] + [view], axis=axis)
    return view


@pytest.mark.parametrize("seed", range(40))
def test_random_programs_of_view_operations(seed):
    rng = random.Random(seed)
    nodes = [rng.choice([0, 1, 2, 3, 17, -1, -2, -3]) for _ in range(4)]
    pool = [_leaf(n, tuple(rng.choice([1, 2, 3, 4]) for _ in range(rng.randint(1, 3)))) for n in nodes]
    for _ in range(12):
        view = rng.choice(pool)
        for _ in range(rng.randint(1, 5)):
            view = _op(rng, view, pool)
        pool.append(view)
        objects = np.asarray(view, dtype=object)
        assert view.cell_codes().shape == objects.shape
        assert view.cell_codes().ravel().tolist() == cell_codes_of(objects).tolist()
        _same_census(source_cell_census(view), _reference_census(view))


def test_a_producer_is_made_once_for_all_its_slices(monkeypatch):
    """The growth law: T consumers each reading one column of a [d, T] stack of producers make the producers'
    codes once (d * T cells), where the objects are made for the whole stack on every read (d * T * T)."""
    made = {"codes": 0, "objects": 0}
    codes_leaf, objects_leaf = type(lsv.CELL_CODES).leaf, type(lsv.SOURCE_OBJECTS).leaf

    def counted(kind, leaf):
        def wrapper(self, node_id, size):
            made[kind] += size
            return leaf(self, node_id, size)
        return wrapper

    monkeypatch.setattr(type(lsv.CELL_CODES), "leaf", counted("codes", codes_leaf))
    monkeypatch.setattr(type(lsv.SOURCE_OBJECTS), "leaf", counted("objects", objects_leaf))
    d, t = 8, 12
    layer = stack_source_views([_leaf(n, (d,)) for n in range(t)], axis=1)
    columns = [layer[:, i].flatten() for i in range(t)]
    for column in columns:
        source_cell_census(column)
    assert made["codes"] == d * t
    for column in columns:
        _reference_census(column)
    assert made["objects"] == d * t * t


def _networks():
    from mimarsinan.models.cifar_models import CifarResNet
    from mimarsinan.models.torch_mlp_mixer_core import TorchMLPMixerCore
    from mimarsinan.models.vit_leaf import LeafVisionTransformer

    return {
        "resnet": lambda: (CifarResNet((3, 8, 8), 4, blocks_per_stage=1, base_width=4), (3, 8, 8), 4),
        "vit": lambda: (LeafVisionTransformer(image_size=8, patch_size=4, in_channels=3, embed_dim=8, num_heads=2,
                                              depth=2, num_classes=4), (3, 8, 8), 4),
        "mixer": lambda: (TorchMLPMixerCore((3, 8, 8), 4, 2, 2, 8, 16, 16, num_blocks=2), (3, 8, 8), 4),
    }


@pytest.mark.parametrize("geometry", [(256, 256, False), (160, 8, False), (16, 8, True)],
                         ids=["wide", "tiled", "coalescing"])
@pytest.mark.parametrize("network", sorted(_networks()))
def test_a_walk_census_equals_the_object_census(network, geometry, monkeypatch):
    from mimarsinan.mapping.platform.packaging_contract import MVM_PACKAGING
    from mimarsinan.torch_mapping.converter import convert_torch_model

    torch.manual_seed(0)
    model, shape, classes = _networks()[network]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flow = convert_torch_model(model.eval(), shape, classes, packaging=MVM_PACKAGING, strict=False)
    axons, neurons, coalescing = geometry

    def walk():
        mapping = LayoutIRMapping(max_axons=axons, max_neurons=neurons, allow_coalescing=coalescing,
                                  collect_wire_census=True)
        mapping.collect_layout_softcores(flow.get_mapper_repr())
        return mapping

    read = {"views": 0, "arrays": 0}
    census = wire_census.source_cell_census

    def counted(input_sources):
        read["views" if isinstance(input_sources, LayoutSourceView) else "arrays"] += 1
        return census(input_sources)

    monkeypatch.setattr(wire_census, "source_cell_census", counted)
    got = walk()
    monkeypatch.setattr(wire_census, "source_cell_census", _reference_census)
    want = walk()
    assert read["views"] > 0, "the walk reads no deferred view: the test would not exercise the codes"
    assert len(got._node_wire_census) == len(want._node_wire_census) > 0
    assert list(got._node_wire_census) == list(want._node_wire_census)
    for node, (pairs, inputs, on) in want._node_wire_census.items():
        _same_census(got._node_wire_census[node], (pairs, inputs, on))
    a, b = census_of_walk(got), census_of_walk(want)
    assert list(a.pair_wires.items()) == list(b.pair_wires.items())
    assert (a.input_wires, a.on_wires, a.spec_runs) == (b.input_wires, b.on_wires, b.spec_runs)
