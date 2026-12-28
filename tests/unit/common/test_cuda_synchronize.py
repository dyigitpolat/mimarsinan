"""The wait for a card's queued work names the card. ``torch.cuda.synchronize()`` without a device waits for the current
one, which the toolchain never moves from card 0, so on another card a snapshot in host memory could be read before its
copies had landed. No card is used here: torch's calls are replaced and their arguments read."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import mimarsinan
from mimarsinan.common import diagnostics
from mimarsinan.tuning.orchestration import checkpoint_guard
from mimarsinan.tuning.orchestration.checkpoint_guard import CheckpointGuard, Handle


@pytest.fixture
def waited(monkeypatch):
    """The devices waited for, on a process that sees four cards and holds memory on cards 1 and 3."""
    seen: list = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device=None: {1: 512, 3: 1}.get(device, 0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: seen.append(device))
    return seen


class _Value:
    """A state entry on a device; its moves are recorded, none is made."""

    def __init__(self, device: str) -> None:
        self.device, self.is_cuda, self.moves = torch.device(device), device.startswith("cuda"), []

    def detach(self):
        return self

    def to(self, device, non_blocking=False):
        self.moves.append((str(device), non_blocking))
        return self


class TestTheWait:
    @pytest.mark.parametrize("where,cards", [
        (["cuda:1"], [1]), ([torch.device("cuda", 2)], [2]), (["cuda"], [0]), ([3], [3]), (["cpu"], []),
        ([_Value("cuda:2"), _Value("cuda:2"), _Value("cpu"), "cuda:1"], [1, 2])])
    def test_it_waits_once_for_each_named_card(self, waited, where, cards):
        diagnostics.synchronize_cuda(*where)
        assert waited == cards

    def test_without_a_name_it_waits_for_the_cards_the_process_holds_memory_on(self, waited):
        diagnostics.synchronize_cuda()
        assert waited == [1, 3]

    def test_without_cuda_it_does_nothing(self, waited, monkeypatch):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        diagnostics.synchronize_cuda("cuda:1")
        assert waited == []


class TestTheCheckpointGuard:
    def test_a_pinned_snapshot_waits_for_the_card_its_values_lie_on(self, waited, monkeypatch):
        values = {"w": _Value("cuda:2"), "b": _Value("cuda:2")}
        model = SimpleNamespace(state_dict=lambda: values)
        monkeypatch.setattr(checkpoint_guard, "_to_pinned_host", lambda value: value)
        monkeypatch.setattr(checkpoint_guard, "snapshot_model_state", lambda model, state: state)
        guard = CheckpointGuard(SimpleNamespace(model=model, device="cuda:2"), location="cpu_pinned")
        assert guard.snapshot().state == values
        assert waited == [2]

    def test_a_restore_waits_for_the_trainer_s_card(self, waited, monkeypatch):
        held = {}
        monkeypatch.setattr(checkpoint_guard, "restore_model_state",
                            lambda model, state, strict: held.update(state, waited=list(waited)))
        guard = CheckpointGuard(SimpleNamespace(model=None, device="cuda:3"), location="cpu_pinned")
        value = _Value("cpu")
        guard.restore(Handle({"w": value}, "full", "cpu_pinned"))
        assert value.moves == [("cuda:3", True)] and held["waited"] == [3]


def test_no_call_waits_without_a_card():
    """Every wait of the toolchain goes through ``synchronize_cuda`` or names its device."""
    root = Path(next(iter(mimarsinan.__path__)))
    bare = [f"{path.relative_to(root)}:{node.lineno}" for path in sorted(root.rglob("*.py"))
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "synchronize"
            and not node.args and not node.keywords]
    assert bare == []
