"""The SANA-FE plugin set is built once, by the session's first process, before a worker can load it."""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import pytest

import nevresim_tools
import sanafe_plugins
from integration import parity_harness


@pytest.fixture
def plugin_tree(tmp_path, monkeypatch):
    """A plugin source folder of two sources and an empty build folder, in place of the checkout's."""
    sources, build = tmp_path / "plugins", tmp_path / "build" / "plugins"
    sources.mkdir()
    build.mkdir(parents=True)
    for name in ("a.cpp", "b.cpp", "CMakeLists.txt"):
        (sources / name).write_text(name)
    header = tmp_path / "shared.hpp"
    header.write_text("shared")
    monkeypatch.setattr(sanafe_plugins, "SOURCE_DIR", sources)
    monkeypatch.setattr(sanafe_plugins, "BUILD_DIR", build)
    monkeypatch.setattr(sanafe_plugins, "SHARED_HEADERS", (header,))
    return SimpleNamespace(sources=sources, build=build, header=header)


def _write_libraries(when=None):
    for library in sanafe_plugins.plugin_libraries():
        library.parent.mkdir(parents=True, exist_ok=True)
        library.write_text("built")
        if when is not None:
            os.utime(library, (when, when))


@pytest.fixture
def builds(plugin_tree, monkeypatch):
    """The builds the session hook starts, each one writing a current library set."""
    started = []

    def build():
        started.append(True)
        _write_libraries()

    monkeypatch.setattr(sanafe_plugins, "build_sanafe_plugins", build)
    monkeypatch.setattr(sanafe_plugins.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(sanafe_plugins.shutil, "which", lambda name: f"/usr/bin/{name}")
    return started


def _session(collectonly=False, **attributes):
    return SimpleNamespace(option=SimpleNamespace(collectonly=collectonly), **attributes)


class TestTheSetsState:
    def test_the_libraries_are_the_ones_the_build_script_names(self):
        listed = {p.name for p in sanafe_plugins.plugin_libraries()}
        spec = sanafe_plugins.importlib.util.spec_from_file_location("_plugin_build_script", sanafe_plugins.BUILD_SCRIPT)
        script = sanafe_plugins.importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)
        assert listed == {p.name for p in script.expected_libraries()}
        assert sanafe_plugins.BUILD_DIR == script.PLUGIN_BUILD and sanafe_plugins.SOURCE_DIR == script.PLUGIN_SRC

    def test_a_missing_library_is_stale(self, plugin_tree):
        _write_libraries()
        assert sanafe_plugins.have_sanafe_plugins() and not sanafe_plugins.sanafe_plugins_stale()
        sanafe_plugins.plugin_libraries()[1].unlink()
        assert not sanafe_plugins.have_sanafe_plugins() and sanafe_plugins.sanafe_plugins_stale()

    @pytest.mark.parametrize("source", ["a.cpp", "CMakeLists.txt", "shared.hpp"])
    def test_a_library_older_than_a_source_is_stale(self, plugin_tree, source):
        _write_libraries()
        newer = plugin_tree.header if source == "shared.hpp" else plugin_tree.sources / source
        stamp = sanafe_plugins.plugin_libraries()[0].stat().st_mtime + 10
        os.utime(newer, (stamp, stamp))
        assert sanafe_plugins.sanafe_plugins_stale()


class TestTheSessionsOneBuild:
    def test_the_first_process_builds_a_stale_set_once(self, builds):
        sanafe_plugins.build_before_the_workers(_session())
        sanafe_plugins.build_before_the_workers(_session())
        assert builds == [True]

    def test_a_worker_never_builds(self, builds):
        sanafe_plugins.build_before_the_workers(_session(workerinput={"workerid": "gw0"}))
        assert builds == []

    def test_a_collection_builds_nothing(self, builds):
        sanafe_plugins.build_before_the_workers(_session(collectonly=True))
        assert builds == []

    def test_a_host_without_sanafe_builds_nothing(self, builds, monkeypatch):
        monkeypatch.setattr(sanafe_plugins.importlib.util, "find_spec", lambda name: None)
        sanafe_plugins.build_before_the_workers(_session())
        assert builds == []

    def test_a_failed_build_is_a_warning_that_names_the_remedy(self, builds, monkeypatch):
        def failed():
            raise subprocess.CalledProcessError(1, "cmake", stderr="no network")

        monkeypatch.setattr(sanafe_plugins, "build_sanafe_plugins", failed)
        with pytest.warns(UserWarning, match="build_sanafe_plugins.py(.|\n)*no network"):
            sanafe_plugins.build_before_the_workers(_session())


@pytest.fixture
def no_process(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: pytest.fail("a test started a build or an installation"))


class TestABackendTest:
    def test_it_refuses_a_stale_set_by_name_and_never_builds(self, plugin_tree, monkeypatch, no_process):
        monkeypatch.setattr(sanafe_plugins.importlib.util, "find_spec", lambda name: object())
        _write_libraries(when=1.0)
        with pytest.raises(pytest.fail.Exception, match="older than their sources; run python scripts/build_sanafe"):
            parity_harness.ensure_sanafe()

    @pytest.mark.parametrize("package,missing", [
        (object(), r"plugins \['liba.so', 'libb.so'\] are not built.*build_sanafe_plugins.py"),
        (None, "sanafe package is not installed: run make install SANAFE=1")])
    def test_it_skips_by_name_what_is_absent_and_installs_nothing(self, plugin_tree, monkeypatch, no_process, package,
                                                                 missing):
        monkeypatch.setattr(sanafe_plugins.importlib.util, "find_spec", lambda name: package)
        with pytest.raises(pytest.skip.Exception, match=missing):
            parity_harness.ensure_sanafe()

    def test_nevresim_skips_by_name_without_its_sources_or_a_compiler(self, tmp_path, monkeypatch):
        """A checkout without its submodule holds an empty nevresim folder."""
        (tmp_path / "nevresim").mkdir()
        monkeypatch.setattr(nevresim_tools, "missing_compiler", lambda: "")
        monkeypatch.setattr(nevresim_tools, "NEVRESIM_ROOT", tmp_path / "nevresim")
        with pytest.raises(pytest.skip.Exception, match="git submodule update --init nevresim"):
            parity_harness.ensure_nevresim_ready()
        (tmp_path / "nevresim" / "include" / "simulator").mkdir(parents=True)
        monkeypatch.setattr(nevresim_tools, "missing_compiler", lambda: "no C++20 compiler runs here")
        with pytest.raises(pytest.skip.Exception, match="no C..20 compiler"):
            parity_harness.ensure_nevresim_ready()
