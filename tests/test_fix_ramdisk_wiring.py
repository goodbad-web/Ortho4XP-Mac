import queue
import runpy
import signal
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import Ortho4XP as APP
import O4_RAMDisk_Utils as RAM


@pytest.fixture
def startup(monkeypatch, tmp_path):
    if RAM.fcntl is None:
        pytest.skip("POSIX file locking is unavailable")
    lock_path = tmp_path / "ramdisk.lock"
    monkeypatch.setattr(RAM.sys, "platform", "darwin")
    monkeypatch.setattr(RAM, "_lock_path", lambda: lock_path)
    monkeypatch.setattr(RAM, "_ACTIVE_SESSION", None)
    monkeypatch.setattr(APP.FNAMES, "Ortho4XP_dir", str(tmp_path))
    for name in (
        "Utils_dir", "Preview_dir", "Provider_dir", "Extent_dir", "Filter_dir",
        "OSM_dir", "Mask_dir", "Imagery_dir", "Elevation_dir", "Geotiff_dir",
        "Patch_dir", "Tile_dir", "Tmp_dir",
    ):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.setattr(APP.FNAMES, name, str(directory))
    for name in (
        "initialize_extents_dict", "initialize_color_filters_dict",
        "initialize_providers_dict", "initialize_combined_providers_dict",
    ):
        monkeypatch.setattr(APP.IMG, name, Mock())
    monkeypatch.setattr(APP.IMG, "providers_dict", {"BI": {}})
    monkeypatch.setattr(APP.IMG, "combined_providers_dict", {})
    monkeypatch.setattr(APP.CFG, "Tile", lambda *args: SimpleNamespace())
    monkeypatch.setattr(APP.UI, "use_ram_disk", True)
    monkeypatch.setattr(APP.UI, "red_flag", False)
    monkeypatch.setattr(APP.UI, "last_operation_cancelled", False)
    monkeypatch.setattr(APP.UI, "ui_text", lambda english, japanese: english)
    monkeypatch.setattr(signal, "signal", Mock())
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(
        RAM.subprocess, "run",
        lambda *args, **kwargs: pytest.fail("Unexpected storage subprocess"),
    )

    events = []

    def assert_locked():
        with lock_path.open("a+") as other:
            with pytest.raises(BlockingIOError):
                RAM.fcntl.flock(other, RAM.fcntl.LOCK_EX | RAM.fcntl.LOCK_NB)

    def recover():
        assert_locked()
        events.append("recover")

    def mount(**kwargs):
        assert_locked()
        events.append("mount")
        monkeypatch.setattr(RAM, "_ACTIVE_SESSION", object())
        return True

    def cleanup(session):
        assert_locked()
        events.append("cleanup")
        return True

    unmount = RAM.unmount_ram_disk

    def checked_unmount(**kwargs):
        result = unmount(**kwargs)
        assert_locked()
        events.append("unmount returned")
        return result

    monkeypatch.setattr(RAM, "recover_orphaned_symlinks", recover)
    monkeypatch.setattr(RAM, "mount_ram_disk", mount)
    monkeypatch.setattr(RAM, "_cleanup_session", cleanup)
    monkeypatch.setattr(RAM, "unmount_ram_disk", checked_unmount)

    def run(*args):
        monkeypatch.setattr(sys, "argv", [APP.__file__, *args])
        return runpy.run_path(APP.__file__, run_name="__main__")

    return SimpleNamespace(
        run=run, events=events, assert_locked=assert_locked, lock_path=lock_path,
    )


@pytest.mark.parametrize("crash", [False, True])
def test_cli_holds_storage_lock_through_cleanup(startup, monkeypatch, capsys, crash):
    def build(tile):
        startup.assert_locked()
        startup.events.append("build")
        if crash:
            raise RuntimeError("synthetic build failure")
        return APP.OSM.OSM_COMPLETE

    monkeypatch.setattr(APP.TILE, "build_continuous", build)
    if crash:
        with pytest.raises(SystemExit) as error:
            startup.run("35", "139", "BI", "16")
        assert error.value.code == 1
        assert "synthetic build failure" in capsys.readouterr().out
    else:
        startup.run("35", "139", "BI", "16")

    assert startup.events == ["recover", "mount", "build", "cleanup", "unmount returned"]
    assert RAM._LOCK_HANDLE is None
    with startup.lock_path.open("a+") as other:
        RAM.fcntl.flock(other, RAM.fcntl.LOCK_EX | RAM.fcntl.LOCK_NB)


@pytest.mark.parametrize("crash", [False, True])
def test_gui_mainloop_exit_releases_storage_lock(startup, monkeypatch, crash):
    gui = SimpleNamespace(protocol=Mock(), exit_prg=Mock())

    def mainloop():
        startup.assert_locked()
        startup.events.append("mainloop")
        if crash:
            raise RuntimeError("synthetic GUI failure")
        close_callback = gui.protocol.call_args.args[1]
        close_callback()

    gui.mainloop = mainloop
    monkeypatch.setattr(APP.GUI, "Ortho4XP_GUI", lambda: gui)
    if crash:
        with pytest.raises(RuntimeError, match="synthetic GUI failure"):
            startup.run()
    else:
        startup.run()

    gui.protocol.assert_called_once_with("WM_DELETE_WINDOW", gui.exit_prg)
    assert gui.exit_prg.call_count == (0 if crash else 1)
    assert startup.events == ["recover", "mount", "mainloop", "cleanup", "unmount returned"]
    assert RAM._LOCK_HANDLE is None


def test_startup_reports_storage_lock_contention(startup, monkeypatch, capsys):
    monkeypatch.setattr(APP.UI, "use_ram_disk", False)
    with startup.lock_path.open("a+") as other:
        RAM.fcntl.flock(other, RAM.fcntl.LOCK_EX | RAM.fcntl.LOCK_NB)
        with pytest.raises(SystemExit) as error:
            startup.run("35", "139", "BI", "16")

    assert error.value.code == 1
    assert "Another Ortho4XP RAM disk operation is already running." in capsys.readouterr().out
    assert startup.events == []
    assert RAM._LOCK_HANDLE is None


@pytest.mark.parametrize("cancel", [False, True])
def test_parallel_parent_flushes_only_after_batch_join(monkeypatch, tmp_path, cancel):
    tile_utils = APP.TILE
    coords = [(35, 139), (36, 139), (37, 139)]
    events = []
    cancelled = False

    class ResultQueue(queue.Queue):
        def close(self):
            pass

        def join_thread(self):
            pass

    class Process:
        def __init__(self, target, args, name):
            payload, self.results = args
            self.coords = (payload["lat"], payload["lon"])
            self.joined = False

        def start(self):
            events.append(("start", self.coords))
            self.results.put((*self.coords, APP.OSM.OSM_COMPLETE, None))

        def is_alive(self):
            return False

        def join(self, timeout=None):
            nonlocal cancelled
            if not self.joined:
                events.append(("join", self.coords))
                self.joined = True
                if cancel and self.coords == coords[1]:
                    cancelled = True

    def flush(lat, lon):
        events.append(("flush", (lat, lon)))
        return (lat, lon) != coords[0]

    context = SimpleNamespace(Queue=ResultQueue, Process=Process)
    monkeypatch.setattr(tile_utils.multiprocessing, "get_context", lambda name: context)
    monkeypatch.setattr(tile_utils.UI, "is_cancel_requested", lambda: cancelled)
    monkeypatch.setattr(tile_utils.UI, "vprint", Mock())
    log = Mock()
    monkeypatch.setattr(tile_utils.UI, "lvprint", log)
    monkeypatch.setattr(tile_utils.UI, "exit_message_and_bottom_line", Mock())
    monkeypatch.setattr(RAM, "flush_tile_imagery", flush)

    tile = SimpleNamespace(custom_build_dir=str(tmp_path) + "/")
    result = tile_utils._build_tile_list_parallel(
        tile, coords, False, False, False, True, False, False, 2
    )

    expected = [
        ("start", coords[0]), ("start", coords[1]),
        ("join", coords[0]), ("join", coords[1]),
    ]
    if not cancel:
        expected += [
            ("flush", coords[0]), ("flush", coords[1]),
            ("start", coords[2]), ("join", coords[2]), ("flush", coords[2]),
        ]
    assert events == expected
    assert result == (APP.OSM.OSM_FAILED if cancel else APP.OSM.OSM_COMPLETE)
    assert log.call_count == (0 if cancel else 1)


def test_gui_passes_owned_candidates_from_both_roots(monkeypatch, tmp_path):
    lat, lon, zoom = 35, 139, 16
    inside = APP.GUI.GEO.wgs84_to_orthogrid(lat + 0.5, lon + 0.5, zoom)
    edge = APP.GUI.GEO.wgs84_to_orthogrid(lat + 0.5, lon + 1, zoom)
    ram = tmp_path / "ram" / "Orthophotos"
    ssd = tmp_path / "Orthophotos_backup"
    logical_root = tmp_path / "Orthophotos"
    logical_root.symlink_to(ram, target_is_directory=True)
    # An explicit layout below a coordinate folder that the default walk prunes.
    relative_layout = "+37+141/custom"
    providers = {"C": {"code": "C", "imagery_dir": str(logical_root / relative_layout)}}
    monkeypatch.setattr(APP.FNAMES, "Imagery_dir", str(logical_root))
    monkeypatch.setattr(APP.IMG, "providers_dict", providers)
    monkeypatch.setattr(RAM, "imagery_cache_roots", lambda: (str(ram), str(ssd)))
    remove = Mock(return_value=True)
    monkeypatch.setattr(RAM, "remove_imagery_cache_files", remove)

    expected = []
    for root, ext in ((ram, "jpg"), (ssd, "webp")):
        directory = root / relative_layout / f"C_{zoom}"
        directory.mkdir(parents=True)
        owned = directory / APP.FNAMES.imagery_file_name_from_attributes(
            *inside, zoom, "C", ext
        )
        owned.touch()
        expected.append(owned)
        (directory / APP.FNAMES.imagery_file_name_from_attributes(*edge, zoom, "C")).touch()

    APP.GUI.Ortho4XP_Earth_Preview._delete_imagery_cache(None, lat, lon)

    remove.assert_called_once_with(expected)
