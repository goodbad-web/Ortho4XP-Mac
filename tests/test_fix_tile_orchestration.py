import errno
import queue
import signal
import subprocess
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest


SRC_ROOT = Path(__file__).parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import O4_Tile_Utils as TILE  # noqa: E402
import O4_Config_Utils as CFG  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_operation(monkeypatch, tmp_path):
    monkeypatch.setattr(TILE.UI, "active_cancel_event", None)
    monkeypatch.setattr(TILE.UI, "cancel_reason", None)
    monkeypatch.setattr(TILE.UI, "is_working", False)
    monkeypatch.setattr(TILE.UI, "is_building_all", False)
    monkeypatch.setattr(TILE.UI, "red_flag", False)
    monkeypatch.setattr(TILE.UI, "gui", None)
    monkeypatch.setattr(TILE.UI, "write_build_log", False)
    monkeypatch.setattr(TILE.UI, "Ortho4XP_dir", str(tmp_path))
    monkeypatch.setattr(TILE.FNAMES, "Mask_dir", str(tmp_path / "Masks"))


class InlineResultQueue(queue.Queue):
    def close(self):
        pass

    def join_thread(self):
        pass


class InlineTileProcess:
    """Exercise the subprocess target and queue without a heavyweight spawn."""

    def __init__(self, target, args, name):
        self.target = target
        self.args = args

    def start(self):
        self.target(*self.args)

    def is_alive(self):
        return False

    def join(self, timeout=None):
        pass


@pytest.mark.parametrize("second_fails", [False, True])
def test_parallel_batch_receives_child_result_and_reason(
    monkeypatch, tmp_path, second_fails
):
    context = SimpleNamespace(Queue=InlineResultQueue, Process=InlineTileProcess)
    monkeypatch.setattr(TILE.multiprocessing, "get_context", lambda name: context)
    logs = []
    monkeypatch.setattr(
        TILE.UI, "lvprint", lambda level, *args: logs.append(" ".join(map(str, args)))
    )

    def worker_impl(payload):
        lat, lon = payload["lat"], payload["lon"]
        if lat == 3 and second_fails:
            return lat, lon, TILE.OSM.OSM_FAILED, "synthetic mesh failure"
        return lat, lon, TILE.OSM.OSM_COMPLETE, None

    monkeypatch.setattr(TILE, "_parallel_tile_worker_impl", worker_impl)
    tile = SimpleNamespace(custom_build_dir=str(tmp_path) + "/", max_parallel_tiles=2)

    result = TILE.build_tile_list(
        tile, [(1, 2), (3, 4)], False, False, False, False, False, False
    )

    assert result == (TILE.OSM.OSM_FAILED if second_fails else TILE.OSM.OSM_COMPLETE)
    assert any("synthetic mesh failure" in line for line in logs) == second_fails
    assert all("worker exited without a result" not in line for line in logs)


def test_grouped_rollback_preserves_shared_artifacts(tmp_path, monkeypatch):
    tile = CFG.Tile(1, 2, str(tmp_path / "grouped"))
    build_dir = Path(tile.build_dir)
    dds = build_dir / "textures" / "100_200_BI16.dds"
    terrain = build_dir / "terrain" / "100_200_BI16.ter"
    for artifact in (dds, terrain):
        artifact.parent.mkdir(parents=True)
        artifact.write_bytes(b"prior grouped output")

    def failed_pipeline(current_tile):
        assert dds.read_bytes() == terrain.read_bytes() == b"prior grouped output"
        dds.unlink()
        terrain.write_bytes(b"partial output")
        return TILE.OSM.OSM_FAILED

    monkeypatch.setattr(TILE, "_run_pipeline_once", failed_pipeline)

    assert TILE._build_all(tile, include_overlays=False) == TILE.OSM.OSM_FAILED
    assert dds.read_bytes() == terrain.read_bytes() == b"prior grouped output"
    assert not Path(TILE._transaction_marker_path(tile)).exists()


@pytest.mark.parametrize("parallel", [False, True])
def test_mesh_survives_until_dsf_in_same_batch(tmp_path, monkeypatch, parallel):
    tile = CFG.Tile(1, 2, str(tmp_path / "Tiles") + "/")
    mesh = Path(TILE.FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon))

    def build_mesh(current_tile):
        mesh.write_bytes(b"current mesh")
        return TILE.OSM.OSM_COMPLETE

    def build_dsf(current_tile, persist_config=True):
        assert mesh.read_bytes() == b"current mesh"
        return TILE.OSM.OSM_COMPLETE

    monkeypatch.setattr(TILE.MESH, "build_mesh", build_mesh)
    monkeypatch.setattr(TILE, "_build_tile", build_dsf)
    if parallel:
        lat, lon, result, reason = TILE._parallel_tile_worker_impl({
            "lat": tile.lat,
            "lon": tile.lon,
            "custom_build_dir": tile.custom_build_dir,
            "do_mesh": True,
            "do_dsf": True,
        })
        assert (lat, lon) == (tile.lat, tile.lon)
        assert reason is None
    else:
        result = TILE.build_tile_list(
            tile, [(tile.lat, tile.lon)], False, True, False, True, False, False
        )

    assert result == TILE.OSM.OSM_COMPLETE
    assert mesh.read_bytes() == b"current mesh"
    assert not Path(TILE._transaction_marker_path(tile)).exists()


def test_download_workers_stop_after_slot_count_decreases(tmp_path, monkeypatch):
    tile = SimpleNamespace(lat=1, lon=2, build_dir=str(tmp_path), grouped=False)
    Path(TILE.FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon)).touch()
    monkeypatch.setattr(TILE, "max_download_slots", 3)
    monkeypatch.setattr(TILE, "skip_downloads", False)
    monkeypatch.setattr(TILE, "skip_converts", True)
    monkeypatch.setattr(
        TILE.IMG, "initialize_local_combined_providers_dict", lambda tile: True
    )
    started = threading.Event()
    launched = []
    queues = []
    launch = TILE.parallel_launch

    def launch_downloaders(task, download_queue, nbr_workers, progress=None):
        queues.append(download_queue)
        launch_workers = launch(task, download_queue, nbr_workers, progress)
        launched.extend(launch_workers)
        started.set()
        return launch_workers

    def fail_dsf(current_tile, download_queue):
        if not started.wait(3):
            return 0
        # The failed producer never reaches DSF's normal quit marker.
        TILE.max_download_slots = 1
        return 0

    monkeypatch.setattr(TILE, "parallel_launch", launch_downloaders)
    monkeypatch.setattr(TILE.DSF, "build_dsf", fail_dsf)
    results = []
    build = threading.Thread(
        target=lambda: results.append(TILE._build_tile(tile, persist_config=False)),
        daemon=True,
    )
    build.start()
    try:
        build.join(timeout=4)
        assert not build.is_alive()
        assert len(launched) == 3 and all(not worker.is_alive() for worker in launched)
        assert TILE.max_download_slots == 1
        assert results == [0]
    finally:
        # Unblock workers even if the regression reappears.
        if build.is_alive() and queues:
            for worker in launched:
                if worker.is_alive():
                    queues[0].put("quit")
            build.join(timeout=2)


def test_serial_partial_config_uses_batch_defaults_for_each_tile(tmp_path, monkeypatch):
    custom_dir = str(tmp_path / "Tiles") + "/"
    coordinates = [(1, 2), (3, 4)]
    tile = CFG.Tile(*coordinates[0], custom_dir)
    tile.custom_dem = "batch-dem.tif"
    tile.zone_list = []
    tile.max_parallel_tiles = 1
    configs = (
        "custom_dem=tile-a.tif\nzone_list.append([[0, 1, 2], 18, 'BI'])\n",
        "default_zl=16\n",
    )
    for (lat, lon), config in zip(coordinates, configs):
        build_dir = Path(TILE.FNAMES.build_dir(lat, lon, custom_dir))
        build_dir.mkdir(parents=True)
        cfg_file = build_dir / f"Ortho4XP_{TILE.FNAMES.short_latlon(lat, lon)}.cfg"
        cfg_file.write_text(config, encoding="utf-8")
    seen = []

    def build_vector(current_tile):
        seen.append((current_tile.custom_dem, len(current_tile.zone_list)))
        return TILE.OSM.OSM_COMPLETE

    monkeypatch.setattr(TILE.VMAP, "build_poly_file", build_vector)

    result = TILE.build_tile_list(
        tile, coordinates, True, False, False, False, False, True
    )

    assert result == TILE.OSM.OSM_COMPLETE
    assert seen == [("tile-a.tif", 1), ("batch-dem.tif", 0)]


def test_tensorops_sigkill_after_dds_write_retries_only_missing_output(
    tmp_path, monkeypatch
):
    helper = tmp_path / "fake-tensorops"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import json, os, signal, sys\n"
        "from pathlib import Path\n"
        "items = json.loads(Path(sys.argv[2]).read_text())['items']\n"
        "Path(items[0]['output']).write_bytes(b'DDS complete')\n"
        "os.kill(os.getpid(), signal.SIGKILL)\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)

    def spec(name):
        temporary = str(tmp_path / f"{name}.gpu.tmp.dds")
        return {
            "item": name,
            "request": {"output": temporary},
            "temporary_path": temporary,
            "final_path": str(tmp_path / f"{name}.dds"),
            "input_size": (2, 2),
            "target_format": "BC1",
        }

    def validate_dds(path, **kwargs):
        candidate = Path(path)
        valid = candidate.is_file() and candidate.read_bytes() == b"DDS complete"
        return valid, None if valid else "missing_dds"

    monkeypatch.setattr(TILE.IMG, "validate_dds_file", validate_dds)
    specs = [spec("written"), spec("missing")]

    result = TILE._run_tensorops_direct_dds_batch(str(helper), "pack", specs)

    assert result["signal"] == signal.SIGKILL
    assert result["batch_success"] == result["batch_failed"] == 1
    assert result["failed_items"] == ["missing"]
    assert result["failed_specs"] == [specs[1]]
    assert (tmp_path / "written.dds").read_bytes() == b"DDS complete"
    assert not (tmp_path / "missing.dds").exists()


@pytest.mark.parametrize("error", [
    "shared_memory_unavailable",
    "shared_memory_unavailable:shm_open",
    "shared_memory_unavailable:mmap",
])
def test_unavailable_shared_memory_retries_failed_items_and_disables_transport(
    tmp_path, monkeypatch, error
):
    runner = object.__new__(TILE._StreamingConversionRunner)
    runner.metrics = None
    runner.dds_format = "BC1"
    runner.capabilities = {}
    runner.shared_memory_enabled = True
    runner.shared_memory_budget = TILE.SHMEM.SharedMemoryBudget(32)
    runner.shared_memory_session_id = "test"
    runner.gpu_parallelism = 2
    runner._shared_specs_inflight = []
    calls = []
    released = []

    def make_path_spec(task_id, item, dds_format):
        temporary = str(tmp_path / (task_id + ".gpu.tmp.dds"))
        return {
            "task_id": task_id,
            "request": {"id": task_id, "output": temporary},
            "temporary_path": temporary,
            "final_path": str(tmp_path / (task_id + ".dds")),
            "target_format": dds_format,
            "input_size": (2, 2),
        }

    def make_shared_spec(spec, budget, generation, max_buffer_bytes):
        task_id = spec["task_id"]
        assert budget.acquire(8)
        return dict(
            spec,
            request=dict(
                spec["request"],
                input_shared_memory={},
                output_shared_memory={},
                generation=generation,
            ),
            input_region=SimpleNamespace(
                close=lambda: released.append((task_id, "input"))
            ),
            output_region=SimpleNamespace(
                close=lambda: released.append((task_id, "output")),
                read=lambda size: b"DDS shared"[:size],
            ),
            shared_memory_bytes=8,
        )

    def convert_batch(requests, *, transport, **kwargs):
        calls.append((transport, [request["id"] for request in requests]))
        if transport == "shared_memory":
            return {"results": [
                {"id": "shared-ok", "ok": True, "used_bytes": len(b"DDS shared")},
                {"id": "retry", "ok": False, "error": error},
            ]}
        for request in requests:
            assert "input_shared_memory" not in request
            assert "output_shared_memory" not in request
            Path(request["output"]).write_bytes(b"DDS path")
        return {
            "results": [{"id": request["id"], "ok": True} for request in requests]
        }

    runner.gpu_server = SimpleNamespace(gpu_disabled=False, convert_batch=convert_batch)
    monkeypatch.setattr(TILE, "_build_streaming_gpu_spec", make_path_spec)
    monkeypatch.setattr(TILE, "_shared_memory_spec", make_shared_spec)
    monkeypatch.setattr(
        TILE.IMG, "validate_dds_bytes", lambda data, **kw: (data == b"DDS shared", None)
    )
    monkeypatch.setattr(
        TILE.IMG, "validate_dds_file", lambda path, **kw: (Path(path).is_file(), None)
    )

    results = runner._dispatch_gpu([
        TILE.ConversionTask("shared-ok", ()), TILE.ConversionTask("retry", ())
    ])
    next_results = runner._dispatch_gpu([TILE.ConversionTask("next", ())])

    assert all(result.ok for result in results.values()) and next_results["next"].ok
    assert calls == [
        ("shared_memory", ["shared-ok", "retry"]),
        ("path", ["retry"]),
        ("path", ["next"]),
    ]
    assert (tmp_path / "shared-ok.dds").read_bytes() == b"DDS shared"
    assert (tmp_path / "retry.dds").read_bytes() == b"DDS path"
    assert not runner.shared_memory_enabled
    assert runner.shared_memory_budget.snapshot()["in_use_bytes"] == 0
    assert sorted(released) == [
        ("retry", "input"),
        ("retry", "output"),
        ("shared-ok", "input"),
        ("shared-ok", "output"),
    ]


@pytest.mark.parametrize("cancel", [False, True])
def test_cpu_pool_exits_when_result_will_never_arrive(cancel):
    script = """
import signal
import sys
import threading
import time

sys.path.insert(0, sys.argv[1])
from O4_Parallel_Utils import ReusableMultiprocessingPool, UI

with ReusableMultiprocessingPool(1) as pool:
    if sys.argv[2] == "True":
        UI.begin_operation(threading.Event())
        timer = threading.Timer(0.3, UI.cancel_operation)
        timer.start()
        try:
            assert pool.run(time.sleep, [(30,)]) == 0
        finally:
            timer.join()
    else:
        assert pool.run(signal.raise_signal, [(signal.SIGKILL,)]) == 0
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(SRC_ROOT), str(cancel)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=8,
    )
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("cancel", [False, True])
def test_direct_dds_kills_child_without_output(cancel, monkeypatch):
    monkeypatch.setattr(TILE, "_DIRECT_DDS_TIMEOUT_SECONDS", 0.5)
    event = threading.Event()
    monkeypatch.setattr(TILE.UI, "active_cancel_event", event)
    timer = threading.Timer(0.25, event.set)
    if cancel:
        timer.start()
    try:
        result, timing = TILE._run_direct_dds_child(
            [sys.executable, "-c", "import time; time.sleep(30)"]
        )
    finally:
        if cancel:
            timer.join()
    assert result.returncode == -signal.SIGKILL
    assert timing["stop_reason"] == ("cancelled" if cancel else "ashelper_timeout")


def test_standalone_streaming_start_failure_closes_resident_helper(
    tmp_path, monkeypatch
):
    helper_path = tmp_path / "Utils" / "mac" / "ASHelper"
    helper_path.parent.mkdir(parents=True)
    helper_path.touch(mode=0o755)
    events = []
    server = SimpleNamespace(
        start=lambda: events.append("start"), close=lambda: events.append("close")
    )

    def fail_pool(*args, **kwargs):
        raise OSError("could not start CPU workers")

    monkeypatch.setattr(TILE, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(TILE, "_ashelper_capabilities", lambda _: {"metal_available": True})
    monkeypatch.setattr(TILE, "ASHelperJSONLServer", lambda *args, **kwargs: server)
    monkeypatch.setattr(TILE, "_conversion_worker_config", lambda *args: {})
    monkeypatch.setattr(TILE, "ReusableMultiprocessingPool", fail_pool)

    tile = SimpleNamespace(dds_converter="TextureConverter", use_gpu_acceleration=True)
    with pytest.raises(OSError, match="could not start CPU workers"):
        TILE._StreamingConversionRunner(tile)
    assert events == ["start", "close"]


@pytest.mark.parametrize("change", ["none", "destroyed", "reopened", "reselected"])
def test_batch_selection_changes_only_on_tk_thread(change, monkeypatch):
    callbacks = queue.Queue()
    deleted = []
    key = (1, 2)
    alive = True
    main_thread = threading.current_thread()

    def exists():
        assert threading.current_thread() is main_thread
        return alive

    window = SimpleNamespace(
        dico_tiles_todo={key: 7},
        winfo_exists=exists,
        canvas=SimpleNamespace(delete=deleted.append),
    )
    gui = SimpleNamespace(
        earth_window=window, after=lambda delay, callback: callbacks.put(callback)
    )
    monkeypatch.setattr(TILE.UI, "gui", gui)
    complete = TILE._batch_tile_completion_callback()
    worker = threading.Thread(target=complete, args=key)
    worker.start()
    worker.join(timeout=1)
    assert deleted == []
    if change == "destroyed":
        alive = False
    elif change == "reopened":
        gui.earth_window = SimpleNamespace(dico_tiles_todo={key: 7})
    elif change == "reselected":
        window.dico_tiles_todo[key] = 8

    callbacks.get_nowait()()

    assert deleted == ([7] if change == "none" else [])
    assert (key in gui.earth_window.dico_tiles_todo) == (change != "none")


@pytest.mark.parametrize("mode", ["first-build", "all-in-one", "manifest-error"])
def test_muxp_manifest_precedes_dsf_publication_and_preserves_base(
    mode, tmp_path, monkeypatch
):
    import O4_RAMDisk_Utils as RAMDisk

    tile = CFG.Tile(1, 2, str(tmp_path / "Tiles") + "/")
    tile.muxp_enabled = True
    build_dir = Path(tile.build_dir)
    mesh = Path(TILE.FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon))
    dsf = build_dir / "Earth nav data" / (TILE.FNAMES.long_latlon(1, 2) + ".dsf")
    staged = Path(str(dsf) + ".tmp")
    manifest = build_dir / "Ortho4XP_muxp.json"
    manifest_tmp = Path(str(manifest) + ".tmp")
    dsf.parent.mkdir(parents=True)
    if mode != "first-build":
        dsf.write_bytes(b"old dsf")
        manifest.write_text("old manifest")

    def generate_dsf(*args):
        staged.write_bytes(b"pre-muxp dsf")
        return 1

    def apply_to_staged_dsf(current_tile, path):
        Path(path).write_bytes(b"patched dsf")
        current_tile._muxp_result = SimpleNamespace(changed=True)

    def publish_manifest(current_tile):
        assert staged.read_bytes() == b"patched dsf"
        if mode == "manifest-error":
            assert dsf.read_bytes() == b"old dsf"
            manifest_tmp.write_text("incomplete manifest")
            raise OSError(errno.ENOSPC, "manifest write failed")
        assert not dsf.exists()
        manifest.write_text("new manifest")

    monkeypatch.setattr(TILE, "skip_downloads", True)
    monkeypatch.setattr(TILE.UI, "cleaning_level", 1)
    monkeypatch.setattr(TILE.IMG, "initialize_local_combined_providers_dict", lambda _: True)
    monkeypatch.setattr(TILE.DSF, "build_dsf", generate_dsf)
    monkeypatch.setattr(TILE.MUXP, "apply_to_staged_dsf", apply_to_staged_dsf)
    monkeypatch.setattr(TILE.MUXP, "publish_manifest", publish_manifest)
    monkeypatch.setattr(RAMDisk, "flush_tile_imagery", lambda *args: True)

    if mode == "all-in-one":
        transaction = TILE._BuildTransaction(tile)
        mesh.touch()
        with transaction.active_for(tile):
            result = TILE.build_tile(tile, persist_config=False)
        transaction.cleanup()
    else:
        mesh.touch()
        result = TILE.build_tile(tile, persist_config=False)

    backups = list((build_dir / "muxp_backups").glob("*.dsf"))
    assert len(backups) == 1
    assert backups[0].read_bytes() == (
        b"pre-muxp dsf" if mode == "first-build" else b"old dsf"
    )
    if mode == "manifest-error":
        assert result == 0
        assert dsf.read_bytes() == b"old dsf"
        assert manifest.read_text() == "old manifest"
    else:
        assert result == 1
        assert dsf.read_bytes() == b"patched dsf"
        assert manifest.read_text() == "new manifest"
    assert not manifest_tmp.exists()
    assert not staged.exists()


def test_dsf_enospc_closes_file_before_transaction_rollback(tmp_path, monkeypatch):
    tile = CFG.Tile(1, 2, str(tmp_path / "Tiles") + "/")
    build_dir = Path(tile.build_dir)
    build_dir.mkdir(parents=True)
    Path(TILE.FNAMES.mesh_file(tile.build_dir, 1, 2)).touch()
    streams = []

    def fail_dsf(*args):
        stream = (tmp_path / "test.dsf.tmp").open("wb")
        streams.append(weakref.ref(stream))
        raise OSError(errno.ENOSPC, "DSF write failed")

    rollback = TILE._finish_standalone_build_transaction

    def check_rollback(transaction, succeeded):
        assert len(streams) == 1 and streams[0]() is None
        rollback(transaction, succeeded)

    monkeypatch.setattr(TILE, "skip_downloads", True)
    monkeypatch.setattr(TILE.IMG, "initialize_local_combined_providers_dict", lambda _: True)
    monkeypatch.setattr(TILE.DSF, "build_dsf", fail_dsf)
    monkeypatch.setattr(TILE, "_finish_standalone_build_transaction", check_rollback)

    assert TILE.build_tile(tile, persist_config=False) == 0
