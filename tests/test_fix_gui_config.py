from concurrent.futures import Future
from pathlib import Path
import queue
import runpy
import signal
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

import Ortho4XP as APP
from Ortho4XP import CFG, FNAMES, GUI


def test_tile_config_accepts_list_and_legacy_literals_without_evaluating(tmp_path):
    config = tmp_path / "Ortho4XP.cfg"
    config.write_text(
        "zone_list = [[[0, 1], 16, 'BI']]\n"
        "zone_list=[] + []\n"
        "zone_list.append(([2, 3], 17, 'GO2')) # legacy\n"
        "zone_list.append(list())\n",
        encoding="utf-8",
    )
    tile = CFG.Tile(34, 133, str(tmp_path))
    assert tile.read_from_config(config) == 1
    assert tile.zone_list == [[[0, 1], 16, "BI"], ([2, 3], 17, "GO2")]
    with pytest.raises(ValueError, match=r"Ortho4XP.cfg:2: zone_list"):
        tile.read_from_config(config, strict=True)
    assert CFG.Tile(34, 133, str(tmp_path)).zone_list == CFG.zone_list


def test_config_dialog_loads_legacy_zones_as_literals(tmp_path):
    (tmp_path / "Ortho4XP.cfg").write_text(
        "zone_list.append(([2, 3], 17, 'GO2'))\n"
        "zone_list.append(list())\n",
        encoding="utf-8",
    )
    zone_widget = Mock()
    dialog = SimpleNamespace(
        parent=SimpleNamespace(
            get_lat_lon=lambda: (34, 133),
            custom_build_dir_entry=SimpleNamespace(get=lambda: str(tmp_path)),
        ),
        v_={"zone_list": zone_widget},
    )
    CFG.Ortho4XP_Config.load_tile_cfg(dialog)
    zone_widget.set.assert_called_once_with("[([2, 3], 17, 'GO2')]")


def test_gsi_scan_forwards_options_to_worker(tmp_path, monkeypatch):
    dialog = GUI.Ortho4XP_GSI_DEM.__new__(GUI.Ortho4XP_GSI_DEM)
    dialog.worker_thread = None
    dialog.result_queue = queue.Queue()
    dialog.input_dir = Mock(get=lambda: str(tmp_path))
    dialog.apply_button = Mock()
    dialog._set_running = Mock()
    dialog.progress_var = Mock()
    dialog.status_var = Mock()
    scan = Mock(return_value="catalog")
    monkeypatch.setattr(GUI.GSI, "scan_gsi_input", scan)
    assert dialog.scan_input() == 1
    dialog.worker_thread.join(timeout=2)
    scan.assert_called_once_with(
        tmp_path,
        write_catalog=True,
        incremental=True,
        progress=dialog._progress_callback,
        cancel_event=dialog.cancel_event,
    )
    assert dialog.result_queue.get_nowait() == ("result", "catalog", None)


def test_gsi_prefers_saved_tile_storage_format(tmp_path, monkeypatch):
    monkeypatch.setattr(CFG, "gsi_dem_storage_format", "compact_int16")
    dialog = GUI.Ortho4XP_GSI_DEM.__new__(GUI.Ortho4XP_GSI_DEM)
    dialog.parent = SimpleNamespace(
        get_lat_lon=lambda: (34, 133),
        custom_build_dir=Mock(get=lambda: str(tmp_path)),
    )
    assert dialog._configured_storage_format() == "compact_int16"
    (tmp_path / "Ortho4XP_+34+133.cfg").write_text(
        "gsi_dem_storage_format=float32_legacy\n", encoding="utf-8"
    )
    assert dialog._configured_storage_format() == "float32_legacy"


def test_tile_config_strips_whitespace_before_conversion(tmp_path):
    config = tmp_path / "Ortho4XP.cfg"
    config.write_text("fill_nodata = True\n default_zl = 17\n", encoding="utf-8")
    tile = CFG.Tile(34, 133, str(tmp_path))
    assert tile.read_from_config(config, strict=True) == 1
    assert tile.fill_nodata is True
    assert tile.default_zl == 17


def test_cli_invalid_tile_config_exits_before_build(tmp_path, monkeypatch, capsys):
    for name in (
        "Utils_dir", "Preview_dir", "Provider_dir", "Extent_dir", "Filter_dir",
        "OSM_dir", "Mask_dir", "Imagery_dir", "Elevation_dir", "Geotiff_dir",
        "Patch_dir", "Tile_dir", "Tmp_dir",
    ):
        directory = tmp_path / name
        directory.mkdir()
        monkeypatch.setattr(FNAMES, name, str(directory))
    directory = Path(FNAMES.build_dir(34, 133, ""))
    directory.mkdir()
    config = directory / "Ortho4XP_+34+133.cfg"
    config.write_text("default_zl=abc\n", encoding="utf-8")
    import O4_RAMDisk_Utils as RAM

    monkeypatch.setattr(RAM, "recover_orphaned_symlinks", Mock())
    monkeypatch.setattr(APP.UI, "use_ram_disk", False)
    for name in (
        "initialize_extents_dict", "initialize_color_filters_dict",
        "initialize_providers_dict", "initialize_combined_providers_dict",
    ):
        monkeypatch.setattr(APP.IMG, name, Mock())
    build = Mock()
    monkeypatch.setattr(APP.TILE, "build_continuous", build)
    monkeypatch.setattr(signal, "signal", Mock())
    monkeypatch.setattr(sys, "argv", [APP.__file__, "34", "133"])
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as error:
        runpy.run_path(APP.__file__, run_name="__main__")
    assert error.value.code != 0
    assert f"{config}:1: default_zl" in capsys.readouterr().out
    build.assert_not_called()


def test_root_build_folder_is_shared_by_picker_build_and_map(monkeypatch):
    monkeypatch.setattr(GUI.filedialog, "askdirectory", lambda: "/")
    root = GUI.Ortho4XP_GUI.__new__(GUI.Ortho4XP_GUI)
    root.custom_build_dir = Mock()
    root.choose_custom_build_dir()
    root.custom_build_dir.set.assert_called_once_with("/")
    root.custom_build_dir.get.return_value = "/"
    world = GUI.Ortho4XP_Earth_Preview.__new__(GUI.Ortho4XP_Earth_Preview)
    world.parent = root
    world.set_working_dir()
    tile = CFG.Tile(34, 133, "/")
    assert world.working_dir == "/"
    assert not world.grouped and not tile.grouped
    assert tile.build_dir == "/zOrtho4XP_+34+133"


def test_delete_uses_active_entry_and_displayed_folder(tmp_path):
    world = GUI.Ortho4XP_Earth_Preview.__new__(GUI.Ortho4XP_Earth_Preview)
    world.latlon = Mock(get=lambda: "+35+139")
    world.active_lat, world.active_lon = 34, 133
    world._select_active_tile = Mock()
    world.working_dir = str(tmp_path)
    world.grouped = False
    world.v_ = {
        label: Mock(get=lambda label=label: label == "Tile (whole)")
        for label in world.list_del_ckbtn
    }
    world.canvas = Mock()
    world.threaded_preview = Mock()
    standard = tmp_path / "zOrtho4XP_+35+139"
    backup = tmp_path / (standard.name + "_backup")
    original = tmp_path / "zOrtho4XP_+34+133"
    for path in (standard, backup, original):
        path.mkdir()
    world.dico_tiles_done = {(35, 139): (11, 12, backup.name)}
    world.trash()
    assert not backup.exists()
    assert standard.is_dir() and original.is_dir()
    world._select_active_tile.assert_called_once_with(35, 139)


@pytest.mark.parametrize("existing", ["file", "folder", "failure", "symlink"])
def test_world_map_link_reflects_filesystem_result(tmp_path, monkeypatch, existing):
    scenery = tmp_path / "Custom Scenery"
    scenery.mkdir()
    target = tmp_path / "zOrtho4XP_+35+139_backup"
    target.mkdir()
    link = scenery / "zOrtho4XP_+35+139"
    if existing == "file":
        link.write_text("keep")
    elif existing == "folder":
        link.mkdir()
    elif existing == "symlink":
        link.symlink_to(tmp_path / "missing", target_is_directory=True)
    else:
        monkeypatch.setattr(GUI.os, "symlink", Mock(side_effect=PermissionError("denied")))
    monkeypatch.setattr(CFG, "custom_scenery_dir", str(scenery))
    monkeypatch.setattr(GUI, "OsX", True)
    monkeypatch.setattr(GUI.GEO, "pix_to_wgs84", lambda *args: (35.5, 139.5))
    world = GUI.Ortho4XP_Earth_Preview.__new__(GUI.Ortho4XP_Earth_Preview)
    world.canvas = Mock()
    world.working_dir = str(tmp_path)
    world.grouped = False
    world._preview_poll_id = None
    world.dico_tiles_done = {(35, 139): (11, 12, target.name)}
    world.toggle_to_custom(SimpleNamespace(x=0, y=0))
    if existing == "file":
        assert link.read_text() == "keep"
    elif existing == "folder":
        assert link.is_dir() and not link.is_symlink()
    elif existing == "failure":
        assert not link.exists()
    else:
        assert link.is_symlink() and link.resolve() == target.resolve()
    style = "bold underline" if existing == "symlink" else "normal"
    world.canvas.itemconfig.assert_called_once_with(12, font=("Helvetica", "12", style))


def test_failed_preview_keeps_previous_canvas_and_geometry(tmp_path):
    preview = GUI.Ortho4XP_Custom_ZL.__new__(GUI.Ortho4XP_Custom_ZL)
    preview._tile_preview_request_id = 1
    preview.zoomlevel = 11
    preview.canvas = Mock()
    preview.winfo_exists = lambda: True
    missing = tmp_path / "preview.jpg"
    failed = Future()
    failed.set_result(0)
    preview._preview_jobs = {missing: failed}
    preview._wait_for_tile_preview(1, missing, 34, 133, 13)
    preview.show_tile_preview(1, missing, 34, 133, 13)
    preview.canvas.delete.assert_not_called()
    assert preview.zoomlevel == 11


@pytest.mark.parametrize("closed", [False, True])
def test_earth_redraw_worker_leaves_tk_to_main_thread(monkeypatch, closed):
    world = GUI.Ortho4XP_Earth_Preview.__new__(GUI.Ortho4XP_Earth_Preview)
    world._redraw_poll_id = None
    world._earth_images = []
    world.winfo_exists = lambda: not closed
    world.canvas = Mock()
    callbacks = []
    world.after = lambda delay, callback: callbacks.append(callback)
    workers = []

    def make_worker(**kwargs):
        worker = threading.Thread(**kwargs)
        workers.append(worker)
        return worker

    monkeypatch.setattr(GUI, "threading", SimpleNamespace(Thread=make_worker))
    monkeypatch.setattr(GUI.Image, "open", MagicMock())
    photo = Mock()
    monkeypatch.setattr(GUI.ImageTk, "PhotoImage", photo)
    world.draw_canvas(0, 0)
    workers[0].join(timeout=2)
    photo.assert_not_called()
    world.canvas.create_image.assert_not_called()
    assert len(callbacks) == 1
    callbacks.pop()()
    assert photo.call_count == world.canvas.create_image.call_count == (0 if closed else 4)


def test_imagery_cache_delete_for_tile_across_layouts(tmp_path, monkeypatch):
    import O4_RAMDisk_Utils as RAM

    monkeypatch.setattr(FNAMES, "Imagery_dir", str(tmp_path))
    monkeypatch.setattr(RAM, "remove_tile_imagery", lambda *args: False)
    lat, lon, zoom = 35, 139, 16
    inside = GUI.GEO.wgs84_to_orthogrid(lat + 0.5, lon + 0.5, zoom)
    adjacent = GUI.GEO.wgs84_to_orthogrid(lat + 0.5, lon + 1.5, zoom)
    edge = GUI.GEO.wgs84_to_orthogrid(lat + 0.5, lon + 1, zoom)
    providers = {
        code: {"code": code, "imagery_dir": layout}
        for code, layout in (
            ("N", "normal"), ("G", "grouped"), ("FIN", "code"),
            ("C", "custom/nested"), ("g2xpl_16", "code"),
        )
    }
    deleted, retained = set(), set()
    for code, provider in providers.items():
        folder = Path(FNAMES.imagery_file_dir_from_attributes(lat, lon, zoom, provider))
        folder.mkdir(parents=True)
        for ext in ("jpg", "webp"):
            deleted.add(folder / FNAMES.imagery_file_name_from_attributes(*inside, zoom, code, ext))
        if provider["imagery_dir"] not in ("normal", "grouped"):
            for coords in (adjacent, edge):
                retained.add(folder / FNAMES.imagery_file_name_from_attributes(*coords, zoom, code))
        else:
            deleted.add(folder / FNAMES.imagery_file_name_from_attributes(*edge, zoom, code))
    legacy = tmp_path / FNAMES.long_latlon(lat, lon)
    deleted.add(legacy / "legacy.jpg")
    neighbor = Path(FNAMES.imagery_file_dir_from_attributes(lat, lon + 1, zoom, providers["G"]))
    neighbor.mkdir(parents=True)
    retained.add(neighbor / FNAMES.imagery_file_name_from_attributes(*adjacent, zoom, "G"))
    for path in deleted | retained:
        path.touch()
    monkeypatch.setattr(GUI.IMG, "providers_dict", providers)
    world = GUI.Ortho4XP_Earth_Preview.__new__(GUI.Ortho4XP_Earth_Preview)
    world._delete_imagery_cache(lat, lon)
    assert not any(path.exists() for path in deleted)
    assert all(path.is_file() for path in retained)
