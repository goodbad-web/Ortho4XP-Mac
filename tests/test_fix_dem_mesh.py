import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import zipfile

import numpy as np
from osgeo import gdal
from PIL import Image
import pytest

from test_gsi_dem import _gsi_xml

import make_gsi_dem
import make_gsi_geotiff_5m as legacy_tiff
import O4_Bathymetry as BATHY
import O4_DEM_Utils as DEM
import O4_GSI_DEM_Utils as GSI
import O4_Mask_Utils as MASK
import O4_Mesh_Utils as MESH


def _tiff(path, values):
    raster = np.array(values, dtype=np.float32)
    GSI.write_geotiff(
        path, raster, GSI.GSIRegion("tile", 34, 132, 35, 133),
        1 / raster.shape[0], overwrite=True,
    )
    return path


def _vrt(path, values):
    source = _tiff(path.with_suffix(".tif"), values)
    GSI._build_vrt(path, [source], overwrite=False)
    return path


def _archive(path, **kwargs):
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "FG-GML-5232-66-00-DEM5A-20250101.xml",
            _gsi_xml("DEM5A", srs_name="EPSG:4326", **kwargs),
        )


@pytest.mark.parametrize(("fill_nodata", "expected"), [(True, 25), ("to zero", 0)])
def test_strict_vrt_fills_mesh_elevations_and_preserves_strict_samples(
    tmp_path, fill_nodata, expected
):
    values = np.full((5, 5), 124, dtype=np.float32)
    values[2, 2] = np.nan
    values[1, 2] = 25
    values[2, 1] = 90
    values[2, 3] = 70
    values[3, 2] = 40
    vrt = _vrt(tmp_path / "gsi_dem.vrt", values)
    dem = DEM.DEM(34, 132, str(vrt), fill_nodata)
    assert dem.alt_strict((0.5, 0.5)) == -32768
    assert dem.alt_nostrict((0.5, 0.5)) == pytest.approx(expected, abs=1e-9)
    np.testing.assert_allclose(
        dem.alt_vec_nostrict(np.array([[0.5, 0.5], [0.45, 0.5]])),
        [expected, expected * 0.75 + 90 * 0.25],
        atol=1e-9,
    )
    assert dem.alt_strict((0.5, 0.5)) == -32768
    assert dem.alt_vec_strict(np.array([[0.5, 0.5], [0.2, 0.8]])).tolist() == [-32768, 124]

    alt = tmp_path / "data.alt"
    dem.write_to_file(alt)
    actual = np.fromfile(alt, dtype=np.float32).reshape(values.shape)
    np.testing.assert_array_equal(actual, np.nan_to_num(values, nan=expected))
    assert MESH._cached_alt_matches(
        alt, DEM.DEM(34, 132, str(vrt), fill_nodata, info_only=True)
    )
    assert not MESH._cached_alt_matches(
        alt, DEM.DEM(34, 132, str(vrt), False, info_only=True)
    )


def test_strict_vrt_large_coastal_sea_region_becomes_zero_for_mesh(tmp_path):
    values = np.full((512, 512), 124, dtype=np.float32)
    values[:, 256:] = np.nan
    vrt = _vrt(tmp_path / "gsi_dem.vrt", values)
    dem = DEM.DEM(34, 132, str(vrt))
    assert dem.alt_nostrict((0.75, 0.5)) == 0
    assert dem.alt_strict((0.75, 0.5)) == dem.nodata
    alt = tmp_path / "data.alt"
    dem.write_to_file(alt)
    actual = np.fromfile(alt, dtype=np.float32).reshape(values.shape)
    np.testing.assert_array_equal(actual, np.nan_to_num(values))


def test_strict_vrt_refuses_to_write_nodata_with_fill_disabled(tmp_path):
    values = np.full((5, 5), 130, dtype=np.float32)
    values[2, 2] = np.nan
    vrt = _vrt(tmp_path / "gsi_dem.vrt", values)
    dem = DEM.DEM(34, 132, str(vrt), fill_nodata=False)
    with pytest.raises(DEM.DEMError, match="still contains NoData"):
        dem.write_to_file(tmp_path / "data.alt")
    assert dem.alt_strict((0.5, 0.5)) == dem.nodata
    assert not (tmp_path / "data.alt").exists()


def test_strict_vrt_nearest_fill_uses_zero_beyond_the_fill_distance(tmp_path):
    values = np.full((48, 48), np.nan, dtype=np.float32)
    values[:, :2] = 130
    vrt = _vrt(tmp_path / "gsi_dem.vrt", values)
    dem = DEM.DEM(34, 132, str(vrt))
    assert dem.alt_nostrict((0.25, 0.5)) == pytest.approx(130)
    assert dem.alt_nostrict((0.75, 0.5)) == 0
    assert dem.alt_strict((0.25, 0.5)) == dem.nodata
    assert dem.alt_strict((0.75, 0.5)) == dem.nodata


def test_airport_smoothing_does_not_mix_nodata_into_valid_heights(monkeypatch):
    monkeypatch.setattr(DEM.UI, "use_gpu_for_dem_smoothing", False, raising=False)
    raster = np.full((5, 5), 124, dtype=np.float32)
    raster[2, 2] = -32768
    mask = Image.new("L", (5, 5), 255)
    np.testing.assert_allclose(DEM.smoothen(raster, 1, mask), raster)


def test_partial_geotiff_requires_vrt_for_mesh(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(make_gsi_dem.signal, "signal", lambda *_: None)
    source = tmp_path / "input"
    source.mkdir()
    _archive(source / "source.zip")
    result = make_gsi_dem.main([
        "build", "--input-dir", str(source), "--output-dir", str(tmp_path / "output"),
        "--mesh-code", "52326600",
    ])
    assert result == 0
    captured = capsys.readouterr()
    assert "custom_dem:" not in captured.out
    assert "--make-vrt" in captured.err
    dem = DEM.DEM(35, 132, str(next((tmp_path / "output").glob("*.tif"))))
    with pytest.raises(DEM.DEMError, match="boundary-extended VRT"):
        dem.alt_nostrict((0.2, 0.2))


def test_gsi_generation_checks_budget_before_allocating(monkeypatch):
    monkeypatch.setattr(DEM, "_physical_memory_bytes", lambda: 128 * 1024**3)
    region = GSI.GSIRegion("tile", 34, 132, 35, 133)

    def unexpected_allocation(*args, **kwargs):
        pytest.fail("oversized grid reached the NumPy allocator")

    monkeypatch.setattr(GSI.np, "full", unexpected_allocation)
    with pytest.raises(GSI.GSIError, match="memory budget.*"):
        GSI._grid_for_region(region, 0.04)
    DEM._check_raster_memory(90_000, 90_000, 0.25, 0, False, "gsi_dem.vrt")


@pytest.mark.parametrize("cancel_at", ["Build:", "Complete:", None])
def test_cancelled_or_empty_build_keeps_existing_manifest(tmp_path, cancel_at):
    source, output = tmp_path / "input", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    _archive(source / "source.zip")
    manifest = output / "gsi_dem_manifest.json"
    previous = b'{"version": 2, "outputs": ["previous.tif"]}'
    manifest.write_bytes(previous)
    event = threading.Event()

    def progress(stage, completed, total, message):
        if cancel_at and message.startswith(cancel_at):
            event.set()

    step = 0.2 / 3600
    bbox = (35.166666667, 132.75, 35.166666667 + step * 2, 132.75 + step * 2)
    if not cancel_at:
        bbox = (34, 132, 34.1, 132.1)
    result = GSI.build_gsi_dem(
        GSI.GSIOptions(source, output, bbox=bbox, overwrite=True),
        progress=progress, cancel_event=event,
    )
    assert result.cancelled is bool(cancel_at)
    assert bool(result.outputs) is (cancel_at == "Complete:")
    assert not result.manifest
    assert manifest.read_bytes() == previous


def test_dem_signature_distinguishes_same_size_rasters_and_vrt_sources(tmp_path):
    first = _vrt(tmp_path / "first.vrt", np.full((4, 4), 125))
    second = _vrt(tmp_path / "second.vrt", np.full((4, 4), 150))
    alt = str(tmp_path / "data.alt")
    DEM.DEM(34, 132, str(first)).write_to_file(alt)
    assert not MESH._cached_alt_matches(alt, DEM.DEM(34, 132, str(second), info_only=True))
    _tiff(first.with_suffix(".tif"), np.full((4, 4), 126))
    first_dem = DEM.DEM(34, 132, str(first), info_only=True)
    assert not MESH._cached_alt_matches(alt, first_dem)
    Path(alt + ".json").unlink()
    assert MESH._cached_alt_matches(alt, first_dem)
    np.full((4, 4), -32768, dtype=np.float32).tofile(alt)
    assert not MESH._cached_alt_matches(alt, first_dem)


def test_alt_signature_survives_transaction_copy2_restore(tmp_path):
    import shutil

    vrt = _vrt(tmp_path / "gsi_dem.vrt", np.full((4, 4), 125))
    alt = tmp_path / "data.alt"
    DEM.DEM(34, 132, str(vrt)).write_to_file(alt)
    dem = DEM.DEM(34, 132, str(vrt), info_only=True)
    assert MESH._cached_alt_matches(alt, dem)

    # _BuildTransaction snapshots and restores non-DDS files with copy2,
    # which preserves size and mtime_ns but assigns a new inode.
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    for name in ("data.alt", "data.alt.json"):
        shutil.copy2(tmp_path / name, snapshot / name)
    inode_before = os.stat(alt).st_ino
    for name in ("data.alt", "data.alt.json"):
        (tmp_path / name).unlink()
        shutil.copy2(snapshot / name, tmp_path / name)
    assert os.stat(alt).st_ino != inode_before
    assert MESH._cached_alt_matches(alt, dem)

    # A genuinely rewritten raster of the same size is still rejected.
    stat = os.stat(alt)
    np.full((4, 4), 200, dtype=np.float32).tofile(alt)
    os.utime(alt, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    assert not MESH._cached_alt_matches(alt, dem)


def test_legacy_geotiff_rejects_completely_unparseable_input(tmp_path, monkeypatch):
    archive = tmp_path / "FG-GML-5232-66-00-DEM10B-20250101.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("bad.xml", b"<broken/>")
    output = tmp_path / "output.tif"
    preview = tmp_path / "preview.png"
    monkeypatch.setattr(legacy_tiff, "INPUT", tmp_path)
    monkeypatch.setattr(legacy_tiff, "OUTPUT", output)
    monkeypatch.setattr(legacy_tiff, "MISSING_PREVIEW", preview)
    monkeypatch.setattr(legacy_tiff, "WIDTH", 2)
    monkeypatch.setattr(legacy_tiff, "HEIGHT", 2)
    monkeypatch.setattr(legacy_tiff, "USE_PROCESSES", False)
    with pytest.raises(SystemExit, match="No valid GSI elevation data"):
        legacy_tiff.main()
    assert not output.exists()
    assert not preview.exists()


def test_nan_nodata_is_normalized_after_scaling(tmp_path):
    path = tmp_path / "nan.tif"
    with gdal.GetDriverByName("GTiff").Create(str(path), 2, 2, 1, gdal.GDT_Float32) as dataset:
        dataset.SetGeoTransform((132, 0.5, 0, 35, 0, -0.5))
        band = dataset.GetRasterBand(1)
        band.SetNoDataValue(np.nan)
        band.SetScale(0.25)
        band.SetOffset(5)
        band.WriteArray(np.array([[20, np.nan], [4, 16]], dtype=np.float32))
    result = DEM.read_elevation_from_file(str(path), 34, 132)
    assert result[5] == -32768
    np.testing.assert_array_equal(result[-1], [[10, -32768], [6, 9]])


def test_neighboring_hgt_jobs_use_same_data_on_shared_edge(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    step = 0.2 / 3600
    # Both sets of cells touch longitude 133. Only the east block is highest priority.
    _archive(source / "west.zip", mesh_code="523247", south=35, west=133 - step * 2)
    _archive(
        source / "east.zip", mesh_code="523340", date="20250102",
        south=35, west=133, values=[7] * 4,
    )
    result = GSI.build_gsi_dem(
        GSI.GSIOptions(source, tmp_path / "output", hgt_tiles=("N35E132", "N35E133"))
    )
    assert not result.failures
    west, east = (np.fromfile(path, dtype=">i2").reshape((3601, 3601)) for path in result.outputs)
    np.testing.assert_array_equal(west[:, -1], east[:, 0])
    assert west[-1, -1] == 7


def test_legacy_hgt_uses_a_block_touching_only_the_tile_corner(tmp_path, monkeypatch):
    import make_gsi_hgt as legacy_hgt

    path = tmp_path / "source.zip"
    _archive(path, south=35, west=132 - 2 * 0.2 / 3600, values=[9] * 4)
    monkeypatch.setattr(legacy_hgt, "out", np.full((1, 1), np.nan, dtype=np.float32))
    _, blocks, errors = legacy_hgt.process_zip(path)
    assert not errors
    assert len(blocks) == 1
    assert legacy_hgt.insert_tile(*blocks[0]) == 1
    assert legacy_hgt.out[0, 0] == 9


@pytest.mark.parametrize("while_hashing", [True, False])
def test_scan_discards_digest_when_archive_is_replaced(tmp_path, monkeypatch, while_hashing):
    path = tmp_path / "source.zip"
    replacement = tmp_path / "replacement"
    _archive(path)
    _archive(replacement, values=[7] * 4)
    original_hash = GSI._sha256

    def race_hash(archive):
        digest = original_hash(archive)
        if while_hashing and replacement.exists():
            os.replace(replacement, path)
        return digest

    def progress(stage, done, total, message):
        if not while_hashing and replacement.exists():
            os.replace(replacement, path)

    monkeypatch.setattr(GSI, "_sha256", race_hash)
    first = GSI.scan_gsi_input(tmp_path, incremental=True, progress=progress)
    assert first.ready == 0
    assert first.entries[0]["sha256"] is None
    retried = GSI.scan_gsi_input(tmp_path, incremental=True)
    assert retried.ready == 1
    assert retried.entries[0]["sha256"] == original_hash(path)


def _slow_archive_worker(path, *args):
    Path(path).write_text(str(os.getpid()))
    time.sleep(20)
    return []


def test_parallel_gsi_cancel_stops_running_workers(tmp_path, monkeypatch):
    monkeypatch.setattr(GSI, "_archive_blocks_worker", _slow_archive_worker)
    monkeypatch.setattr(GSI, "_gsi_archive_worker_count", lambda count: 2)
    region = GSI.GSIRegion("tile", 34, 132, 35, 133)
    event = threading.Event()
    marker = tmp_path / "first"

    def cancel_when_running():
        for _ in range(200):
            if marker.exists():
                break
            time.sleep(0.025)
        event.set()

    canceller = threading.Thread(target=cancel_when_running)
    canceller.start()
    started = time.monotonic()
    try:
        with pytest.raises(GSI.GSICancelled):
            GSI._archive_blocks_parallel(
                [{"path": "first"}, {"path": "second"}],
                region, tmp_path, None, tmp_path / "cache", event,
            )
    finally:
        canceller.join()
    assert marker.exists()
    assert time.monotonic() - started < 8
    pid = int(marker.read_text())
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.05)
    else:
        pytest.fail("cancelled GSI worker is still running")


def test_triangle_cancel_stops_process_with_partial_output(tmp_path, monkeypatch):
    marker = tmp_path / "pid"
    event = threading.Event()
    monkeypatch.setattr(MESH.UI, "is_cancel_requested", event.is_set)

    def cancel_when_running():
        for _ in range(100):
            if marker.exists():
                break
            time.sleep(0.02)
        event.set()

    canceller = threading.Thread(target=cancel_when_running)
    canceller.start()
    try:
        assert MESH._run_triangle4xp([
            sys.executable, "-c",
            "import os, sys, time; "
            "print('partial line', end='', flush=True); "
            "open(sys.argv[1], 'w').write(str(os.getpid())); time.sleep(15)",
            str(marker),
        ]) is None
    finally:
        canceller.join()
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)


def test_water_triangle_creates_neighbor_mask_entry(tmp_path):
    mesh = tmp_path / "coast.mesh"
    mesh.write_text(
        "MeshVersionFormatted 1.3\nVertices\n3\n"
        "0.69 0.75 0\n0.72 0.74 0\n0.72 0.76 0\n"
        "Triangles\n1\n1 2 3 1\n",
        encoding="utf-8",
    )
    tile = SimpleNamespace(lat=0, lon=0, mask_zl=14, use_masks_for_inland=False)
    sea, _ = MASK.record_water_tris(tile, [str(mesh)])
    left = MASK.GEO.wgs84_to_orthogrid(0.75, 0.69, tile.mask_zl)
    right = MASK.GEO.wgs84_to_orthogrid(0.75, 0.72, tile.mask_zl)
    assert left != right
    assert len(sea[left]) == 1
    assert sea[left] == sea[right]


def test_distance_masks_disabled_ignores_old_png(monkeypatch):
    def unexpected_read(*args):
        pytest.fail("bathymetry tried to read an old distance mask")

    monkeypatch.setattr(BATHY.FNAMES, "mask_dir", unexpected_read)
    values = BATHY.compute_depth_ratio_bounds_from_masks(
        1, [0, 0, 0, 0, 0], [4], SimpleNamespace(distance_masks_too=False)
    )
    assert values.tolist() == [255]


def test_gsi_reports_missing_gdal_with_original_error(tmp_path, monkeypatch):
    monkeypatch.setattr(GSI, "HAS_GDAL", False)
    monkeypatch.setattr(GSI, "_GDAL_IMPORT_ERROR", ImportError("missing native GDAL library"))
    with pytest.raises(GSI.GSIError, match="GDAL/OSR.*missing native GDAL library"):
        GSI.build_gsi_dem(GSI.GSIOptions(tmp_path, tmp_path / "out", hgt_tiles=("N35E132",)))
