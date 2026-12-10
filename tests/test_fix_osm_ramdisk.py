"""Regression cases using local geometry, mocked HTTP and temporary paths."""
import importlib.util
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy
import pytest
from shapely.geometry import Point, box

SRC = Path(__file__).parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import O4_Airport_Utils as APT
import O4_OSM_Utils as OSM
import O4_RAMDisk_Utils as RAM
import O4_Vector_Map as VMAP
import O4_Vector_Utils as VECT
from O4_Recut_Water import recut_water_tris
from test_osm_failure_policy import Response, SessionContext

QUERY = 'rel["natural"="water"]'
BBOX = (30, 130, 31, 131)


@pytest.fixture
def overpass(monkeypatch, tmp_path):
    clock = [1000.0]

    def sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(OSM.UI, "is_cancel_requested", lambda: False)
    monkeypatch.setattr(OSM.UI, "is_building_all", False)
    monkeypatch.setattr(OSM.FNAMES, "OSM_dir", str(tmp_path / "OSM_data"))
    monkeypatch.setattr(OSM, "max_osm_tentatives", 1)
    monkeypatch.setattr(OSM, "_server_order", lambda *args: ["DE"])
    monkeypatch.setattr(
        OSM,
        "_overpass_request_coordinator",
        OSM._OverpassRequestCoordinator(
            str(tmp_path / "http.lock"),
            str(tmp_path / "http.json"),
            sleep_func=sleep,
            clock_func=lambda: clock[0],
        ),
    )

    def mock_http(*responses):
        sequence = iter(responses)
        calls = []

        class Session(SessionContext):
            def post(self, url, **kwargs):
                assert kwargs["stream"]
                calls.append((url, clock[0]))
                return next(sequence)

        monkeypatch.setattr(OSM.requests, "Session", Session)
        return calls

    return mock_http


@pytest.mark.parametrize("symlink_kind", ["root", "directory", "file"])
def test_merge_refuses_symlink_destinations(tmp_path, symlink_kind):
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    outside = tmp_path / "outside"
    (source / "group" / "provider").mkdir(parents=True)
    (source / "group" / "provider" / "image.jpg").write_bytes(b"new")
    outside.mkdir()
    if symlink_kind == "root":
        (outside / "group" / "provider").mkdir(parents=True)
        target = outside / "group" / "provider" / "image.jpg"
        destination.symlink_to(outside, target_is_directory=True)
    elif symlink_kind == "directory":
        (destination / "group").mkdir(parents=True)
        target = outside / "image.jpg"
        (destination / "group" / "provider").symlink_to(outside, target_is_directory=True)
    else:
        (destination / "group" / "provider").mkdir(parents=True)
        target = outside / "image.jpg"
        (destination / "group" / "provider" / "image.jpg").symlink_to(target)
    target.write_bytes(b"original")

    result = RAM.merge_directories(source, destination)

    assert not result.success
    assert result.copied == 0
    assert target.read_bytes() == b"original"
    assert (source / "group" / "provider" / "image.jpg").exists()


@pytest.fixture
def ram_paths(monkeypatch, tmp_path):
    monkeypatch.setattr(RAM.sys, "platform", "darwin")
    monkeypatch.setattr(RAM.FNAMES, "Ortho4XP_dir", str(tmp_path))
    monkeypatch.setattr(RAM.FNAMES, "Tmp_dir", str(tmp_path / "tmp"))
    monkeypatch.setattr(RAM.FNAMES, "Imagery_dir", str(tmp_path / "Orthophotos"))
    monkeypatch.setattr(RAM, "RAM_DISK_PATH", str(tmp_path / "ramdisk"))
    monkeypatch.setattr(RAM, "_lock_path", lambda: str(tmp_path / "ramdisk.lock"))
    monkeypatch.setattr(RAM, "_ACTIVE_SESSION", None)
    monkeypatch.setattr(
        RAM.subprocess,
        "run",
        lambda *args, **kwargs: pytest.fail("Unexpected subprocess in RAM disk test"),
    )
    return tmp_path


def test_mount_refuses_to_adopt_foreign_device(monkeypatch, ram_paths):
    commands = []

    def run(command, **kwargs):
        commands.append(command)
        if command[:2] == ["hdiutil", "attach"]:
            return SimpleNamespace(stdout="/dev/disk31\n")
        assert command == ["diskutil", "erasevolume", "HFS+", RAM.RAM_VOLUME_NAME, "/dev/disk31"]
        return SimpleNamespace(stdout="")

    monkeypatch.setattr(RAM.subprocess, "run", run)
    monkeypatch.setattr(RAM, "is_ram_disk_active", lambda path: bool(commands))
    monkeypatch.setattr(
        RAM, "_read_volume_info", lambda path: {
            "VolumeUUID": "foreign", "DeviceNode": "/dev/disk32",
        },
    )
    with pytest.raises(RAM.RamDiskConflict):
        RAM.mount_ram_disk(use_orthophotos=True)
    assert len(commands) == 2
    assert not (ram_paths / RAM.RAM_STATE_FILE_NAME).exists()
    assert RAM._ACTIVE_SESSION is None


def test_storage_guard_survives_recovery_and_blocks_a_second_lock(monkeypatch, ram_paths):
    monkeypatch.setattr(RAM, "is_ram_disk_active", lambda path: False)
    with RAM.build_storage_guard():
        assert RAM.recover_orphaned_symlinks() is False
        # Separate file description, as used by a competing process.
        with open(RAM._lock_path(), "a+") as other:
            with pytest.raises(BlockingIOError):
                RAM.fcntl.flock(other, RAM.fcntl.LOCK_EX | RAM.fcntl.LOCK_NB)
    assert RAM._LOCK_HANDLE is None


@pytest.fixture
def owned_imagery(monkeypatch, ram_paths):
    ram = ram_paths / "ramdisk" / "Orthophotos"
    ssd = ram_paths / "Orthophotos_backup"
    link = ram_paths / "Orthophotos"
    ram.mkdir(parents=True)
    ssd.mkdir()
    link.symlink_to(ram, target_is_directory=True)
    session = RAM._RamDiskSession(
        ram_disk_path=str(ram.parent),
        tmp_path=str(ram_paths / "tmp"),
        ortho_path=str(link),
        tmp_backup=str(ram_paths / "tmp_backup"),
        ortho_backup=str(ssd),
        volume_uuid="owned",
        device_node="/dev/disk31",
        use_orthophotos=True,
        session_id="fixture",
        prepared_paths={str(link)},
    )
    RAM._write_state(session)
    monkeypatch.setattr(RAM, "is_ram_disk_active", lambda path: True)
    monkeypatch.setattr(
        RAM,
        "_read_volume_info",
        lambda path: {"VolumeUUID": "owned", "DeviceNode": "/dev/disk31"},
    )
    return session, link, ram, ssd


def test_spawned_worker_restores_backup_and_owner_evicts(monkeypatch, owned_imagery):
    session, link, ram, ssd = owned_imagery
    (ssd / "provider").mkdir()
    image = Path("provider") / "image.jpg"
    (ssd / image).write_bytes(b"from SSD")

    assert RAM._ACTIVE_SESSION is None
    assert RAM.check_and_restore_cached_image(link / image)
    assert (ram / image).read_bytes() == b"from SSD"
    assert RAM.flush_tile_imagery(1, 2) is None
    assert (ram / image).exists()

    monkeypatch.setattr(RAM, "_ACTIVE_SESSION", session)
    assert RAM.flush_tile_imagery(1, 2) is True
    assert not (ram / image).exists()
    assert (ssd / image).read_bytes() == b"from SSD"


def test_delete_removes_both_copies_and_rejects_symlink_route(tmp_path, owned_imagery):
    _, link, ram, ssd = owned_imagery
    for root in (ram, ssd):
        (root / "group" / "provider").mkdir(parents=True)
        (root / "group" / "provider" / "selected.jpg").write_bytes(b"delete")
        (root / "group" / "provider" / "other.jpg").write_bytes(b"retain")
    image = Path("group/provider/selected.jpg")
    assert RAM.remove_imagery_cache_files([ssd / image])
    assert all(not (root / image).exists() for root in (ram, ssd))
    assert all((root / "group/provider/other.jpg").exists() for root in (ram, ssd))

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "image.jpg").write_bytes(b"keep")
    (ssd / "foreign").symlink_to(outside, target_is_directory=True)
    with pytest.raises(RAM.RamDiskConflict):
        RAM.remove_imagery_cache_files([link / "foreign" / "image.jpg"])
    assert (outside / "image.jpg").read_bytes() == b"keep"


INCOMPLETE_LAKE = b"""<osm>
<node id="1" lat="30" lon="130"/>
<way id="2"><nd ref="1"/><nd ref="1"/></way>
<relation id="3">
<member type="way" ref="2" role="outer"/>
<member type="way" ref="4" role="inner"/>
<tag k="type" v="multipolygon"/><tag k="natural" v="water"/>
</relation></osm>"""


def test_incomplete_multipolygon_response_is_not_cached(overpass, tmp_path):
    calls = overpass(Response(200, INCOMPLETE_LAKE))
    layer = OSM.OSM_layer()
    assert OSM.OSM_queries_to_OSM_layer(
        [QUERY], layer, *BBOX[:2], cached_suffix="water",
    ) == OSM.OSM_FAILED
    assert len(calls) == 1
    assert "missing way member 4" in str(layer.last_failure)
    assert not list(tmp_path.rglob("*.osm.bz2"))
    assert not list(tmp_path.rglob("*.manifest.json"))


@pytest.mark.parametrize(("retry_after", "wait"), [("7", 7), ("Wed, 21 Oct 2099 07:28:00 GMT", 300)])
def test_503_retry_after_only_delays_the_same_server(overpass, monkeypatch, retry_after, wait):
    monkeypatch.setattr(OSM, "max_osm_tentatives", 2)
    monkeypatch.setattr(OSM, "_server_order", lambda *args: ["DE", "LZ"])
    calls = overpass(
        Response(503, b"", {"Retry-After": retry_after}),
        Response(503, b"", {"Retry-After": "0"}),
        Response(200, b"<osm/>"),
    )
    assert OSM.get_overpass_data(QUERY, BBOX) == b"<osm/>"
    assert calls == [
        (OSM.overpass_servers["DE"], 1000),
        (OSM.overpass_servers["LZ"], 1000),
        (OSM.overpass_servers["DE"], 1000 + wait),
    ]


@pytest.mark.parametrize("cancel", [False, True])
def test_stream_body_wait_is_bounded(overpass, monkeypatch, cancel):
    started = threading.Event()
    unblock = threading.Event()
    closed = threading.Event()

    class BlockingResponse(Response):
        def iter_content(self, chunk_size):
            started.set()
            unblock.wait(timeout=3)
            yield b"<osm/>"

        def __exit__(self, *exc):
            closed.set()

    overpass(BlockingResponse(200, b""))
    monkeypatch.setattr(OSM, "_OVERPASS_REQUEST_SECONDS", 0.1 if not cancel else 2)
    if cancel:
        monkeypatch.setattr(OSM.UI, "is_cancel_requested", started.is_set)
    try:
        result, metadata = OSM.get_overpass_data(QUERY, BBOX, return_metadata=True)
        assert started.is_set()
        assert result is None
        assert not closed.is_set()
        if cancel:
            assert metadata["reason"] == "cancelled"
        else:
            assert "deadline exceeded" in str(metadata["attempts"])
    finally:
        unblock.set()
        assert closed.wait(timeout=3)


@pytest.mark.parametrize(("lon", "expected"), [(179, [0.9, 1.1]), (-180, [-0.1, 0.1])])
def test_antimeridian_segments_have_continuous_local_longitude(lon, expected):
    layer = OSM.OSM_layer()
    layer.dicosmfirst["w"].add(1)
    layer.dicosmw[1] = [1, 2]
    layer.dicosmn.update({1: (179.9, 0.25), 2: (-179.9, 0.75)})

    coastline = OSM.OSM_to_MultiLineString(layer, 0, lon)
    assert numpy.asarray(coastline.geoms[0].coords)[:, 0] == pytest.approx(expected)
    assert coastline.intersection(box(0, 0, 1, 1)).length < coastline.length


def test_invalid_inner_ring_is_repaired_and_both_lobes_are_subtracted():
    layer = OSM.OSM_layer()
    layer.dicosmfirst["r"].add(1)
    layer.dicosmr[1] = {"outer": [[1, 2, 3, 4, 1]], "inner": [[5, 6, 7, 8, 5]]}
    layer.dicosmn.update(enumerate(
        [(0, 0), (1, 0), (1, 1), (0, 1), (0.2, 0.2), (0.8, 0.8), (0.2, 0.8), (0.8, 0.2)],
        start=1,
    ))
    result = OSM.OSM_to_MultiPolygon(layer, 0, 0)
    assert result.is_valid
    assert result.area == pytest.approx(0.82)
    assert all(not result.covers(Point(0.5, y)) for y in (0.3, 0.7))
    assert result.covers(Point(0.1, 0.1))


def test_east_edge_uses_dem_at_scaled_latitude(monkeypatch):
    from shapely.geometry import LineString

    monkeypatch.setattr(VECT, "scalx", 0.7)
    idx = SimpleNamespace(intersection=lambda bounds: [0])
    coefficients = {0: (LineString([(0, 0.5), (0.7, 0.5)]), [100], 10)}
    dem = SimpleNamespace(alt=lambda node: 25)
    assert VECT.weighted_alt((1, 0.5), idx, coefficients, dem) == 25
    assert VECT.weighted_alt((0.99, 0.5), idx, coefficients, dem) == 100


def test_custom_osm_aggregate_rebuilds_after_source_edit(tmp_path):
    source_dir = tmp_path / "custom"
    source_dir.mkdir()
    osm_file = source_dir / "part.osm"
    aggregate = tmp_path / "custom.osm.bz2"
    osm_file.write_text('<osm><node id="1" lat="0" lon="0"/></osm>')
    first = OSM.OSM_layer()
    assert VMAP._load_custom_osm(first, str(aggregate), source_dir)
    assert (0, 0) in first.dicosmn_reverse
    aggregate_time = aggregate.stat().st_mtime_ns
    unmodified = OSM.OSM_layer()
    assert VMAP._load_custom_osm(unmodified, str(aggregate), source_dir)
    assert aggregate.stat().st_mtime_ns == aggregate_time

    osm_file.write_text('<osm><node id="1" lat="0" lon="0.5"/></osm>')
    updated = OSM.OSM_layer()
    assert VMAP._load_custom_osm(updated, str(aggregate), source_dir)
    assert (0.5, 0) in updated.dicosmn_reverse
    source_dir.rename(tmp_path / "removed")
    assert VMAP._load_custom_osm(OSM.OSM_layer(), str(aggregate), source_dir) is None


def test_geotag_import_does_not_scan_directory_and_uses_xy(monkeypatch):
    spec = importlib.util.spec_from_file_location("geotag_fixture", SRC / "O4_Geotag.py")
    module = importlib.util.module_from_spec(spec)

    def unexpected_directory_scan(*args):
        pytest.fail("Geotag scanned the directory at import")

    from pyproj import Transformer  # Load the dependency before patching listdir.

    monkeypatch.setattr(os, "listdir", unexpected_directory_scan)
    spec.loader.exec_module(module)
    assert module.geo_to_webm(10, 0) == pytest.approx((1113194.9079, 0))
    assert isinstance(module.geo_to_webm.__self__, Transformer)


def test_isolated_sea_triangle_centroid_has_sea_bit():
    nodes = numpy.zeros((6, 5))
    triangles = numpy.array([0, 1, 2, 0, 1, 3, 1, 2, 4, 2, 0, 5])
    types = numpy.array([2, 0, 0, 0])
    count, _, node_types, _, _, _, _ = recut_water_tris(nodes.ravel(), triangles, types)
    assert count == 7
    assert node_types[-1] == 4


def test_invalid_airport_patch_does_not_suppress_automatic_correction(monkeypatch, tmp_path):
    patch = tmp_path / "TEST.patch.osm"
    patch.write_text(
        '<osm><node id="1" lat="0.1" lon="0.1"/><node id="2" lat="0.5" lon="0.5"/>'
        '<node id="3" lat="0.5" lon="0.1"/><node id="4" lat="0.1" lon="0.5"/>'
        '<way id="5"><nd ref="1"/><nd ref="2"/><nd ref="3"/><nd ref="4"/><nd ref="1"/></way></osm>'
    )
    monkeypatch.setattr(VMAP.FNAMES, "patch_dir", lambda *args: str(tmp_path))
    tile = SimpleNamespace(lat=0, lon=0, dem=SimpleNamespace(alt_vec=lambda way: numpy.zeros(len(way))))
    vector = SimpleNamespace(seeds={}, insert_way=lambda *args, **kwargs: pytest.fail("Invalid patch inserted"))

    area, patches = VMAP.include_patches(vector, tile)

    assert area.is_empty
    assert patches == []


@pytest.mark.parametrize("has_runway", [False, True])
def test_aprons_validate_independently_of_runways(monkeypatch, has_runway):
    from shapely.geometry import LineString, MultiPolygon

    empty = MultiPolygon()
    runway = box(0.1, 0.1, 0.101, 0.1002)
    runway_record = (
        runway, numpy.array([0.1, 0.1001]), numpy.array([0.101, 0.1001]), 20,
    )
    monkeypatch.setattr(
        VECT, "least_square_fit_altitude_along_way",
        lambda way, *args, **kwargs: (LineString(way), [0]),
    )
    apt = {
        "runway": (runway, [runway_record], []) if has_runway else (empty, [], []),
        "taxiway": (empty, []),
        "hangar": empty,
        "apron": (empty, [5, 6]),
    }
    layer = OSM.OSM_layer()
    layer.dicosmn.update(enumerate(
        [(0.2, 0.2), (0.202, 0.202), (0.2, 0.202), (0.202, 0.2)], start=1,
    ))
    layer.dicosmw.update({5: [1, 2, 3, 4, 1], 6: [1, 4, 2, 3, 1]})
    layer.dicosmtags["w"].update({5: {"include": "yes"}, 6: {"include": "yes"}})
    inserts = []
    vector = SimpleNamespace(
        seeds={}, insert_way=lambda way, label, **kwargs: inserts.append(label),
    )
    tile = SimpleNamespace(lat=0, lon=0, dem=SimpleNamespace(alt=lambda node: 0))

    APT.encode_runways_taxiways_and_aprons(tile, layer, {"TEST": apt}, vector, [])

    assert inserts.count("APRON") == 1
    assert len(vector.seeds["APRON"]) == 1


def test_oversized_airport_smoothing_preserves_raster_edges(monkeypatch):
    from shapely.geometry import MultiPolygon

    raster = numpy.zeros((9, 7))
    writes = []
    dem = SimpleNamespace(
        alt_dem=raster, nxdem=7, nydem=9, x0=0, y0=0, x1=0.001, y1=0.001,
        write_to_file=writes.append,
    )
    tile = SimpleNamespace(apt_smoothing_pix=0, dem=dem)
    monkeypatch.setattr(APT.FNAMES, "alt_file", lambda tile: "unused")
    widths = []

    def smoothen(data, width, *args, **kwargs):
        widths.append(width)
        return numpy.ones_like(data)

    monkeypatch.setattr(APT.DEM, "smoothen", smoothen)
    empty = MultiPolygon()
    airport = {
        "smoothing_pix": 10 ** 9,
        "boundary": box(0.0002, 0.0002, 0.0008, 0.0008),
        "runway": (empty,),
        "hangar": empty,
        "taxiway": (empty,),
        "apron": (empty,),
    }

    APT.smooth_raster_over_airports(tile, {"TEST": airport})

    assert writes == ["unused"]
    assert widths == [3]
    assert not raster[[0, -1], :].any()
    assert not raster[:, [0, -1]].any()
    assert raster[4, 3] == 1
