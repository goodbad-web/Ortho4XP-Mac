import errno
from hashlib import md5
from pathlib import Path
from queue import Queue
from struct import pack
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

import O4_DSF_Budget as BUDGET
import O4_DSF_Utils as DSF
import O4_MUXP_Utils as MUXP
from muxp_engine import engine
from muxp_engine.muxp_area import muxpArea
from muxp_engine.xplnedsf2 import XPLNEDSF


def _atom(name, payload):
    return pack("<4sI", name, 8 + len(payload)) + payload


def _base_dsf(path):
    # One clockwise triangle with five coordinate planes and a vendor atom.
    points = pack("<IB", 3, 5) + b"".join(
        pack("<B3H", 0, *plane)
        for plane in ((300, 300, 600), (300, 600, 300), (0, 0, 0), (0, 0, 0), (0, 0, 0))
    )
    scales = pack("<10f", 1, 132, 1, 34, 100, 0, 2, -1, 2, -1)
    commands = pack("<BHBBBBffBB3H", 1, 0, 3, 0, 18, 1, 0, -1, 23, 3, 0, 1, 2)
    properties = b"sim/west\0" b"132\0sim/south\0" b"34\0sim/east\0" b"133\0sim/north\0" b"35\0"
    data = (
        pack("<8sI", b"XPLNEDSF", 1)
        + _atom(b"DAEH", _atom(b"PORP", properties))
        + _atom(b"NFED", _atom(b"TRET", b"terrain_Water\0"))
        + _atom(b"DOEG", _atom(b"LOOP", points) + _atom(b"TEST", b"vendor") + _atom(b"LACS", scales))
        + _atom(b"SDMC", commands)
    )
    path.write_bytes(data + md5(data).digest())


def _muxp_file(tmp_path, name="update.muxp", *, version="1", elevation="1000", step=None):
    folder = tmp_path / "MUXP"
    folder.mkdir(exist_ok=True)
    step_line = f"elevation_step: {step}\n" if step is not None else ""
    (folder / name).write_text(
        "muxp_version: 0.3\nid: test\ntile: +34+132\narea: 34 34.1 132 132.1\n"
        f"version: {version}\n{step_line}"
        f"update_elevation_in_poly:\n  elevation: {elevation}\n  coordinates:\n"
        "  - 34.001 132.001\n  - 34.02 132.001\n  - 34.02 132.02\n"
        "  - 34.001 132.02\n  - 34.001 132.001\n",
        encoding="utf-8",
    )


def test_muxp_elevation_round_trip_emits_added_pools(tmp_path):
    path = tmp_path / "tile.dsf.tmp"
    _base_dsf(path)
    _muxp_file(tmp_path)

    result = engine.apply_muxp_to_dsf(str(path), str(tmp_path), "MUXP", "+34+132")

    assert result.changed and result.manifest["result"] == "applied"
    dsf = XPLNEDSF("test", None)
    assert dsf.read(path) == 0
    assert len(dsf.V) == len(dsf.Scalings) > 1
    refs = dsf.Patches[0].triangles()[0]
    assert all(pool > 0 and dsf.V[pool][vertex][2] == pytest.approx(1000, abs=0.01) for pool, vertex in refs)
    assert dsf._UnknownAtoms_[0]["payload"] == b"vendor"
    output = path.read_bytes()
    assert output[-16:] == md5(output[:-16]).digest()


def test_muxp_writer_rejects_a_missing_cross_pool_before_writing(tmp_path):
    path = tmp_path / "tile.dsf.tmp"
    _base_dsf(path)
    original = path.read_bytes()
    dsf = XPLNEDSF("test", None)
    assert dsf.read(path) == 0
    dsf.Patches[0].trias2cmds([[[0, 0], [1, 0], [0, 2]]])

    with pytest.raises(ValueError, match="pool 1"):
        dsf.write(path)
    assert path.read_bytes() == original


def test_tiny_elevation_step_fails_before_reading_dsf(tmp_path):
    _muxp_file(tmp_path, elevation="8000", step="0.00001")

    with pytest.raises(engine.MuxpApplyError, match="elevation_step"):
        engine.apply_muxp_to_dsf(str(tmp_path / "missing.dsf"), str(tmp_path), "MUXP", "+34+132")


def test_tiny_elevation_step_is_rejected_by_vertex_creation(tmp_path):
    path = tmp_path / "tile.dsf.tmp"
    _base_dsf(path)
    dsf = XPLNEDSF("test", None)
    assert dsf.read(path) == 0
    area = muxpArea(dsf, "test")
    area.extractMeshArea(34, 34.1, 132, 132.1)
    area.atrias[0][0][2] = 8000

    with pytest.raises(ValueError, match="elevation_step"):
        area.createDSFVertices(0.00001)
    assert len(dsf.V) == 1


@pytest.mark.parametrize("elevation", ["abc", "NaN", "Infinity"])
def test_invalid_command_elevation_fails_strict_validation(tmp_path, elevation):
    _muxp_file(tmp_path, elevation=elevation)

    with pytest.raises(engine.MuxpApplyError, match="strict MUXP validation.*1 errors"):
        engine.discover_muxp_files(str(tmp_path), "MUXP", "+34+132")


@pytest.mark.parametrize("version", ["Infinity", "-Infinity", "NaN"])
def test_nonfinite_update_versions_are_rejected(tmp_path, version):
    _muxp_file(tmp_path, version=version)

    with pytest.raises(engine.MuxpApplyError, match="invalid MUXP version"):
        engine.discover_muxp_files(str(tmp_path), "MUXP", "+34+132")


def test_conflicting_lower_version_is_rejected(tmp_path):
    _muxp_file(tmp_path, "old.muxp", version="1")
    _muxp_file(tmp_path, "conflict.muxp", version="1.0", elevation="2000")
    _muxp_file(tmp_path, "latest.muxp", version="2")

    with pytest.raises(engine.MuxpApplyError, match="different contents"):
        engine.discover_muxp_files(str(tmp_path), "MUXP", "+34+132")


@pytest.mark.parametrize("operation", ["fsync", "replace"])
def test_manifest_failure_removes_temp_and_preserves_previous(tmp_path, monkeypatch, operation):
    path = Path(engine.write_manifest(str(tmp_path), {"result": "previous"}))
    original = path.read_bytes()

    def fail(*args):
        assert path.with_suffix(".json.tmp").read_text().endswith("}\n")
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(engine.os, operation, fail)
    with pytest.raises(OSError, match="disk full"):
        engine.write_manifest(str(tmp_path), {"result": "applied"})
    assert path.read_bytes() == original
    assert not path.with_suffix(".json.tmp").exists()


@pytest.mark.parametrize("source", ["+34+132.dsf.tmp", "initial/tile/+34+132.dsf"])
def test_muxp_backup_copies_candidate_and_stashed_dsf(tmp_path, source):
    path = tmp_path / source
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"original DSF")
    tile = SimpleNamespace(build_dir=tmp_path, _muxp_result=SimpleNamespace(changed=True))

    backup = Path(MUXP.backup_existing_dsf(tile, path))

    assert backup.parent == tmp_path / "muxp_backups"
    assert backup.suffix == ".dsf"
    assert backup.read_bytes() == path.read_bytes()


def _build_synthetic_dsf(tmp_path, monkeypatch, queue):
    tile = SimpleNamespace(
        lat=34, lon=132, build_dir=str(tmp_path), mesh_zl=10,
        use_masks_for_inland=False, normal_map_strength=1,
        ratio_water=0, water_tech="XP12", overlay_lod=10000,
        default_zl=10, default_website="TEST", imprint_masks_to_dds=False,
    )
    # Three land vertices in a common depth-9 pool, including the north/east corner.
    # The extra point separates at level 9 to force subdivision.
    coords = np.array([
        [133, 35, 0, 0, 0],
        [133 - 1 / 1024, 35, 14000, 0, 0],
        [133, 35 - 1 / 1024, 7000, 0, 0],
        [133 - 3 / 1024, 35, 0, 0, 0],
    ]).ravel()
    triangles = np.array([0, 2, 1], dtype=np.uint32)
    types = np.array([0], dtype=np.uint32)
    texture = (0, 0, 10, "TEST")
    x_min, y_min, x_max, y_max = DSF._mesh_orthogrid_bounds(tile)
    zones = {
        (x, y): texture
        for x in range(x_min, x_max + 1)
        for y in range(y_min, y_max + 1)
    }
    monkeypatch.setattr(DSF, "quad_capacity_high", 3)
    monkeypatch.setattr(DSF.MESH, "read_mesh_file", lambda _: (1.3, 4, coords, 1, triangles, types))
    monkeypatch.setattr(DSF.BATHY, "recut_water_tris", lambda *_: (4, coords, None, None, 1, triangles, types))
    monkeypatch.setattr(DSF.BATHY, "compute_depth_ratio_bounds_from_masks", lambda *args: None)
    monkeypatch.setattr(DSF, "zone_list_to_ortho_dico", lambda _: zones)
    monkeypatch.setattr(DSF, "extract_elevation_and_bathymetry_data", lambda *_: (b"", b""))
    monkeypatch.setattr(DSF, "create_terrain_file", lambda *args, **kwargs: "test.ter")
    monkeypatch.setattr(DSF.UI, "is_cancel_requested", lambda: False)
    monkeypatch.setattr(DSF, "_plan_texture_requirements", lambda *_: {
        texture: {"texture_file_name": "test.dds", "rebuild": True},
    })
    (tmp_path / "Earth nav data" / "+30+130").mkdir(parents=True)

    assert DSF.build_dsf(tile, queue) == 1
    path = next((tmp_path / "Earth nav data").rglob("*.dsf.tmp"))
    dsf = XPLNEDSF("test", None)
    assert dsf.read(path) == 0
    return dsf


def test_depth_nine_pool_round_trip_preserves_edge_and_elevation(tmp_path, monkeypatch):
    queue = Queue()
    dsf = _build_synthetic_dsf(tmp_path, monkeypatch, queue)
    pool, point = dsf.Patches[0].triangles()[0][0]

    assert dsf.Scalings[pool][0][0] == 2 ** -9
    assert dsf.V[pool][point][:3] == [133, 35, 0]
    assert sorted(vertex[2] for vertex in dsf.V[pool]) == pytest.approx([0, 7000, 14000], abs=0.11)
    assert queue.get_nowait() == (0, 0, 10, "TEST")
    assert queue.empty()


def test_budget_rejects_out_of_range_elevation_code():
    metrics = BUDGET.summarize_dsf_pools(1, [1], [5], [[0, 0, 70000, 0, 0]])

    assert not metrics["structurally_valid"]
    assert "elevation" in " ".join(metrics["structural_errors"])


@pytest.mark.parametrize("failed_mode", ["wb", "ab"])
def test_dsf_write_failure_closes_file_and_removes_candidate(tmp_path, monkeypatch, failed_mode):
    opened = []

    class FailingWriter:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.stream.close()

        def write(self, data):
            raise OSError(errno.ENOSPC, "disk full")

    def fail_writing(path, mode):
        stream = open(path, mode)
        if mode == failed_mode:
            opened.append(stream)
            return FailingWriter(stream)
        return stream

    monkeypatch.setattr(DSF, "open", fail_writing, raising=False)
    with pytest.raises(OSError, match="disk full"):
        _build_synthetic_dsf(tmp_path, monkeypatch, Queue())

    assert len(opened) == 1 and opened[0].closed
    assert not list((tmp_path / "Earth nav data").rglob("*.dsf.tmp"))
