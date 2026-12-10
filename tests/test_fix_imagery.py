import io
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image


SRC_ROOT = Path(__file__).parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import O4_Imagery_Cache as CACHE
import O4_Imagery_Utils as IMG
from O4_ASHelper_Server import ASHelperJSONLServer, ASHelperServerCrashed


def test_cache_cleanup_selects_tile_instead_of_its_group(tmp_path):
    grouped_root = tmp_path / "grouped"
    target = grouped_root / "+30+130" / "+30+130" / "BI_16" / "0_0_BI16.jpg"
    neighbor = grouped_root / "+30+130" / "+34+132" / "BI_16" / "0_0_BI16.jpg"
    for path in (target, neighbor):
        path.parent.mkdir(parents=True)
        with Image.new("RGB", (32, 32), "white") as image:
            image.save(path)
            image.save(path.with_suffix(".webp"), lossless=True)

    report = CACHE.migrate_cache(
        "cleanup", root=grouped_root, tiles=["+30+130"], apply=True, confirmed=True,
        report_path=tmp_path / "report.json",
    )
    assert report["files_considered"] == 1
    assert report["files"][0]["status"] == "cleaned"
    assert not target.exists()
    assert neighbor.exists()

    flat_root = tmp_path / "flat"
    flat = flat_root / "+30+130" / "BI_16" / "0_0_BI16.jpg"
    similar = flat_root / "prefix+30+130" / "BI_16" / "0_0_BI16.jpg"
    for path in (flat, similar):
        path.parent.mkdir(parents=True)
        path.touch()
    assert CACHE.iter_jpeg_cache_files(flat_root, tiles=["+30+130"]) == [flat]


def test_corrupt_cache_reader_preserves_a_replacement(tmp_path, monkeypatch):
    path = tmp_path / "cache.jpg"
    path.write_bytes(b"corrupt")
    replacement = tmp_path / "new.jpg"
    Image.new("RGB", (32, 32), "blue").save(replacement)
    image_open = Image.open

    def replace_while_validating(source, *args, **kwargs):
        if replacement.exists() and Path(getattr(source, "name", source)) == path:
            if isinstance(source, (str, os.PathLike)):
                # Keep validation of the original bytes through a replacement.
                data = io.BytesIO(path.read_bytes())
                replacement.replace(path)
                return image_open(data, *args, **kwargs)
            replacement.replace(path)
        return image_open(source, *args, **kwargs)

    monkeypatch.setattr(CACHE.Image, "open", replace_while_validating)
    assert CACHE.image_file_is_ready(path)
    with image_open(path) as image:
        assert image.size == (32, 32)


def _jpeg_bytes():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), "blue").save(buffer, format="JPEG")
    return buffer.getvalue()


def test_truncated_jpeg_header_is_valid_but_cache_is_rejected(tmp_path):
    path = tmp_path / "truncated.jpg"
    path.write_bytes(_jpeg_bytes()[:-32])
    with Image.open(path) as image:
        assert image.size == (64, 64)
        image.verify()
    assert not CACHE.image_file_is_valid(path)
    assert not CACHE.image_file_is_ready(path)
    assert not path.exists()


@pytest.mark.parametrize("failure", ["connection", "truncated"])
@pytest.mark.parametrize("limit, attempts", [(0, 1), (2, 2)])
def test_image_retry_limits(monkeypatch, failure, limit, attempts):
    class Response:
        headers = {"Content-Type": "image/jpeg"}
        content = _jpeg_bytes()[:-32]

        def __str__(self):
            return "[200]"

    class Session:
        calls = 0

        def get(self, *_args, **_kwargs):
            self.calls += 1
            assert self.calls <= attempts
            if failure == "connection":
                raise IMG.requests.exceptions.ConnectionError()
            return Response()

    session = Session()
    monkeypatch.setattr(IMG.requests, "Session", lambda: session)
    monkeypatch.setattr(IMG.time, "sleep", lambda _delay: None)
    monkeypatch.setattr(IMG.UI, "is_cancel_requested", lambda: False)
    monkeypatch.setattr(IMG, "check_tms_response", True)
    monkeypatch.setattr(IMG, "max_connect_retries", limit if failure == "connection" else 0)
    monkeypatch.setattr(IMG, "max_baddata_retries", limit if failure == "truncated" else 0)
    state = IMG._TextureFetchState()

    success, _ = IMG.http_request_to_image(64, 64, "https://example.invalid", {}, session, state)

    assert success == 0
    assert session.calls == attempts
    if failure == "truncated":
        assert "corrupt_image" in state.reasons


def test_server_timeout_stops_blocked_child_before_restart(tmp_path):
    helper = tmp_path / "helper"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import sys, time\n"
        "sys.stdin.readline()\n"
        "time.sleep(4)\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)
    client = ASHelperJSONLServer(str(helper), response_timeout_s=0.1)
    try:
        client.start()
        child = client._process
        with pytest.raises(ASHelperServerCrashed, match="timed out") as error:
            client.convert_batch([])
        assert error.value.restarted
        assert child.returncode < 0
        with pytest.raises(ASHelperServerCrashed):
            client.convert_batch([])
        assert client.gpu_disabled
    finally:
        client.close()


@pytest.mark.parametrize("cancel", [False, True])
def test_single_converter_kills_on_timeout_or_cancel(monkeypatch, cancel):
    monkeypatch.setattr(IMG, "_DDS_CONVERTER_TIMEOUT_S", 0.1 if not cancel else 10)
    cancelled = threading.Event()
    monkeypatch.setattr(IMG.UI, "is_cancel_requested", cancelled.is_set)
    children = []
    popen = subprocess.Popen

    def track_child(*args, **kwargs):
        child = popen(*args, **kwargs)
        children.append(child)
        if cancel:
            cancelled.set()
        return child

    monkeypatch.setattr(IMG.subprocess, "Popen", track_child)
    command = [sys.executable, "-c", "import time; time.sleep(4)"]
    if cancel:
        assert IMG._run_dds_converter(command) is None
    else:
        with pytest.raises(subprocess.TimeoutExpired):
            IMG._run_dds_converter(command)
    assert children[0].returncode < 0


def test_dds_converter_receives_png_for_webp(tmp_path, monkeypatch):
    image = Image.new("RGB", (1, 1), "blue")
    source = tmp_path / "source.webp"
    source_dds = tmp_path / "reference.dds"
    image.save(source)
    image.save(source_dds, pixel_format="DXT1")
    executable = tmp_path / "converter"
    executable.write_text(
        f"#!{sys.executable}\n"
        "from pathlib import Path\n"
        "import sys\n"
        "input_path, output_path = map(Path, sys.argv[-2:])\n"
        "assert input_path.suffix == '.png'\n"
        "assert input_path.read_bytes().startswith(bytes.fromhex('89504e470d0a1a0a'))\n"
        "output_path.write_bytes(Path(__file__).with_name('reference.dds').read_bytes())\n",
        encoding="utf-8",
    )
    executable.chmod(0o755)
    textures = tmp_path / "textures"
    textures.mkdir()
    monkeypatch.setattr(IMG.UI, "Ortho4XP_dir", str(tmp_path))
    monkeypatch.setattr(IMG.UI, "dds_converter", "nvcompress", raising=False)
    monkeypatch.setattr(IMG.UI, "dds_format", "BC1", raising=False)
    monkeypatch.setattr(IMG.UI, "is_cancel_requested", lambda: False)
    monkeypatch.setattr(IMG, "dds_convert_cmd", str(executable), raising=False)
    monkeypatch.setattr(IMG, "providers_dict", {})
    tile = SimpleNamespace(build_dir=str(tmp_path), imprint_masks_to_dds=False, upscale_backend="none")

    assert IMG.convert_texture(tile, 0, 0, 16, "BI", source_file=source) == 1
    assert (textures / "0_0_BI16.dds").read_bytes() == source_dds.read_bytes()
    assert not list((tmp_path / "tmp").iterdir())


def test_cpu_conversion_uses_private_png_per_tile(tmp_path, monkeypatch):
    staging = tmp_path / "tmp"
    staging.mkdir()
    jpeg = tmp_path / "shared.jpg"
    Image.new("RGB", (4096, 4096), "blue").save(jpeg)
    monkeypatch.setattr(IMG.UI, "Ortho4XP_dir", str(tmp_path))
    monkeypatch.setattr(IMG.UI, "dds_converter", "nvcompress", raising=False)
    monkeypatch.setattr(IMG.UI, "preserve_batch_inputs", True, raising=False)
    monkeypatch.setattr(IMG.UI, "defer_gpu_batch", False, raising=False)
    monkeypatch.setattr(IMG, "dds_convert_cmd", "fake", raising=False)
    monkeypatch.setattr(IMG, "providers_dict", {"BI": {"code": "BI", "imagery_dir": "normal", "color_filters": "none"}})
    monkeypatch.setattr(IMG.CACHE, "find_cache_path", lambda *_args: None)
    monkeypatch.setattr(IMG, "validate_dds_file", lambda *_args, **_kwargs: (True, None))
    barrier = threading.Barrier(2, timeout=5)

    def fake_converter(command):
        barrier.wait()
        png, dds = map(Path, command[-2:])
        with Image.open(png) as image:
            alpha = image.getpixel((0, 0))[3]
        dds.write_bytes(bytes([alpha]))
        return 0

    monkeypatch.setattr(IMG, "_run_dds_converter", fake_converter)

    def convert(alpha):
        build_dir = tmp_path / str(alpha)
        textures = build_dir / "textures"
        textures.mkdir(parents=True)
        Image.new("L", (16, 16), alpha).save(textures / IMG.FNAMES.mask_file(0, 0, 18, "BI"))
        tile = SimpleNamespace(
            lat=34, lon=132 + (alpha == 200), build_dir=str(build_dir),
            imprint_masks_to_dds=True, upscale_backend="none",
        )
        assert IMG.convert_texture(tile, 0, 0, 18, "BI", source_file=str(jpeg)) == 1
        assert (textures / IMG.FNAMES.dds_file_name_from_attributes(0, 0, 18, "BI")).read_bytes() == bytes([alpha])

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(convert, (80, 200)))
    assert not list(staging.iterdir())


def test_combined_preview_reports_a_clear_error(tmp_path, monkeypatch):
    messages = []
    monkeypatch.setattr(IMG.FNAMES, "Preview_dir", str(tmp_path))
    monkeypatch.setattr(IMG.UI, "vprint", lambda _level, message: messages.append(message))
    monkeypatch.setattr(IMG.UI, "red_flag", False)
    monkeypatch.setenv("ORTHO4XP_LANG", "en")
    assert IMG.create_tile_preview(34, 132, 12, "EUR") == 0
    assert "EUR" in messages[0]
    assert "single imagery provider" in messages[0]
