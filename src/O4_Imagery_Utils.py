from O4_Parallel_Utils import parallel_execute
import O4_Mask_Utils as MASK
import O4_OSM_Utils as OSM
import O4_Mesh_Utils as MESH
import O4_Vector_Utils as VECT
import O4_File_Names as FNAMES
import O4_Geo_Utils as GEO
import O4_UI_Utils as UI
import O4_RAMDisk_Utils
import O4_Imagery_Cache as CACHE
import time
import os
import sys
import shutil
import subprocess
import io
import struct
import requests
import queue
import random
import importlib.util
import tempfile
import uuid
import threading
from math import ceil, log, tan, pi, floor
import numpy
from PIL import Image, ImageFilter, ImageEnhance, ImageOps

Image.MAX_IMAGE_PIXELS = 1000000000  # Not a decompression bomb attack!

has_URL = False
try:
    # Resolve the provider module from the repository/module location instead
    # of from the process working directory.  The old ../../Providers fallback
    # pointed outside the repository when this module was imported directly.
    _provider_path_candidates = [
        os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "Providers", "O4_Custom_URL.py")
        ),
        os.path.abspath(
            os.path.join(FNAMES.Provider_dir, "O4_Custom_URL.py")
        ),
    ]
    _provider_path = next(
        (path for path in _provider_path_candidates if os.path.isfile(path)),
        None,
    )
    if _provider_path is None:
        raise FileNotFoundError(
            "Providers/O4_Custom_URL.py was not found in the repository"
        )
    _provider_spec = importlib.util.spec_from_file_location(
        "O4_Custom_URL", _provider_path
    )
    if _provider_spec is None or _provider_spec.loader is None:
        raise ImportError(f"could not create a module loader for {_provider_path}")
    URL = importlib.util.module_from_spec(_provider_spec)
    _provider_spec.loader.exec_module(URL)
    has_URL = True
except Exception as error:
    print(
        "ERROR: Could not load Providers/O4_Custom_URL.py:",
        error,
    )

http_timeout = 10
check_tms_response = False
max_connect_retries = 10
max_baddata_retries = 10
_DDS_CONVERTER_TIMEOUT_S = 300.0

user_agent_generic = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:52.0) Gecko/20100101 Firefox/52.0"
)
request_headers_generic = {
    "User-Agent": user_agent_generic,
    "Accept": "*/*",
    "Connection": "keep-alive",
    "Accept-Encoding": "gzip, deflate",
}

use_magick = False
use_texture_converter = False
as_helper_cmd = None
upscale_scope = "all"
imagery_cache_format = CACHE.DEFAULT_CACHE_FORMAT
imagery_cache_quality = ""


class _TextureFetchState:
    """Thread-safe state for quality-affecting provider responses."""

    def __init__(self):
        self._lock = threading.Lock()
        self._degradation_reasons = []

    def mark(self, reason):
        with self._lock:
            if reason not in self._degradation_reasons:
                self._degradation_reasons.append(reason)

    def mark_lower_zoom(self):
        self.mark("unexpected_lower_zoom")

    @property
    def degraded(self):
        with self._lock:
            return bool(self._degradation_reasons)

    @property
    def reasons(self):
        with self._lock:
            return tuple(self._degradation_reasons)


def validate_imagery_cache_settings(cache_format=None, quality=None):
    """Validate and normalize the global Orthophotos cache settings."""
    return CACHE.validate_cache_settings(
        imagery_cache_format if cache_format is None else cache_format,
        imagery_cache_quality if quality is None else quality,
    )


def imagery_cache_paths(
    til_x_left, til_y_top, zoomlevel, provider_code, file_dir
):
    return CACHE.cache_paths(
        file_dir, til_x_left, til_y_top, zoomlevel, provider_code
    )


def preferred_imagery_cache_path(
    til_x_left, til_y_top, zoomlevel, provider_code, file_dir
):
    cache_format, _ = validate_imagery_cache_settings()
    return CACHE.preferred_cache_path(
        file_dir,
        til_x_left,
        til_y_top,
        zoomlevel,
        provider_code,
        cache_format,
    )


def find_imagery_cache_path(
    til_x_left, til_y_top, zoomlevel, provider_code, file_dir
):
    return CACHE.find_cache_path(
        file_dir, til_x_left, til_y_top, zoomlevel, provider_code
    )


def save_imagery_cache_image(image, file_path, jpeg_quality=None):
    """Save a cache image using the format encoded by its destination path."""
    extension = os.path.splitext(file_path)[1].lower().lstrip(".")
    if extension == "webp":
        _, quality = validate_imagery_cache_settings("webp", imagery_cache_quality)
        CACHE.save_cache_image(image, file_path, "webp", quality)
    else:
        CACHE.save_cache_image(image, file_path, "jpg", jpeg_quality)


def prepare_image_for_external_input(source_path):
    return CACHE.prepare_external_image_input(
        source_path, os.path.join(UI.Ortho4XP_dir, "tmp")
    )


def migrate_imagery_cache(**kwargs):
    return CACHE.migrate_cache(**kwargs)

UPSCALE_SCOPES = ("none", "all", "airport")


def normalize_upscale_scope(value):
    """Normalize the scope of optional 2x upscaling.

    The default is ``all`` to preserve the historical behavior when older
    tile configuration files do not contain the new key.
    """
    aliases = {
        "airport_only": "airport",
        "airports": "airport",
        "all_textures": "all",
    }
    normalized = aliases.get(str(value).strip().lower(), str(value).strip().lower())
    return normalized if normalized in UPSCALE_SCOPES else "all"


def resolve_dds_format(dds_format, has_alpha):
    """Resolve a configured DDS format to the concrete BC format.

    AUTO is deliberately resolved after all image preparation, so an RGBA
    source whose alpha channel is fully opaque can still use BC1.  Explicit
    BC1 remains safe for masked inputs by promoting them to BC3, preserving
    the existing compatibility behavior.
    """
    normalized = str(dds_format).strip().upper()
    if normalized == "AUTO":
        return "BC3" if has_alpha else "BC1"
    if normalized == "BC1" and has_alpha:
        return "BC3"
    return normalized


def should_upscale_texture(tile, til_x_left, til_y_top, zoomlevel, provider_code):
    """Return whether this concrete texture is eligible for 2x upscaling."""
    backend = normalize_upscale_backend(
        getattr(tile, "upscale_backend", globals().get("upscale_backend", "none"))
    )
    if backend == "none":
        return False
    scope = normalize_upscale_scope(
        getattr(tile, "upscale_scope", globals().get("upscale_scope", "all"))
    )
    if scope == "none":
        return False
    if scope == "all":
        return True
    airport_keys = getattr(tile, "airport_highres_texture_keys", ())
    key = (int(til_x_left), int(til_y_top), int(zoomlevel), str(provider_code))
    return key in airport_keys


def expected_texture_dimensions(tile, til_x_left, til_y_top, zoomlevel, provider_code):
    """Return the expected final DDS dimensions for a texture key."""
    source_size = 4096
    if should_upscale_texture(tile, til_x_left, til_y_top, zoomlevel, provider_code):
        source_size *= 2
    return source_size, source_size


def dds_format_support_error(dds_converter, dds_format):
    normalized = str(dds_format).strip().upper()
    if normalized not in ("AUTO", "BC1", "BC3", "BC7"):
        return f"Unsupported DDS format: {dds_format}"
    if normalized == "BC7" and dds_converter != "nvcompress":
        return (
            "BC7 DDS output is only supported with nvcompress; "
            f"{dds_converter} cannot be used."
        )
    return None


def validate_dds_bytes(
    payload,
    expected_format=None,
    expected_dimensions=None,
    require_mipmaps=False,
):
    """Validate DDS bytes and their complete compressed payload size.

    A converter returning zero is not sufficient evidence that the output is
    usable.  This check intentionally accepts both legacy DXT headers and the
    DX10 header used by BC7-capable tools, while rejecting truncated or
    mismatched output before a tile can be activated.
    """
    try:
        data = bytes(payload)
        file_size = len(data)
        if file_size < 128:
            return False, f"DDS output is too small ({file_size} bytes)"
        header = data[:148]
        if len(header) < 128 or header[:4] != b"DDS ":
            return False, "DDS magic/header is missing"
        if struct.unpack_from("<I", header, 4)[0] != 124:
            return False, "DDS header size is invalid"

        height = struct.unpack_from("<I", header, 12)[0]
        width = struct.unpack_from("<I", header, 16)[0]
        if width < 1 or height < 1:
            return False, "DDS dimensions are invalid"
        if expected_dimensions is not None:
            expected_width, expected_height = expected_dimensions
            if (width, height) != (int(expected_width), int(expected_height)):
                return False, (
                    f"DDS dimensions are {(width, height)}, expected "
                    f"{(int(expected_width), int(expected_height))}"
                )

        mipmaps = struct.unpack_from("<I", header, 28)[0] or 1
        max_mipmaps = max(width, height).bit_length()
        if mipmaps > max_mipmaps:
            return False, f"DDS mip count {mipmaps} exceeds {max_mipmaps}"
        if require_mipmaps and mipmaps != max_mipmaps:
            return False, (
                f"DDS output mip count is {mipmaps}, expected full chain {max_mipmaps}"
            )
        if struct.unpack_from("<I", header, 76)[0] != 32:
            return False, "DDS pixel-format header size is invalid"

        fourcc = header[84:88]
        dx10 = fourcc == b"DX10"
        data_offset = 128
        if fourcc == b"DXT1":
            actual_format = "BC1"
            block_size = 8
        elif fourcc == b"DXT5":
            actual_format = "BC3"
            block_size = 16
        elif dx10:
            if len(header) < 148:
                return False, "DDS DX10 header is missing"
            dxgi_format = struct.unpack_from("<I", header, 128)[0]
            dxgi_formats = {
                71: ("BC1", 8),
                72: ("BC1", 8),
                77: ("BC3", 16),
                78: ("BC3", 16),
                98: ("BC7", 16),
                99: ("BC7", 16),
            }
            try:
                actual_format, block_size = dxgi_formats[dxgi_format]
            except KeyError:
                return False, f"unsupported DDS DXGI format {dxgi_format}"
            data_offset = 148
        else:
            return False, f"unsupported DDS compression FourCC {fourcc!r}"

        if expected_format is not None:
            normalized_format = str(expected_format).upper()
            if actual_format != normalized_format:
                return False, (
                    f"DDS format is {actual_format}, expected {normalized_format}"
                )

        expected_payload = 0
        level_width = width
        level_height = height
        for _ in range(mipmaps):
            expected_payload += (
                max(1, (level_width + 3) // 4)
                * max(1, (level_height + 3) // 4)
                * block_size
            )
            level_width = max(1, level_width // 2)
            level_height = max(1, level_height // 2)
        expected_size = data_offset + expected_payload
        if file_size != expected_size:
            return False, (
                f"DDS payload size is {file_size}, expected {expected_size}"
            )
    except (OSError, struct.error, ValueError) as error:
        return False, f"could not validate DDS: {error}"
    return True, None


def validate_dds_file(
    path,
    expected_format=None,
    expected_dimensions=None,
    require_mipmaps=False,
):
    """Read and validate one DDS file using the common byte validator."""
    try:
        if not os.path.isfile(path):
            return False, "DDS output is missing"
        with open(path, "rb") as stream:
            payload = stream.read()
    except OSError as error:
        return False, f"could not validate DDS: {error}"
    return validate_dds_bytes(
        payload,
        expected_format=expected_format,
        expected_dimensions=expected_dimensions,
        require_mipmaps=require_mipmaps,
    )


def read_dds_dimensions(path):
    """Return validated DDS dimensions for terrain metadata synchronization."""
    valid, error = validate_dds_file(path, require_mipmaps=True)
    if not valid:
        raise ValueError(error)
    with open(path, "rb") as stream:
        header = stream.read(20)
    if len(header) < 20 or header[:4] != b"DDS ":
        raise ValueError("DDS magic/header is missing")
    height, width = struct.unpack_from("<II", header, 12)
    if width != height:
        raise ValueError(
            f"DDS dimensions must be square for LOAD_CENTER: {(width, height)}"
        )
    return int(width), int(height)

if "dar" in sys.platform:
    # 1. Try native 'magick' (Apple Silicon optimization)
    # We prioritize magick over the bundled nvcompress fallback on macOS.
    magick_cmd = shutil.which("magick")
    if magick_cmd:
        dds_convert_cmd = magick_cmd
        use_magick = True
    else:
        use_magick = False
        dds_convert_cmd = os.path.join(
            UI.Ortho4XP_dir, "Utils", "mac", "nvcompress"
        )
        use_texture_converter = False
    
    # Apple Silicon Helper for Metal image processing and media utilities.
    as_helper_cmd = os.path.join(UI.Ortho4XP_dir, "Utils", "mac", "ASHelper")
    if not os.path.exists(as_helper_cmd):
        as_helper_cmd = None

    gdal_transl_cmd = "gdal_translate"
    gdalwarp_cmd = "gdalwarp"
    devnull_rdir = " >/dev/null 2>&1"
elif "win" in sys.platform:
    dds_convert_cmd = os.path.join(
        UI.Ortho4XP_dir, "Utils", "win", "nvcompress", "nvcompress.exe"
    )
    gdal_transl_cmd = "gdal_translate.exe"
    gdalwarp_cmd = "gdalwarp.exe"
    devnull_rdir = " > nul  2>&1"
else:
    #dds_convert_cmd = "nvcompress"
    dds_convert_cmd = os.path.join(
        UI.Ortho4XP_dir, "Utils", "lin", "nvcompress"
        )
    gdal_transl_cmd = "gdal_translate"
    gdalwarp_cmd = "gdalwarp"
    devnull_rdir = " >/dev/null 2>&1 "

################################################################################
#
#  PART I : Initialization of providers, extents, and color filters
#
################################################################################

providers_dict = {}
combined_providers_dict = {}
local_combined_providers_dict = {}
extents_dict = {"global": {"dir": None, "code": "global"}}
color_filters_dict = {"none": []}

################################################################################
def initialize_extents_dict():
    for dir_name in os.listdir(FNAMES.Extent_dir):
        if not os.path.isdir(os.path.join(FNAMES.Extent_dir, dir_name)):
            continue
        for file_name in os.listdir(os.path.join(FNAMES.Extent_dir, dir_name)):
            if "." not in file_name or file_name.split(".")[-1] != "ext":
                continue
            extent_code = file_name.split(".")[0]
            extent = {}
            f = open(
                os.path.join(FNAMES.Extent_dir, dir_name, file_name),
                "r",
                encoding="utf-8",
            )
            valid_extent = True
            for line in f.readlines():
                line = line[:-1]
                if "#" in line:
                    line = line.split("#")[0]
                if "=" not in line:
                    continue
                try:
                    key = line.split("=")[0]
                    value = line[len(key) + 1 :]
                    extent[key] = value
                except:
                    print("Error for extent", extent_code, "in line", line)
                    continue
                # structuring data
                if key == "epsg_code":
                    try:
                        GEO.record_epsg(int(value))
                    except:
                        # HACK for Slovenia
                        if int(value) == 102060:
                            GEO.record_epsg(3912)
                        else:
                            print("Error in epsg code for extent", extent_code)
                            valid_extent = False
                elif key == "mask_bounds":
                    try:
                        extent[key] = [float(x) for x in value.split(",")]
                    except:
                        print(
                            "Error in reading mask bounds for extent",
                            extent_code,
                        )
                        valid_extent = False
                elif key == "buffer_width":
                    try:
                        extent[key] = float(value)
                    except:
                        print(
                            "Error in reading mask buffer width for extent",
                            extent_code,
                        )
                        valid_extent = False
                elif key == "mask_width":
                    try:
                        extent[key] = float(value)
                    except:
                        print(
                            "Error in reading mask width for extent",
                            extent_code,
                        )
                        valid_extent = False
            if valid_extent:
                extent["code"] = extent_code
                extent["dir"] = dir_name
                extents_dict[extent_code] = extent
            else:
                print("Error in reading extent definition file for", file_name)
                pass
            f.close()


################################################################################

################################################################################
def initialize_color_filters_dict():
    for file_name in os.listdir(FNAMES.Filter_dir):
        if "." not in file_name or file_name.split(".")[-1] != "flt":
            continue
        color_code = file_name.split(".")[0]
        f = open(os.path.join(FNAMES.Filter_dir, file_name), "r")
        valid_color_filters = True
        color_filters = []
        for line in f.readlines():
            line = line[:-1]
            if "#" in line:
                line = line.split("#")[0]
            if not line:
                continue
            try:
                items = line.split()
                color_filters.append([items[0]] + [float(x) for x in items[1:]])
            except:
                valid_color_filters = False
        if valid_color_filters:
            color_filters_dict[color_code] = color_filters
        else:
            print(
                "Could not understand color filter ",
                color_code,
                ", skipping it.",
            )
            pass
        f.close()


################################################################################

################################################################################
def initialize_providers_dict():
    for dir_name in os.listdir(FNAMES.Provider_dir):
        if not os.path.isdir(os.path.join(FNAMES.Provider_dir, dir_name)):
            continue
        for file_name in os.listdir(
            os.path.join(FNAMES.Provider_dir, dir_name)
        ):
            if "." not in file_name or file_name.split(".")[-1] != "lay":
                continue
            provider_code = file_name.split(".")[0]
            provider = {}
            f = open(
                os.path.join(FNAMES.Provider_dir, dir_name, file_name), "r"
            )
            valid_provider = True
            for line in f.readlines():
                line = line.strip()
                if "#" in line:
                    if line[0] == "#":
                        continue
                    else:
                        line = line.split("#")[0]
                if "=" not in line:
                    continue
                items = line.split("=")
                key = items[0].strip()
                value = "=".join(items[1:]).strip()
                provider[key] = value
                # structuring data
                if key == "request_type" and value not in [
                    "wms",
                    "wmts",
                    "tms",
                    "local_tms",
                ]:
                    UI.vprint(
                        0,
                        "Unknown request_type field for provider",
                        provider_code,
                        ":",
                        value,
                    )
                    valid_provider = False
                if key == "grid_type" and value not in ["webmercator"]:
                    UI.vprint(
                        0,
                        "Unknown grid_type field for provider",
                        provider_code,
                        ":",
                        value,
                    )
                    valid_provider = False
                elif key == "fake_headers":
                    try:
                        provider[key] = eval(value)
                        if type(provider[key]) is not dict:
                            print(
                                "Definition of fake headers for provider",
                                provider_code,
                                "not valid.",
                            )
                            valid_provider = False
                    except:
                        print(
                            "Definition of fake headers for provider",
                            provider_code,
                            "not valid.",
                        )
                        valid_provider = False
                elif key == "epsg_code":
                    try:
                        GEO.record_epsg(int(value))
                    except:
                        # HACK for Slovenia
                        if int(value) == 102060:
                            GEO.record_epsg(3912)
                        else:
                            UI.vprint(
                                0,
                                "Error in epsg code for provider",
                                provider_code,
                            )
                            valid_provider = False
                elif key == "in_GUI":
                    try:
                        provider["in_GUI"] = eval(value)
                        if not isinstance(provider["in_GUI"], bool):
                            UI.vprint(
                                0,
                                "Error in GUI status for provider",
                                provider_code,
                            )
                            provider["in_GUI"] = True
                    except:
                        UI.vprint(
                            0, "Error in GUI status for provider", provider_code
                        )
                        provider["in_GUI"] = True
                elif key == "image_type":
                    pass
                elif key == "url_prefix":
                    pass
                elif key == "url_template":
                    pass
                elif key == "layers":
                    pass
                elif key in ["wms_size", "tile_size"]:
                    try:
                        provider[key] = int(value)
                        if provider[key] < 100 or provider[key] > 10000:
                            print(
                                "Wm(t)s size for provider ",
                                provider_code,
                                "seems off limits, provider skipped.",
                            )
                    except:
                        print(
                            "Error in reading wms size for provider",
                            provider_code,
                        )
                        valid_provider = False
                elif key in ["wms_version", "wmts_version"]:
                    if len(value.split(".")) < 2:
                        print(
                            "Error in reading wms version for provider",
                            provider_code,
                        )
                        valid_provider = False
                elif key == "top_left_corner":
                    try:
                        provider[key] = [
                            numpy.array([float(x) for x in value.split()])
                            for _ in range(40)
                        ]
                    except:
                        print(
                            "Error in reading top left corner for provider",
                            provider_code,
                        )
                        valid_provider = False
                elif key == "scaledenominator":
                    try:
                        provider[key] = numpy.array(
                            [float(x) for x in value.split()]
                        )
                    except:
                        print(
                            "Error in reading scaledenominator for provider",
                            provider_code,
                        )
                        valid_provider = False
                elif key == "tilematrixset":
                    pass
                elif key == "resolutions":
                    try:
                        provider[key] = numpy.array(
                            [float(x) for x in value.split()]
                        )
                    except:
                        print(
                            "Error in reading resolutions for provider",
                            provider_code,
                        )
                        valid_provider = False
                elif key == "max_threads":
                    try:
                        provider[key] = int(value)
                    except:
                        pass
                elif key == "extent":
                    pass
                elif key == "color_filters":
                    if value not in color_filters_dict:
                        print(
                            "Error in reading color_filter for provider",
                            provider_code,
                            ". Assuming none.",
                        )
                        provider[key] = "none"
                elif key == "imagery_dir":
                    if value not in ("grouped", "normal", "code"):
                        print(
                            "Error in reading imagery_dir for provider",
                            provider_code,
                            ". Assuming grouped.",
                        )
                        provider[key] = "grouped"
            if ("request_type" in provider) and (
                provider["request_type"] == "wmts"
            ):
                try:
                    tilematrixsets = read_tilematrixsets(
                        os.path.join(
                            FNAMES.Provider_dir,
                            dir_name,
                            "capabilities_" + provider_code + ".xml",
                        )
                    )
                except:
                    try:
                        tilematrixsets = read_tilematrixsets(
                            os.path.join(
                                FNAMES.Provider_dir,
                                dir_name,
                                "capabilities.xml",
                            )
                        )
                    except:
                        print(
                            "Error in reading capabilities for provider",
                            provider_code,
                        )
                        valid_provider = False
                if valid_provider:
                    try:
                        tms_found = False
                        for tilematrixset in tilematrixsets:
                            if (
                                tilematrixset["identifier"]
                                == provider["tilematrixset"]
                            ):
                                provider["tilematrixset"] = tilematrixset
                                tms_found = True
                                break
                        if tms_found:
                            provider["scaledenominator"] = numpy.array(
                                [
                                    float(x["ScaleDenominator"])
                                    for x in provider["tilematrixset"][
                                        "tilematrices"
                                    ]
                                ]
                            )
                            provider["top_left_corner"] = [
                                [float(x) for x in y["TopLeftCorner"].split()]
                                for y in provider["tilematrixset"][
                                    "tilematrices"
                                ]
                            ]
                        else:
                            print("no tilematrixset found")
                            valid_provider = False
                    except:
                        print(
                            "Error in reading capabilities for provider",
                            provider_code,
                        )
                        valid_provider = False
            if valid_provider:
                provider["code"] = provider_code
                provider["directory"] = dir_name
                if "in_GUI" not in provider:
                    provider["in_GUI"] = True
                if "image_type" not in provider:
                    provider["image_type"] = "jpeg"
                if "extent" not in provider:
                    provider["extent"] = "global"
                if "color_filters" not in provider:
                    provider["color_filters"] = "none"
                if "imagery_dir" not in provider:
                    provider["imagery_dir"] = "grouped"
                if "scaledenominator" in provider:
                    units_per_pix = (
                        0.00028
                        if provider["epsg_code"] not in ["4326"]
                        else 2.5152827955e-09
                    )
                    provider["resolutions"] = (
                        units_per_pix * provider["scaledenominator"]
                    )
                if ("grid_type" in provider) and provider[
                    "grid_type"
                ] == "webmercator":
                    provider["request_type"] = "tms"
                    provider["tile_size"] = 256
                    provider["epsg_code"] = "3857"
                    provider["top_left_corner"] = [
                        [-20037508.34, 20037508.34] for i in range(0, 21)
                    ]
                    provider["resolutions"] = numpy.array(
                        [20037508.34 / (128 * 2 ** i) for i in range(0, 21)]
                    )
                if "request_type" not in provider:
                    UI.vprint(
                        0,
                        "Error in reading provider definition ",
                        "file for",
                        file_name,
                    )
                else:
                    providers_dict[provider_code] = provider
            else:
                UI.vprint(
                    0,
                    "Error in reading provider definition file for",
                    file_name,
                )
            f.close()


################################################################################

################################################################################
def initialize_combined_providers_dict():
    for file_name in os.listdir(FNAMES.Provider_dir):
        if "." not in file_name or file_name.split(".")[-1] != "comb":
            continue
        provider_code = file_name.split(".")[0]
        try:
            comb_list = []
            f = open(os.path.join(FNAMES.Provider_dir, file_name), "r")
            for line in f.readlines():
                if "#" in line:
                    line = line.split("#")[0]
                if not line[:-1]:
                    continue
                layer_code, extent_code, color_code, priority = line[
                    :-1
                ].split()
                if layer_code not in providers_dict:
                    print(
                        "Unknown provider in combined provider",
                        provider_code,
                        ":",
                        layer_code,
                    )
                    continue
                if extent_code == "default":
                    extent_code = providers_dict[layer_code]["extent"]
                if (extent_code not in extents_dict) or (
                    extent_code[0] == "!"
                    and (extent_code[1:] not in extents_dict)
                ):
                    print(
                        "Unknown extent in combined provider",
                        provider_code,
                        ":",
                        extent_code,
                    )
                    continue
                if color_code == "default":
                    try:
                        color_code = providers_dict[layer_code]["color_filters"]
                    except:
                        print(
                            "Unknown color filter in combined provider",
                            provider_code,
                            ":",
                            color_code,
                        )
                        continue
                if color_code not in color_filters_dict:
                    try:
                        if color_code[0] == "L":
                            b = 1
                        elif color_code[0] == "D":
                            b = -1
                        brightness = b * float(color_code[1:3])
                        contrast = float(color_code[4:6])
                        color_filters_dict[color_code] = [
                            ["brightness-contrast", brightness, contrast]
                        ]
                        if len(color_code) > 6:
                            saturation = float(color_code[7:9])
                            color_filters_dict[color_code].append(
                                ["saturation", saturation]
                            )
                    except:
                        print(
                            "Unknown color filter in combined provider",
                            provider_code,
                            ":",
                            color_code,
                        )
                        continue
                if priority not in ["low", "medium", "high", "mask"]:
                    print(
                        "Unknown priority in combined provider",
                        provider_code,
                        ":",
                        priority,
                    )
                    continue
                comb_list.append(
                    {
                        "layer_code": layer_code,
                        "extent_code": extent_code,
                        "color_code": color_code,
                        "priority": priority,
                    }
                )
            f.close()
            if comb_list:
                combined_providers_dict[provider_code] = comb_list
            else:
                print(
                    "Combined provider",
                    provider_code,
                    "did not contained valid providers, skipped.",
                )
        except:
            print(
                "Error reading definition of combined provider", provider_code
            )


################################################################################

################################################################################
def initialize_local_combined_providers_dict(tile):
    # This function will select from list of providers the only
    # ones whose coverage intersect the given tile.
    global local_combined_providers_dict, extents_dict
    UI.vprint(1, "-> Initializing providers with potential data on this tile.")
    local_combined_providers_dict = {}
    test_set = set([tile.default_website])
    for region in tile.zone_list[:]:
        test_set.add(region[2])
    for provider_code in test_set.intersection(combined_providers_dict):
        comb_list = []
        for rlayer in combined_providers_dict[provider_code]:
            is_mask_layer = (
                (tile.lat, tile.lon, tile.mask_zl)
                if rlayer["priority"] == "mask"
                else False
            )
            if has_data(
                (tile.lon, tile.lat + 1, tile.lon + 1, tile.lat),
                rlayer["extent_code"],
                is_mask_layer,
            ):
                comb_list.append(rlayer)
        if not comb_list:
            UI.vprint(
                1,
                "Combined provider",
                provider_code,
                "did not contained data for this tile, exiting.",
            )
            return 0
        if len(comb_list) == 1:
            local_combined_providers_dict[provider_code] = comb_list
            continue
        # len(comb_list > 1)
        new_comb_list = []
        for rlayer in comb_list:
            name = rlayer["extent_code"]
            if name[0] == "!":
                name = name[1:]
            if extents_dict[name]["dir"] == "LowRes":
                new_rlayer = dict(rlayer)
                new_extent_code = (
                    name + "_" + FNAMES.short_latlon(tile.lat, tile.lon)
                )
                new_rlayer["extent_code"] = new_extent_code
                new_comb_list.append(new_rlayer)
                extents_dict[new_extent_code] = {
                    "dir": "Auto",
                    "code": new_extent_code,
                    "mask_bounds": [
                        tile.lon - 0.1,
                        tile.lat - 0.1,
                        tile.lon + 1.1,
                        tile.lat + 1.1,
                    ],
                }
                if os.path.exists(
                    os.path.join(
                        FNAMES.Extent_dir, "Auto", new_extent_code + ".png"
                    )
                ):
                    UI.vprint(1, "    Recycling layer mask for ", name)
                    continue
                UI.vprint(1, "    Building layer mask for ", name)
                # need to build the extent mask over that tile
                os.makedirs(os.path.join(FNAMES.Extent_dir, "Auto"), exist_ok=True)
                cached_file_name = os.path.join(
                    FNAMES.Extent_dir, "LowRes", name + ".osm.bz2"
                )
                pixel_size = 10
                try:
                    buffer_width = (
                        extents_dict[name]["buffer_width"] / pixel_size
                    )
                except:
                    buffer_width = 0.0
                try:
                    mask_width = int(
                        extents_dict[name]["mask_width"] / pixel_size
                    )
                except:
                    mask_width = int(100 / pixel_size)
                pixel_size = pixel_size / 111139
                vector_map = VECT.Vector_Map()
                osm_layer = OSM.OSM_layer()
                if not os.path.exists(cached_file_name):
                    UI.vprint(
                        0,
                        "Error, missing OSM data for extent code",
                        name,
                        ", exiting.",
                    )
                    del extents_dict[new_extent_code]
                    return 0
                if not OSM.OSM_query_to_OSM_layer(
                    None,
                    "",
                    osm_layer,
                    "all",
                    cached_file_name=cached_file_name,
                ):
                    UI.vprint(0, "Error, erroneous OSM data for extent code", name)
                    del extents_dict[new_extent_code]
                    return 0
                multipolygon_area = OSM.OSM_to_MultiPolygon(osm_layer, 0, 0)
                del osm_layer
                if not multipolygon_area.area:
                    UI.vprint(
                        0,
                        "Error, erroneous OSM data for extent code",
                        name,
                        ", skipped.",
                    )
                    continue
                vector_map.encode_MultiPolygon(
                    multipolygon_area,
                    VECT.dummy_alt,
                    "WATER",
                    check=False,
                    cut=False,
                )
                vector_map.write_node_file(name + ".node")
                vector_map.write_poly_file(name + ".poly")
                MESH.triangulate(name, ".")
                (
                    (xmin, ymin, xmax, ymax),
                    mask_im,
                ) = MASK.triangulation_to_image(
                    name,
                    pixel_size,
                    (
                        tile.lon - 0.1,
                        tile.lat - 0.1,
                        tile.lon + 1.1,
                        tile.lat + 1.1,
                    ),
                )
                if buffer_width:
                    mask_im = mask_im.filter(
                        ImageFilter.GaussianBlur(buffer_width / 4)
                    )
                    if buffer_width > 0:
                        mask_im = Image.fromarray(
                            (
                                numpy.array(mask_im, dtype=numpy.uint8) > 0
                            ).astype(numpy.uint8)
                            * 255
                        )
                    else:  # buffer width can be negative
                        mask_im = Image.fromarray(
                            (
                                numpy.array(mask_im, dtype=numpy.uint8) == 255
                            ).astype(numpy.uint8)
                            * 255
                        )
                if mask_width:
                    mask_width += 1
                    img_array = numpy.array(mask_im, dtype=numpy.uint8)
                    kernel = numpy.ones(int(mask_width)) / int(mask_width)
                    kernel = numpy.array(range(1, 2 * mask_width))
                    kernel[mask_width:] = range(mask_width - 1, 0, -1)
                    kernel = kernel / mask_width ** 2
                    for i in range(0, len(img_array)):
                        img_array[i] = numpy.convolve(
                            img_array[i], kernel, "same"
                        )
                    img_array = img_array.transpose()
                    for i in range(0, len(img_array)):
                        img_array[i] = numpy.convolve(
                            img_array[i], kernel, "same"
                        )
                    img_array = img_array.transpose()
                    img_array[img_array >= 128] = 255
                    img_array[img_array < 128] *= 2
                    img_array = numpy.array(img_array, dtype=numpy.uint8)
                    mask_im = Image.fromarray(img_array)
                mask_im.save(
                    os.path.join(
                        FNAMES.Extent_dir, "Auto", new_extent_code + ".png"
                    )
                )
                for f in [
                    name + ".poly",
                    name + ".node",
                    name + ".1.node",
                    name + ".1.ele",
                ]:
                    try:
                        os.remove(f)
                    except:
                        pass
            else:
                new_comb_list.append(rlayer)
        local_combined_providers_dict[provider_code] = new_comb_list
    UI.vprint(2, "     Done.")
    return 1


################################################################################

################################################################################
def read_tilematrixsets(file_name):
    f = open(file_name, "r")

    def xml_decode(line):
        field = line.split("<")[1].split(">")[0]
        str_value = line.split(">")[1].split("<")[0]
        return [field, str_value]

    tilematrixsets = []
    line = f.readline()
    while line:
        if line.strip() == "<TileMatrixSet>":
            tilematrixset = {}
            tilematrixset["tilematrices"] = []
            line = f.readline()
            while not line.strip() == "</TileMatrixSet>":
                if line.strip() == "<TileMatrix>":
                    tilematrix = {}
                    line = f.readline()
                    while not line.strip() == "</TileMatrix>":
                        field, str_value = xml_decode(line)
                        if "Identifier" in field:
                            field = "identifier"
                        tilematrix[field] = str_value
                        line = f.readline()
                    tilematrixset["tilematrices"].append(tilematrix)
                elif "Identifier" in line:
                    field, str_value = xml_decode(line)
                    tilematrixset["identifier"] = str_value
                line = f.readline()
            tilematrixsets.append(tilematrixset)
        else:
            pass
        line = f.readline()
    f.close()
    return tilematrixsets


################################################################################

################################################################################
def has_data(
    bbox,
    extent_code,
    return_mask=False,
    mask_size=(4096, 4096),
    is_sharp_resize=False,
    is_mask_layer=False,
):
    # This function checks wether a given provider has data instersecting the
    # given bbox.
    # It returns either False or True or (in the latter case) the mask image
    # over the bbox and properly resized according to input parameter.
    # is_sharp_resize determines if the upsamplique of the extent mask is
    # nearest (good when sharp transitions are ) or bicubic (good in all other
    # cases)
    # is_mask_layer (assuming EPSG:4326) allows to "multiply" extent masks
    # with water masks, this is a smooth alternative for the old
    # sea_texture_params.
    # IMPORTANT 1 : THE EXTENT AND THE BBOX NEED TO BE USING THE SAME REFERENCE
    # FRAME (e.g. ESPG CODE)
    # IMPORTANT 2 : (x0,y0) is the top-left corner, (x1,y1) is the bottom-right
    (x0, y0, x1, y1) = bbox
    try:
        # global layers need special treatment
        if extent_code == "global" and (not is_mask_layer or (x1 - x0) == 1):
            return (not return_mask) or Image.new("L", mask_size, "white")
        if extent_code[0] == "!":
            extent_code = extent_code[1:]
            negative = True
        else:
            negative = False
        (xmin, ymin, xmax, ymax) = (
            extents_dict[extent_code]["mask_bounds"]
            if extent_code != "global"
            else (-180, -90, 180, 90)
        )
        if x0 > xmax or x1 < xmin or y0 < ymin or y1 > ymax:
            return negative
        if (not is_mask_layer) or (x1 - x0) == 1:
            mask_im = Image.open(
                os.path.join(
                    FNAMES.Extent_dir,
                    extents_dict[extent_code]["dir"],
                    extents_dict[extent_code]["code"] + ".png",
                )
            ).convert("L")
            (sizex, sizey) = mask_im.size
            pxx0 = int((x0 - xmin) / (xmax - xmin) * sizex)
            pxx1 = int((x1 - xmin) / (xmax - xmin) * sizex)
            pxy0 = int((ymax - y0) / (ymax - ymin) * sizey)
            pxy1 = int((ymax - y1) / (ymax - ymin) * sizey)
            if not return_mask:
                pxx0 = max(-1, pxx0)
                pxx1 = min(sizex, pxx1)
                pxy0 = max(-1, pxy0)
                pxy1 = min(sizey, pxy1)
            mask_im = mask_im.crop((pxx0, pxy0, pxx1, pxy1))
            if negative:
                mask_im = ImageOps.invert(mask_im)
            if not mask_im.getbbox():
                return False
            if not return_mask:
                return True
            if is_sharp_resize:
                return mask_im.resize(mask_size)
            else:
                return mask_im.resize(mask_size, Image.BICUBIC)
        else:
            # following code only visited when is_mask_layer is True
            # in which case it is passed as (lat,lon,mask_zl)
            # check if sea mask file exists
            (lat, lon, mask_zl) = is_mask_layer
            (m_tilx, m_tily) = GEO.wgs84_to_orthogrid(
                (y0 + y1) / 2, (x0 + x1) / 2, mask_zl
            )
            if os.path.isdir(
                os.path.join(FNAMES.mask_dir(lat, lon), "Combined_imagery")
            ):
                check_dir = os.path.join(
                    FNAMES.mask_dir(lat, lon), "Combined_imagery"
                )
            else:
                check_dir = FNAMES.mask_dir(lat, lon)
            if not os.path.isfile(
                os.path.join(check_dir, FNAMES.legacy_mask(m_tilx, m_tily))
            ):
                return False
            # build extent mask_im
            if extent_code != "global":
                mask_im = Image.open(
                    os.path.join(
                        FNAMES.Extent_dir,
                        extents_dict[extent_code]["dir"],
                        extents_dict[extent_code]["code"] + ".png",
                    )
                ).convert("L")
                (sizex, sizey) = mask_im.size
                pxx0 = int((x0 - xmin) / (xmax - xmin) * sizex)
                pxx1 = int((x1 - xmin) / (xmax - xmin) * sizex)
                pxy0 = int((ymax - y0) / (ymax - ymin) * sizey)
                pxy1 = int((ymax - y1) / (ymax - ymin) * sizey)
                mask_im = mask_im.crop((pxx0, pxy0, pxx1, pxy1))
                if negative:
                    mask_im = ImageOps.invert(mask_im)
                if not mask_im.getbbox():
                    return False
                if is_sharp_resize:
                    mask_im = mask_im.resize(mask_size)
                else:
                    mask_im = mask_im.resize(mask_size, Image.BICUBIC)
            else:
                mask_im = Image.new("L", mask_size, "white")
            # build sea mask_im2
            (ymax, xmin) = GEO.gtile_to_wgs84(m_tilx, m_tily, mask_zl)
            (ymin, xmax) = GEO.gtile_to_wgs84(m_tilx + 16, m_tily + 16, mask_zl)
            mask_im2 = Image.open(
                os.path.join(check_dir, FNAMES.legacy_mask(m_tilx, m_tily))
            ).convert("L")
            (sizex, sizey) = mask_im2.size
            pxx0 = int((x0 - xmin) / (xmax - xmin) * sizex)
            pxx1 = int((x1 - xmin) / (xmax - xmin) * sizex)
            pxy0 = int((ymax - y0) / (ymax - ymin) * sizey)
            pxy1 = int((ymax - y1) / (ymax - ymin) * sizey)
            mask_im2 = mask_im2.crop((pxx0, pxy0, pxx1, pxy1)).resize(
                mask_size, Image.BICUBIC
            )
            # invert it
            mask_array2 = 255 - numpy.array(mask_im2, dtype=numpy.uint8)
            # let full sea down (if you wish to...)
            # mask_array2[mask_array2==255]=0
            #  combine (multiply) both
            mask_array = numpy.array(mask_im, dtype=numpy.uint16)
            mask_array = (mask_array * mask_array2 / 255).astype(numpy.uint8)
            mask_im = Image.fromarray(mask_array).convert("L")
            if not mask_im.getbbox():
                return False
            if not return_mask:
                return True
            return mask_im
    except Exception as e:
        UI.vprint(1, "Could not test coverage of ", extent_code, " !!!")
        UI.vprint(2, e)
        return False


################################################################################

################################################################################
#
#  PART II : Methods to download and build textures
#
################################################################################

################################################################################
def http_request_to_image(
    width, height, url, request_headers, http_session, quality_state=None
):
    UI.vprint(
        3, "HTTP request issued :", url, "\nRequest headers :", request_headers
    )
    tentative_request = 0
    tentative_image = 0
    r = False
    observed_quality_failures = set()
    while True:
        if UI.is_cancel_requested():
            return (0, "Stopped")
        retry_delay = 0
        try:
            if request_headers:
                r = http_session.get(
                    url, timeout=http_timeout, headers=request_headers
                )
            else:
                r = http_session.get(url, timeout=http_timeout)
            status_code = str(r)
            # Bing white image with small camera or Arcgis no data yet =>
            # try to downsample to lower ZL
            if ("Content-Length" in r.headers) and int(
                r.headers["Content-Length"]
            ) <= 2521:
                if (r.headers["Content-Length"] == "1033") and (
                    "virtualearth" in url
                ):
                    UI.vprint(3, url, r.headers)
                    if quality_state is not None:
                        quality_state.mark("404")
                    return (0, "[404]")
                if (r.headers["Content-Length"] == "2521") and (
                    "arcgisonline" in url
                ):
                    UI.vprint(3, url, r.headers)
                    if quality_state is not None:
                        quality_state.mark("404")
                    return (0, "[404]")
            if ("[200]" in status_code) and (
                "image" in r.headers["Content-Type"]
            ):
                try:
                    small_image = Image.open(io.BytesIO(r.content))
                    if small_image.size == (width, height):
                        small_image.load()
                        return (1, small_image)
                    observed_quality_failures.add("unexpected_image_dimensions")
                    UI.vprint(
                        2,
                        "Server said 'OK', but the received image dimensions were",
                        small_image.size,
                        "instead of",
                        (width, height),
                    )
                except:
                    observed_quality_failures.add("corrupt_image")
                    UI.vprint(
                        2,
                        "Server said 'OK', but the received ",
                        "image was corrupted.",
                    )
                    UI.vprint(3, url, r.headers)
            elif "[404]" in status_code:
                UI.vprint(2, "Server said 'Not Found'")
                UI.vprint(3, url, r.headers)
                break
            elif "[200]" in status_code:
                observed_quality_failures.add("unexpected_content")
                UI.vprint(
                    2, "Server said 'OK' but sent us the wrong Content-Type."
                )
                UI.vprint(3, url, r.headers, r.content)
                break
            elif "[403]" in status_code:
                UI.vprint(2, "Server said 'Forbidden' ! (IP banned?)")
                UI.vprint(3, url, r.headers, r.content)
                break
            elif "[5" in status_code:
                UI.vprint(2, "Server said 'Internal Error'.", status_code)
                if not check_tms_response:
                    break
                retry_delay = 2
            else:
                UI.vprint(2, "Unmanaged Server answer:", status_code)
                UI.vprint(3, url, r.headers)
                break
            tentative_image += 1
            if tentative_image >= max_baddata_retries:
                break
        except requests.exceptions.RequestException as e:
            status_code = "Connection failure"
            UI.vprint(2, "Server could not be connected")
            UI.vprint(3, e)
            tentative_request += 1
            if not check_tms_response or tentative_request >= max_connect_retries:
                break
            http_session = requests.Session()
            retry_delay = 2
        if UI.is_cancel_requested():
            return (0, "Stopped")
        if retry_delay:
            time.sleep(retry_delay)
    if quality_state is not None:
        for reason in sorted(observed_quality_failures):
            quality_state.mark(reason)
    return (0, status_code)


################################################################################

################################################################################
def get_wms_image(bbox, width, height, provider, http_session):
    request_headers = None
    if has_URL and provider["code"] in URL.custom_url_list:
        (url, request_headers) = URL.custom_wms_request(
            bbox, width, height, provider
        )
    else:
        (minx, maxy, maxx, miny) = bbox
        if provider["wms_version"].split(".")[1] == "3":
            bbox_string = (
                str(miny) + "," + str(minx) + "," + str(maxy) + "," + str(maxx)
            )
            _RS = "CRS"
        else:
            bbox_string = (
                str(minx) + "," + str(miny) + "," + str(maxx) + "," + str(maxy)
            )
            _RS = "SRS"
        url = (
            provider["url_prefix"]
            + "SERVICE=WMS&VERSION="
            + provider["wms_version"]
            + "&FORMAT=image/"
            + provider["image_type"]
            + "&REQUEST=GetMap&LAYERS="
            + provider["layers"]
            + "&STYLES=&"
            + _RS
            + "=EPSG:"
            + str(provider["epsg_code"])
            + "&WIDTH="
            + str(width)
            + "&HEIGHT="
            + str(height)
            + "&BBOX="
            + bbox_string
        )
    if not request_headers:
        if "fake_headers" in provider:
            request_headers = provider["fake_headers"]
        else:
            request_headers = request_headers_generic
    (success, data) = http_request_to_image(
        width, height, url, request_headers, http_session
    )
    if success:
        return (1, data)
    else:
        return (0, Image.new("RGB", (width, height), "white"))


################################################################################

################################################################################
def get_wmts_image(
    tilematrix, til_x, til_y, provider, http_session, quality_state=None
):
    til_x_orig, til_y_orig = til_x, til_y
    down_sample = 0
    while True:
        request_headers = None
        if has_URL and provider["code"] in URL.custom_url_list:
            (url, request_headers) = URL.custom_tms_request(
                tilematrix, til_x, til_y, provider
            )
        elif provider["request_type"] == "tms":  # TMS
            url = provider["url_template"].replace("{zoom}", str(tilematrix))
            url = url.replace("{x}", str(til_x))
            url = url.replace("{y}", str(til_y))
            url = url.replace("{|y|}", str(abs(til_y) - 1))
            url = url.replace("{-y}", str(2 ** tilematrix - 1 - til_y))
            url = url.replace(
                "{quadkey}", GEO.gtile_to_quadkey(til_x, til_y, tilematrix)
            )
            url = url.replace(
                "{xcenter}",
                str(
                    (til_x + 0.5)
                    * provider["resolutions"][tilematrix]
                    * provider["tile_size"]
                    + provider["top_left_corner"][tilematrix][0]
                ),
            )
            url = url.replace(
                "{ycenter}",
                str(
                    -1
                    * (til_y + 0.5)
                    * provider["resolutions"][tilematrix]
                    * provider["tile_size"]
                    + provider["top_left_corner"][tilematrix][1]
                ),
            )
            url = url.replace(
                "{size}",
                str(
                    int(
                        provider["resolutions"][tilematrix]
                        * provider["tile_size"]
                    )
                ),
            )
            if "{switch:" in url:
                (url_0, tmp) = url.split("{switch:")
                (tmp, url_2) = tmp.split("}")
                server_list = tmp.split(",")
                url_1 = random.choice(server_list).strip()
                url = url_0 + url_1 + url_2
        elif provider["request_type"] == "wmts":  # WMTS
            url = (
                provider["url_prefix"]
                + "&SERVICE=WMTS&VERSION=1.0.0&REQUEST=GetTile&LAYER="
                + provider["layers"]
                + "&STYLE=&FORMAT=image/"
                + provider["image_type"]
                + "&TILEMATRIXSET="
                + provider["tilematrixset"]["identifier"]
                + "&TILEMATRIX="
                + provider["tilematrixset"]["tilematrices"][tilematrix][
                    "identifier"
                ]
                + "&TILEROW="
                + str(til_y)
                + "&TILECOL="
                + str(til_x)
            )
        elif provider["request_type"] == "local_tms":  # LOCAL TMS
            # ! Too much specific, needs to be changed by a
            # x,y-> file_name lambda fct
            url_local = provider["url_template"].replace(
                "{x}", str(5 * til_x).zfill(4)
            )
            url_local = url_local.replace("{y}", str(-5 * til_y).zfill(4))
            if os.path.isfile(url_local):
                return (1, Image.open(url_local))
            else:
                UI.vprint(
                    2,
                    "! File ",
                    url_local,
                    "absent, using white texture instead !",
                )
                return (
                    0,
                    Image.new(
                        "RGB",
                        (provider["tile_size"], provider["tile_size"]),
                        "white",
                    ),
                )
        if not request_headers:
            if "fake_headers" in provider:
                request_headers = provider["fake_headers"]
            else:
                request_headers = request_headers_generic
        width = height = provider["tile_size"]
        if quality_state is None:
            (success, data) = http_request_to_image(
                width, height, url, request_headers, http_session
            )
        else:
            (success, data) = http_request_to_image(
                width, height, url, request_headers, http_session, quality_state
            )
        if success and not down_sample:
            return (success, data)
        elif success and down_sample:
            if quality_state is not None:
                quality_state.mark_lower_zoom()
            x0 = (
                (til_x_orig - 2 ** down_sample * til_x)
                * width
                // (2 ** down_sample)
            )
            y0 = (
                (til_y_orig - 2 ** down_sample * til_y)
                * height
                // (2 ** down_sample)
            )
            x1 = x0 + width // (2 ** down_sample)
            y1 = y0 + height // (2 ** down_sample)
            return (
                success,
                data.crop((x0, y0, x1, y1)).resize(
                    (width, height), Image.BICUBIC
                ),
            )
        elif "[404]" in data:
            if quality_state is not None:
                quality_state.mark("404")
            if ("grid_type" not in provider) or (
                provider["grid_type"] != "webmercator"
            ):
                return (0, Image.new("RGB", (width, height), "white"))
            til_x = til_x // 2
            til_y = til_y // 2
            tilematrix -= 1
            down_sample += 1
            if down_sample >= 6:
                return (0, Image.new("RGB", (width, height), "white"))
        else:
            if quality_state is not None:
                if "[200]" in str(data):
                    quality_state.mark("corrupt_or_unexpected_content")
                else:
                    quality_state.mark("request_failure")
            return (0, Image.new("RGB", (width, height), "white"))


################################################################################

################################################################################
def get_and_paste_wms_part(
    bbox, width, height, provider, big_image, x0, y0, http_session
):
    (success, small_image) = get_wms_image(
        bbox, width, height, provider, http_session
    )
    big_image.paste(small_image, (x0, y0))
    return success


################################################################################

################################################################################
def get_and_paste_wmts_part(
    tilematrix,
    til_x,
    til_y,
    provider,
    big_image,
    x0,
    y0,
    http_session,
    subt_size=None,
    quality_state=None,
):
    if quality_state is None:
        (success, small_image) = get_wmts_image(
            tilematrix, til_x, til_y, provider, http_session
        )
    else:
        (success, small_image) = get_wmts_image(
            tilematrix, til_x, til_y, provider, http_session, quality_state
        )
    if not subt_size:
        big_image.paste(small_image, (x0, y0))
    else:
        big_image.paste(small_image.resize(subt_size, Image.BICUBIC), (x0, y0))
    return success


################################################################################

################################################################################
def build_texture_from_tilbox(
    tilbox, zoomlevel, provider, progress=None, quality_state=None
):
    # less general than the next build_texture_from_bbox_and_size but
    # probably slightly quicker
    (til_x_min, til_y_min, til_x_max, til_y_max) = tilbox
    parts_x = til_x_max - til_x_min
    parts_y = til_y_max - til_y_min
    width = height = provider["tile_size"]
    big_image = Image.new("RGB", (width * parts_x, height * parts_y))
    # we set-up the queue of downloads
    http_session = requests.Session()
    download_queue = queue.Queue()
    for monty in range(0, parts_y):
        for montx in range(0, parts_x):
            x0 = montx * width
            y0 = monty * height
            fargs = (
                zoomlevel,
                til_x_min + montx,
                til_y_min + monty,
                provider,
                big_image,
                x0,
                y0,
                http_session,
            )
            if quality_state is not None:
                fargs += (None, quality_state)
            download_queue.put(fargs)
    # then the number of workers
    if "max_threads" in provider:
        max_threads = int(provider["max_threads"])
    else:
        max_threads = 16
    # and finally activate them
    success = parallel_execute(
        get_and_paste_wmts_part, download_queue, max_threads, progress
    )
    # once out big_image has been filled and we return it
    return (success, big_image)


################################################################################

################################################################################
def build_texture_from_bbox_and_size(t_bbox, t_epsg, t_size, provider):
    # warp will be needed for projections not parallel to 3857 or too large
    # image_size if warp is not needed, crop could still be needed if the grids
    # do not match.
    warp_needed = crop_needed = False
    (ulx, uly, lrx, lry) = t_bbox
    (t_sizex, t_sizey) = t_size
    if int(provider["epsg_code"]) == int(t_epsg):
        s_ulx, s_uly, s_lrx, s_lry = ulx, uly, lrx, lry
    else:
        inv_proj = GEO.transformer(t_epsg, provider["epsg_code"])
        inv_proj_4326 = GEO.transformer(t_epsg, "4326")
        (s_ulx, s_uly) = inv_proj.transform(ulx, uly)
        (s_urx, s_ury) = inv_proj.transform(lrx, uly)
        (s_llx, s_lly) = inv_proj.transform(ulx, lry)
        (s_lrx, s_lry) = inv_proj.transform(lrx, lry)
        (g_ulx, g_uly) = inv_proj_4326.transform(ulx, uly)
        (g_lrx, g_lry) = inv_proj_4326.transform(lrx, lry)
        if (
            (s_ulx != s_llx)
            or (s_uly != s_ury)
            or (s_lrx != s_urx)
            or (s_lly != s_lry)
            or (g_uly - g_lry) > 0.08
        ):
            s_ulx = min(s_ulx, s_llx)
            s_uly = max(s_uly, s_ury)
            s_lrx = max(s_urx, s_lrx)
            s_lry = min(s_lly, s_lry)
            warp_needed = True
    x_range = s_lrx - s_ulx
    y_range = s_uly - s_lry
    if provider["request_type"] == "wms":
        wms_size = int(provider["wms_size"])
        parts_x = int(ceil(t_sizex / wms_size))
        width = wms_size
        parts_y = int(ceil(t_sizey / wms_size))
        height = wms_size
    elif provider["request_type"] in ("wmts", "tms", "local_tms"):
        asked_resol = max(x_range / t_sizex, y_range / t_sizey)
        wmts_tilematrix = numpy.argmax(
            provider["resolutions"] <= asked_resol * 1.1
        )
        # in s_epsg unit per pix !
        wmts_resol = provider["resolutions"][wmts_tilematrix]
        UI.vprint(3, "Asked resol:", asked_resol, "WMTS resol:", wmts_resol)
        width = height = provider["tile_size"]
        cell_size = wmts_resol * width
        [wmts_x0, wmts_y0] = provider["top_left_corner"][wmts_tilematrix]
        til_x_min = int((s_ulx - wmts_x0) // cell_size)
        til_x_max = int((s_lrx - wmts_x0) // cell_size)
        til_y_min = int((wmts_y0 - s_uly) // cell_size)
        til_y_max = int((wmts_y0 - s_lry) // cell_size)
        parts_x = til_x_max - til_x_min + 1
        parts_y = til_y_max - til_y_min + 1
        s_box_ulx = wmts_x0 + cell_size * til_x_min
        s_box_uly = wmts_y0 - cell_size * til_y_min
        s_box_lrx = wmts_x0 + cell_size * (til_x_max + 1)
        s_box_lry = wmts_y0 - cell_size * (til_y_max + 1)
        if (
            (s_box_ulx != s_ulx)
            or (s_box_uly != s_uly)
            or (s_box_lrx != s_lrx)
            or (s_box_lry != s_lry)
        ):
            crop_x0 = int(round((s_ulx - s_box_ulx) / wmts_resol))
            crop_y0 = int(round((s_box_uly - s_uly) / wmts_resol))
            crop_x1 = int(round((s_lrx - s_box_ulx) / wmts_resol))
            crop_y1 = int(round((s_box_uly - s_lry) / wmts_resol))
            s_ulx = s_box_ulx
            s_uly = s_box_uly
            s_lrx = s_box_lrx
            s_lry = s_box_lry
            crop_needed = True
        downscale = (
            int(
                min(log(width * parts_x / t_sizex), log(height / t_sizey))
                / log(2)
            )
            - 1
        )
        if downscale >= 1:
            width /= 2 ** downscale
            height /= 2 ** downscale
            subt_size = (width, height)
        else:
            subt_size = None
    big_image = Image.new("RGB", (width * parts_x, height * parts_y))
    http_session = requests.Session()
    download_queue = queue.Queue()
    for monty in range(0, parts_y):
        for montx in range(0, parts_x):
            x0 = montx * width
            y0 = monty * height
            if provider["request_type"] == "wms":
                p_ulx = s_ulx + montx * x_range / parts_x
                p_uly = s_uly - monty * y_range / parts_y
                p_lrx = p_ulx + x_range / parts_x
                p_lry = p_uly - y_range / parts_y
                p_bbox = [p_ulx, p_uly, p_lrx, p_lry]
                fargs = [
                    p_bbox[:],
                    width,
                    height,
                    provider,
                    big_image,
                    x0,
                    y0,
                    http_session,
                ]
            elif provider["request_type"] in ["wmts", "tms", "local_tms"]:
                fargs = [
                    wmts_tilematrix,
                    til_x_min + montx,
                    til_y_min + monty,
                    provider,
                    big_image,
                    x0,
                    y0,
                    http_session,
                    subt_size,
                ]
            download_queue.put(fargs)
    # We execute the downloads and subimage pastes
    if "max_threads" in provider:
        max_threads = int(provider["max_threads"])
    else:
        max_threads = 16
    if provider["request_type"] == "wms":
        success = parallel_execute(
            get_and_paste_wms_part, download_queue, max_threads
        )
    elif provider["request_type"] in ["wmts", "tms", "local_tms"]:
        success = parallel_execute(
            get_and_paste_wmts_part, download_queue, max_threads
        )
    # We modify big_image if necessary
    if warp_needed:
        UI.vprint(3, "Warp needed")
        big_image = gdalwarp_alternative(
            (s_ulx, s_uly, s_lrx, s_lry),
            provider["epsg_code"],
            big_image,
            t_bbox,
            t_epsg,
            t_size,
        )
    elif crop_needed:
        UI.vprint(3, "Crop needed")
        big_image = big_image.crop((crop_x0, crop_y0, crop_x1, crop_y1))
    if big_image.size != t_size:
        UI.vprint(
            3,
            "Resize needed:"
            + str(t_size[0] / big_image.size[0])
            + " "
            + str(t_size[1] / big_image.size[1]),
        )
        big_image = big_image.resize(t_size, Image.BICUBIC)
    return (success, big_image)


################################################################################

################################################################################
def _save_image_atomically(image, file_path, **save_kwargs):
    """Save an image without exposing a partially written final file."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    fd, temporary_path = tempfile.mkstemp(
        prefix="." + os.path.basename(file_path) + ".",
        suffix=f".{os.getpid()}.{uuid.uuid4().hex}.tmp",
        dir=os.path.dirname(file_path),
    )
    os.close(fd)
    try:
        image.save(temporary_path, **save_kwargs)
        if not os.path.isfile(temporary_path) or os.path.getsize(temporary_path) == 0:
            raise OSError("image save produced an empty file")
        os.replace(temporary_path, file_path)
    finally:
        if os.path.exists(temporary_path):
            try:
                os.remove(temporary_path)
            except OSError:
                pass


def _fetch_orthophoto_image(
    til_x_left,
    til_y_top,
    zoomlevel,
    provider_code,
    super_resol_factor=1,
    quality_state=None,
):
    """Fetch one image without writing it to the imagery cache."""
    provider = providers_dict[provider_code]
    if ("super_resol_factor" in provider) and (super_resol_factor == 1):
        super_resol_factor = int(provider["super_resol_factor"])
    provider_limited = False
    if "max_zl" in provider:
        max_zl = int(provider["max_zl"])
        if zoomlevel > max_zl:
            provider_limited = True
            super_resol_factor = 2 ** (max_zl - zoomlevel)
    width = height = int(4096 * super_resol_factor)
    if "grid_type" in provider and provider["grid_type"] == "webmercator":
        tilbox = [til_x_left, til_y_top, til_x_left + 16, til_y_top + 16]
        tilbox_mod = [int(round(p * super_resol_factor)) for p in tilbox]
        zoom_shift = round(log(super_resol_factor) / log(2))
        (success, big_image) = build_texture_from_tilbox(
            tilbox_mod,
            zoomlevel + zoom_shift,
            provider,
            quality_state=quality_state,
        )
    else:
        [latmax, lonmin] = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
        [latmin, lonmax] = GEO.gtile_to_wgs84(
            til_x_left + 16, til_y_top + 16, zoomlevel
        )
        [xmin, ymax] = GEO.geo_to_webm(lonmin, latmax)
        [xmax, ymin] = GEO.geo_to_webm(lonmax, latmin)
        (success, big_image) = build_texture_from_bbox_and_size(
            [xmin, ymax, xmax, ymin], "3857", (width, height), provider
        )
    if UI.is_cancel_requested() or not success:
        return (0, None, provider_limited)
    if getattr(big_image, "size", None) != (width, height):
        if quality_state is not None:
            quality_state.mark("unexpected_image_dimensions")
        return (0, None, provider_limited)
    if super_resol_factor != 1:
        big_image = big_image.resize((4096, 4096), Image.BICUBIC)
    return (1, big_image, provider_limited)


def _parent_crop_box(til_x_left, til_y_top, zoomlevel, parent_zl, source_size=4096):
    """Return a bounded crop from a 4096px parent texture."""
    diff = int(zoomlevel) - int(parent_zl)
    if diff <= 0:
        return None
    factor = 2 ** diff
    parent_x = int(til_x_left) // factor
    parent_y = int(til_y_top) // factor
    parent_x_left = (parent_x // 16) * 16
    parent_y_top = (parent_y // 16) * 16
    crop_size = int(source_size) // factor
    offset_x = (parent_x - parent_x_left) * 256
    offset_y = (parent_y - parent_y_top) * 256
    if crop_size <= 0 or offset_x < 0 or offset_y < 0:
        return None
    if offset_x + crop_size > source_size or offset_y + crop_size > source_size:
        return None
    return (
        parent_x_left,
        parent_y_top,
        offset_x,
        offset_y,
        crop_size,
    )


def _parent_file_dir(file_dir, provider_code, parent_zl):
    return os.path.join(
        os.path.dirname(os.path.normpath(file_dir)),
        provider_code + "_" + str(parent_zl),
    )


def _valid_parent_cache_path(
    parent_file_dir, til_x_left, til_y_top, parent_zl, provider_code
):
    for cache_path in CACHE.cache_paths(
        parent_file_dir,
        til_x_left,
        til_y_top,
        parent_zl,
        provider_code,
    ):
        if not CACHE.image_file_is_valid(cache_path):
            continue
        try:
            with Image.open(cache_path) as parent_image:
                if parent_image.format in ("JPEG", "WEBP") and parent_image.size == (4096, 4096):
                    return cache_path
        except Exception:
            continue
    return None


def _load_or_download_parent_image(
    file_dir,
    til_x_left,
    til_y_top,
    parent_zl,
    provider_code,
    parent_download_cache=None,
):
    provider = providers_dict[provider_code]
    cache_key = (
        file_dir,
        int(til_x_left),
        int(til_y_top),
        int(parent_zl),
        provider_code,
    )
    if parent_download_cache is not None and cache_key in parent_download_cache:
        return parent_download_cache[cache_key]
    parent_file_dir = _parent_file_dir(file_dir, provider_code, parent_zl)
    parent_cache_path = _valid_parent_cache_path(
        parent_file_dir,
        til_x_left,
        til_y_top,
        parent_zl,
        provider_code,
    )
    if parent_cache_path:
        if parent_download_cache is not None:
            parent_download_cache[cache_key] = parent_cache_path
        return parent_cache_path

    parent_cache_path = CACHE.preferred_cache_path(
        parent_file_dir,
        til_x_left,
        til_y_top,
        parent_zl,
        provider_code,
        validate_imagery_cache_settings()[0],
    )
    UI.vprint(
        1,
        UI.ui_text(
            f"   Downloading parent ZL{parent_zl} orthophoto: {os.path.basename(parent_cache_path)}",
            f"   親画像ZL{parent_zl}を取得中: {os.path.basename(parent_cache_path)}",
        ),
    )
    quality_state = _TextureFetchState()
    try:
        (success, parent_image, _provider_limited) = _fetch_orthophoto_image(
            til_x_left,
            til_y_top,
            parent_zl,
            provider_code,
            quality_state=quality_state,
        )
    except Exception as error:
        UI.vprint(
            1,
            UI.ui_text(
                f"   Parent image fetch failed: {error}",
                f"   親画像の取得に失敗: {error}",
            ),
        )
        if parent_download_cache is not None:
            parent_download_cache[cache_key] = None
        return None
    if (
        not success
        or quality_state.degraded
        or getattr(parent_image, "size", None) != (4096, 4096)
    ):
        if parent_download_cache is not None:
            parent_download_cache[cache_key] = None
        return None
    try:
        os.makedirs(parent_file_dir, exist_ok=True)
        save_imagery_cache_image(parent_image, parent_cache_path)
    except Exception as error:
        UI.vprint(
            1,
            UI.ui_text(
                f"   Parent image save failed: {error}",
                f"   親画像の保存に失敗: {error}",
            ),
        )
        if parent_download_cache is not None:
            parent_download_cache[cache_key] = None
        return None
    parent_cache_path = _valid_parent_cache_path(
        parent_file_dir,
        til_x_left,
        til_y_top,
        parent_zl,
        provider_code,
    )
    if parent_download_cache is not None:
        parent_download_cache[cache_key] = parent_cache_path
    return parent_cache_path


def _rebuild_from_parent(
    file_dir,
    til_x_left,
    til_y_top,
    zoomlevel,
    provider_code,
    parent_download_cache=None,
):
    """Find the nearest usable parent and crop it to a 4096px child."""
    for parent_zl in range(int(zoomlevel) - 1, 15, -1):
        crop_box = _parent_crop_box(
            til_x_left, til_y_top, zoomlevel, parent_zl
        )
        if crop_box is None:
            continue
        (
            parent_x_left,
            parent_y_top,
            offset_x,
            offset_y,
            crop_size,
        ) = crop_box
        parent_cache_path = _load_or_download_parent_image(
            file_dir,
            parent_x_left,
            parent_y_top,
            parent_zl,
            provider_code,
            parent_download_cache=parent_download_cache,
        )
        if not parent_cache_path:
            continue
        try:
            with Image.open(parent_cache_path) as parent_image:
                if parent_image.size != (4096, 4096):
                    continue
                cropped = parent_image.crop(
                    (
                        offset_x,
                        offset_y,
                        offset_x + crop_size,
                        offset_y + crop_size,
                    )
                )
                return (
                    1,
                    cropped.resize((4096, 4096), Image.BICUBIC),
                    parent_zl,
                    parent_cache_path,
                )
        except Exception:
            continue
    return (0, None, None, None)


def download_jpeg_ortho(
    file_dir,
    file_name,
    til_x_left,
    til_y_top,
    zoomlevel,
    provider_code,
    super_resol_factor=1,
):
    quality_state = _TextureFetchState()
    try:
        (success, big_image, _provider_limited) = _fetch_orthophoto_image(
            til_x_left,
            til_y_top,
            zoomlevel,
            provider_code,
            super_resol_factor=super_resol_factor,
            quality_state=quality_state,
        )
    except Exception as error:
        quality_state.mark("direct_fetch_error")
        UI.vprint(
            1,
            UI.ui_text(
                f"   Direct orthophoto fetch failed: {error}",
                f"   直接オルソ画像取得に失敗: {error}",
            ),
        )
        success, big_image = 0, None
    if UI.is_cancel_requested():
        return 0

    file_path = os.path.join(file_dir, file_name)
    if not success or quality_state.degraded:
        reasons = ", ".join(quality_state.reasons) or "direct_fetch_failed"
        if zoomlevel > 16:
            UI.vprint(
                1,
                UI.ui_text(
                    f"   [Quality Check] {file_name} direct fetch degraded ({reasons}); searching parent ZL{zoomlevel - 1}..ZL16.",
                    f"   [品質確認] {file_name} の直接取得が劣化状態（{reasons}）のため、親画像ZL{zoomlevel - 1}..ZL16を探索します。",
                ),
            )
            (
                rebuilt,
                parent_image,
                parent_zl,
                parent_cache_path,
            ) = _rebuild_from_parent(
                file_dir,
                til_x_left,
                til_y_top,
                zoomlevel,
                provider_code,
            )
            if rebuilt:
                try:
                    os.makedirs(file_dir, exist_ok=True)
                    save_imagery_cache_image(parent_image, file_path, jpeg_quality=90)
                    UI.vprint(
                        1,
                        UI.ui_text(
                            f"   [Quality Check] Rebuilt {file_name} from {os.path.basename(parent_cache_path)}.",
                            f"   [品質確認] {file_name} を {os.path.basename(parent_cache_path)} から再構成しました。",
                        ),
                    )
                    return 1
                except Exception as error:
                    UI.vprint(
                        1,
                        UI.ui_text(
                            f"   [Quality Check] Parent fallback save failed: {error}",
                            f"   [品質確認] 親フォールバック画像の保存に失敗: {error}",
                        ),
                    )
            UI.lvprint(
                0,
                UI.ui_text(
                    f"ERROR: Part of image {file_name} could not be obtained; all parent fallbacks failed.",
                    f"エラー: 画像 {file_name} を取得できず、すべての親フォールバックにも失敗しました。",
                ),
            )
        else:
            UI.lvprint(
                0,
                UI.ui_text(
                    f"ERROR: Part of image {file_name} could not be obtained.",
                    f"エラー: 画像 {file_name} を取得できませんでした。",
                ),
            )
        return 0

    try:
        os.makedirs(file_dir, exist_ok=True)
        save_imagery_cache_image(big_image, file_path)
    except Exception as error:
        UI.lvprint(
            0,
            UI.ui_text(
                f"OS Error: could not save orthophoto on disk: {error}",
                f"OSエラー: オルソ画像をディスクへ保存できません: {error}",
            ),
        )
        return 0
    return 1


################################################################################

################################################################################
def _jpeg_file_is_ready(jpeg_path):
    """Backward-compatible name; validation now accepts JPEG and WebP."""
    return CACHE.image_file_is_ready(jpeg_path)


################################################################################

################################################################################
def build_jpeg_ortho(
    tile, til_x_left, til_y_top, zoomlevel, provider_code, out_file_name=""
):
    texture_attributes = (til_x_left, til_y_top, zoomlevel, provider_code)
    if provider_code in local_combined_providers_dict:
        data_found = False
        for rlayer in local_combined_providers_dict[provider_code]:
            (y0, x0) = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
            (y1, x1) = GEO.gtile_to_wgs84(
                til_x_left + 16, til_y_top + 16, zoomlevel
            )
            is_mask_layer = (
                (tile.lat, tile.lon, tile.mask_zl)
                if rlayer["priority"] == "mask"
                else False
            )
            accept_layer = len(
                local_combined_providers_dict[provider_code]
            ) == 1 or has_data(
                (x0, y0, x1, y1), rlayer["extent_code"], is_mask_layer
            )
            if accept_layer:
                data_found = True
                true_til_x_left = til_x_left
                true_til_y_top = til_y_top
                true_zl = zoomlevel
                if "max_zl" in providers_dict[rlayer["layer_code"]]:
                    max_zl = int(providers_dict[rlayer["layer_code"]]["max_zl"])
                    if max_zl < zoomlevel:
                        (latmed, lonmed) = GEO.gtile_to_wgs84(
                            til_x_left + 8, til_y_top + 8, zoomlevel
                        )
                        (
                            true_til_x_left,
                            true_til_y_top,
                        ) = GEO.wgs84_to_orthogrid(latmed, lonmed, max_zl)
                        true_zl = max_zl
                true_texture_attributes = (
                    true_til_x_left,
                    true_til_y_top,
                    true_zl,
                    rlayer["layer_code"],
                )
                true_file_name = FNAMES.jpeg_file_name_from_attributes(
                    true_til_x_left,
                    true_til_y_top,
                    true_zl,
                    rlayer["layer_code"],
                )
                true_file_dir = FNAMES.jpeg_file_dir_from_attributes(
                    tile.lat,
                    tile.lon,
                    true_zl,
                    providers_dict[rlayer["layer_code"]],
                )
                true_cache_path = CACHE.find_cache_path(
                    true_file_dir,
                    true_til_x_left,
                    true_til_y_top,
                    true_zl,
                    rlayer["layer_code"],
                )
                if not true_cache_path:
                    true_cache_path = CACHE.preferred_cache_path(
                        true_file_dir,
                        true_til_x_left,
                        true_til_y_top,
                        true_zl,
                        rlayer["layer_code"],
                        validate_imagery_cache_settings()[0],
                    )
                    UI.vprint(
                        1,
                        "   Downloading missing orthophoto "
                        + os.path.basename(true_cache_path)
                        + " (for combining in "
                        + provider_code
                        + ")",
                    )
                    if not download_jpeg_ortho(
                        true_file_dir,
                        os.path.basename(true_cache_path),
                        *true_texture_attributes,
                    ):
                        return 0
                else:
                    UI.vprint(
                        2,
                        "   The orthophoto "
                        + os.path.basename(true_cache_path)
                        + " (for combining in "
                        + provider_code
                        + ") "
                        + "is already present.",
                    )
        if not data_found:
            UI.lvprint(
                1,
                "     -> !!! Warning : No data found for building "
                + "the combined texture",
                FNAMES.dds_file_name_from_attributes(*texture_attributes),
                " !!!",
            )
            return 0
        if out_file_name:
            big_img = combine_textures(
                tile, til_x_left, til_y_top, zoomlevel, provider_code
            )
            big_img.convert("RGB").save(out_file_name)
        # In case one would like to save combined orthos as jpegs (this can be
        # useful to use different masks parameters for imagery masks layers and
        # actual masks.
        elif provider_code in providers_dict:
            file_dir = FNAMES.jpeg_file_dir_from_attributes(
                tile.lat, tile.lon, zoomlevel, providers_dict[provider_code]
            )
            big_img = combine_textures(
                tile, til_x_left, til_y_top, zoomlevel, provider_code
            )
            os.makedirs(file_dir, exist_ok=True)
            try:
                save_imagery_cache_image(
                    big_img,
                    CACHE.preferred_cache_path(
                        file_dir,
                        til_x_left,
                        til_y_top,
                        zoomlevel,
                        provider_code,
                        validate_imagery_cache_settings()[0],
                    ),
                )
            except Exception as e:
                UI.lvprint(
                    0,
                    "OS Error : could not save orthophoto on disk, "
                    + "received message :",
                    e,
                )
                return 0
    elif provider_code in providers_dict:
        file_dir = FNAMES.jpeg_file_dir_from_attributes(
            tile.lat, tile.lon, zoomlevel, providers_dict[provider_code]
        )
        cache_path = CACHE.find_cache_path(
            file_dir, til_x_left, til_y_top, zoomlevel, provider_code
        )
        if not cache_path:
            cache_path = CACHE.preferred_cache_path(
                file_dir,
                til_x_left,
                til_y_top,
                zoomlevel,
                provider_code,
                validate_imagery_cache_settings()[0],
            )
            UI.vprint(1, "   Downloading missing orthophoto " + os.path.basename(cache_path))
            if not download_jpeg_ortho(
                file_dir, os.path.basename(cache_path), *texture_attributes
            ):
                return 0
        else:
            UI.vprint(
                2, "   The orthophoto " + os.path.basename(cache_path) + " is already present."
            )
    else:
        (tlat, tlon) = GEO.gtile_to_wgs84(
            til_x_left + 8, til_y_top + 8, zoomlevel
        )
        UI.vprint(
            1,
            "   Unknown provider",
            provider_code,
            "or it has no data around",
            tlat,
            tlon,
            ".",
        )
        return 0
    return 1


################################################################################

################################################################################
# Not used in Ortho4XP itself but useful for testing combined color filters at
# low zl
################################################################################

################################################################################
def build_combined_ortho(
    tile, latp, lonp, zoomlevel, provider_code, mask_zl, filename="test.png"
):
    initialize_color_filters_dict()
    initialize_extents_dict()
    initialize_providers_dict()
    initialize_combined_providers_dict()
    (til_x_left, til_y_top) = GEO.wgs84_to_orthogrid(latp, lonp, zoomlevel)
    big_image = Image.new("RGBA", (4096, 4096))
    (y0, x0) = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
    (y1, x1) = GEO.gtile_to_wgs84(til_x_left + 16, til_y_top + 16, zoomlevel)
    mask_weight_below = numpy.zeros((4096, 4096), dtype=numpy.uint16)
    for rlayer in combined_providers_dict[provider_code][::-1]:
        layer = _prepare_combined_layer(
            tile,
            til_x_left,
            til_y_top,
            zoomlevel,
            rlayer,
            x0,
            y0,
            x1,
            y1,
            collect_mask=True,
            clean_mask=False,
        )
        if layer is None:
            continue
        true_im, mask = layer
        if rlayer["priority"] == "low":
            # low priority layers, do not increase mask_weight_below
            wasnt_zero = (mask_weight_below + mask) != 0
            mask[wasnt_zero] = (
                255 * mask[wasnt_zero] / (mask_weight_below + mask)[wasnt_zero]
            )
        elif rlayer["priority"] in ["high", "mask"]:
            mask_weight_below += mask
        elif rlayer["priority"] == "medium":
            not_zero = mask != 0
            mask_weight_below += mask
            mask[not_zero] = 255 * mask[not_zero] / mask_weight_below[not_zero]
            # undecided about the next two lines
            # was_zero=mask_weight_below==0
            # mask[was_zero]=255
        # we turn back the array mask into an image
        mask = Image.fromarray(mask.astype(numpy.uint8))
        big_image = Image.composite(true_im, big_image, mask)
    UI.vprint(2, "Finished imprinting", til_x_left, til_y_top)
    big_image.save(filename)


################################################################################

################################################################################
def build_geotiffs(tile, texture_attributes_list):
    if UI.active_cancel_event is None:
        UI.red_flag = False
    timer = time.time()
    initialize_color_filters_dict()
    initialize_providers_dict()
    initialize_combined_providers_dict()
    done = 0
    todo = len(texture_attributes_list)
    for texture_attributes in texture_attributes_list:
        (til_x_left, til_y_top, zoomlevel, provider_code) = texture_attributes
        if not build_jpeg_ortho(
            tile, til_x_left, til_y_top, zoomlevel, provider_code
        ):
            UI.exit_message_and_bottom_line("ERROR: Could not download orthophoto.")
            return 0
        if not convert_texture(
            tile,
            til_x_left,
            til_y_top,
            zoomlevel,
            provider_code,
            type="tif",
        ):
            UI.exit_message_and_bottom_line("ERROR: Could not create GeoTIFF.")
            return 0
        done += 1
        UI.progress_bar(1, int(100 * done / todo))
        if UI.is_cancel_requested():
            UI.exit_message_and_bottom_line()
            return 0
    UI.timings_and_bottom_line(timer)
    return 1


################################################################################

################################################################################
def build_texture_region(
    dest_dir, latmin, latmax, lonmin, lonmax, zoomlevel, provider_code
):
    [til_xmin, til_ymin] = GEO.wgs84_to_orthogrid(latmax, lonmin, zoomlevel)
    [til_xmax, til_ymax] = GEO.wgs84_to_orthogrid(latmin, lonmax, zoomlevel)
    nbr_to_do = ((til_ymax - til_ymin) / 16 + 1) * (
        (til_xmax - til_xmin) / 16 + 1
    )
    print("Number of tiles to download at most : ", nbr_to_do)
    for til_y_top in range(til_ymin, til_ymax + 1, 16):
        for til_x_left in range(til_xmin, til_xmax + 1, 16):
            (y0, x0) = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
            (y1, x1) = GEO.gtile_to_wgs84(
                til_x_left + 16, til_y_top + 16, zoomlevel
            )
            bbox_4326 = (x0, y0, x1, y1)
            if has_data(
                bbox_4326,
                providers_dict[provider_code]["extent"],
                return_mask=False,
                mask_size=(4096, 4096),
            ):
                existing_cache = CACHE.find_cache_path(
                    dest_dir, til_x_left, til_y_top, zoomlevel, provider_code
                )
                if existing_cache:
                    print("recycling one")
                    nbr_to_do -= 1
                    continue
                print("building one")
                file_name = os.path.basename(
                    CACHE.preferred_cache_path(
                        dest_dir,
                        til_x_left,
                        til_y_top,
                        zoomlevel,
                        provider_code,
                        validate_imagery_cache_settings()[0],
                    )
                )
                download_jpeg_ortho(
                    dest_dir,
                    file_name,
                    til_x_left,
                    til_y_top,
                    zoomlevel,
                    provider_code,
                    super_resol_factor=1,
                )
            else:
                print("skipping one")
            nbr_to_do -= 1
            print(nbr_to_do)
    return


################################################################################

################################################################################
def build_provider_texture(dest_dir, provider_code, zoomlevel):
    (lonmin, latmin, lonmax, latmax) = extents_dict[
        providers_dict[provider_code]["extent"]
    ]["mask_bounds"]
    build_texture_region(
        dest_dir, latmin, latmax, lonmin, lonmax, zoomlevel, provider_code
    )
    return


################################################################################

################################################################################
def create_tile_preview(lat, lon, zoomlevel, provider_code):
    if UI.active_cancel_event is None:
        UI.red_flag = False
    os.makedirs(FNAMES.Preview_dir, exist_ok=True)
    filepreview = FNAMES.preview(lat, lon, zoomlevel, provider_code)
    if not os.path.isfile(filepreview):
        provider = providers_dict.get(provider_code)
        if provider is None:
            UI.vprint(
                0,
                UI.ui_text(
                    f"Cannot preview provider {provider_code}. Select a single imagery provider for the map.",
                    f"プロバイダー {provider_code} はプレビューできません。地図には単一の画像プロバイダーを選択してください。",
                ),
            )
            return 0
        (til_x_min, til_y_min) = GEO.wgs84_to_gtile(lat + 1, lon, zoomlevel)
        (til_x_max, til_y_max) = GEO.wgs84_to_gtile(lat, lon + 1, zoomlevel)
        width = (til_x_max + 1 - til_x_min) * 256
        height = (til_y_max + 1 - til_y_min) * 256
        if "grid_type" in provider and provider["grid_type"] == "webmercator":
            tilbox = (til_x_min, til_y_min, til_x_max + 1, til_y_max + 1)
            dico_progress = {"done": 0, "bar": 1}
            (success, big_image) = build_texture_from_tilbox(
                tilbox, zoomlevel, provider, progress=dico_progress
            )
        # if not we are in the world of epsg:3857 bboxes
        else:
            (latmax, lonmin) = GEO.gtile_to_wgs84(
                til_x_min, til_y_min, zoomlevel
            )
            (latmin, lonmax) = GEO.gtile_to_wgs84(
                til_x_max + 1, til_y_max + 1, zoomlevel
            )
            (xmin, ymax) = GEO.geo_to_webm(lonmin, latmax)
            (xmax, ymin) = GEO.geo_to_webm(lonmax, latmin)
            (success, big_image) = build_texture_from_bbox_and_size(
                (xmin, ymax, xmax, ymin), "3857", (width, height), provider
            )
        if success:
            # Publish atomically so an interrupted save is never reused as a
            # cached preview. A failed download keeps no partial preview.
            temporary_preview = filepreview + ".{}.tmp".format(uuid.uuid4().hex)
            try:
                big_image.save(temporary_preview, format="JPEG")
                os.replace(temporary_preview, filepreview)
            finally:
                if os.path.exists(temporary_preview):
                    os.remove(temporary_preview)
            return 1
        return 0
    return 1


################################################################################

################################################################################
#
#  PART II : Methods to transform textures (warp, color transform, combine)
#
################################################################################

################################################################################
def gdalwarp_alternative(s_bbox, s_epsg, s_im, t_bbox, t_epsg, t_size):
    [s_ulx, s_uly, s_lrx, s_lry] = s_bbox
    [t_ulx, t_uly, t_lrx, t_lry] = t_bbox
    (s_w, s_h) = s_im.size
    (t_w, t_h) = t_size
    t_quad = (0, 0, t_w, t_h)
    meshes = []

    def cut_quad_into_grid(quad, steps):
        w = quad[2] - quad[0]
        h = quad[3] - quad[1]
        x_step = w / float(steps)
        y_step = h / float(steps)
        y = quad[1]
        for k in range(steps):
            x = quad[0]
            for l in range(steps):
                yield (int(x), int(y), int(x + x_step), int(y + y_step))
                x += x_step
            y += y_step

    inv_proj = GEO.transformer(t_epsg, s_epsg)
    
    for quad in cut_quad_into_grid(t_quad, 8):
        s_quad = []
        for (t_pixx, t_pixy) in [
            (quad[0], quad[1]),
            (quad[0], quad[3]),
            (quad[2], quad[3]),
            (quad[2], quad[1]),
        ]:
            t_x = t_ulx + t_pixx / t_w * (t_lrx - t_ulx)
            t_y = t_uly - t_pixy / t_h * (t_uly - t_lry)
            (s_x, s_y) = inv_proj.transform(t_x, t_y)
            s_pixx = int(round((s_x - s_ulx) / (s_lrx - s_ulx) * s_w))
            s_pixy = int(round((s_uly - s_y) / (s_uly - s_lry) * s_h))
            s_quad.extend((s_pixx, s_pixy))
        meshes.append((quad, s_quad))
    return s_im.transform(t_size, Image.MESH, meshes, Image.BICUBIC)


################################################################################

################################################################################
def color_transform(im, color_code):
    try:
        effective_config = getattr(UI, "active_effective_config", {})
        use_gpu = effective_config.get(
            "use_gpu_for_color_filters",
            getattr(UI, "use_gpu_for_color_filters", False),
        )
        if use_gpu:
            import cv2
            img_array = numpy.array(im)
            has_alpha = False
            alpha_channel = None
            if img_array.ndim == 3 and img_array.shape[2] == 4:
                has_alpha = True
                alpha_channel = img_array[:, :, 3]
                img_array = img_array[:, :, :3]
                
            gpu_img = cv2.UMat(img_array)
            for color_filter in color_filters_dict[color_code]:
                if color_filter[0] == "brightness-contrast":
                    (brightness, contrast) = color_filter[1:3]
                    lut = numpy.arange(256, dtype=numpy.float32)
                    if brightness >= 0:
                        lut = 128 + tan(pi / 4 * (1 + contrast / 128)) * (brightness + (255 - brightness) / 255 * lut - 128)
                    else:
                        lut = 128 + tan(pi / 4 * (1 + contrast / 128)) * ((255 + brightness) / 255 * lut - 128)
                    lut = numpy.clip(lut, 0, 255).astype(numpy.uint8)
                    gpu_img = cv2.LUT(gpu_img, lut)
                    
                elif color_filter[0] == "saturation":
                    saturation = color_filter[1]
                    factor = 1 + saturation / 100
                    gray = cv2.cvtColor(gpu_img, cv2.COLOR_RGB2GRAY)
                    gray_rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
                    gpu_img = cv2.addWeighted(gpu_img, factor, gray_rgb, 1 - factor, 0)
                    
                elif color_filter[0] == "sharpness":
                    factor = color_filter[1]
                    blurred = cv2.blur(gpu_img, (3, 3))
                    gpu_img = cv2.addWeighted(gpu_img, factor, blurred, 1 - factor, 0)
                    
                elif color_filter[0] == "blur":
                    radius = color_filter[1]
                    gpu_img = cv2.GaussianBlur(gpu_img, (0, 0), sigmaX=radius, sigmaY=radius)
                    
                elif color_filter[0] == "levels":
                    lut_channels = []
                    for j in [0, 1, 2]:
                        in_min, gamma, in_max, out_min, out_max = color_filter[5 * j + 1 : 5 * j + 6]
                        lut = numpy.arange(256, dtype=numpy.float32)
                        lut = numpy.clip(lut, in_min, in_max)
                        lut = out_min + (out_max - out_min) * (((lut - in_min) / (in_max - in_min)) ** (1 / gamma))
                        lut_channels.append(numpy.clip(lut, 0, 255).astype(numpy.uint8))
                    lut_merged = numpy.stack(lut_channels, axis=-1)
                    gpu_img = cv2.LUT(gpu_img, lut_merged)
            
            result_array = gpu_img.get()
            if has_alpha:
                result_array = numpy.dstack((result_array, alpha_channel))
            return Image.fromarray(result_array, mode=im.mode)
    except Exception as e:
        UI.vprint(2, f"GPU color correction fallback due to error: {str(e)}")
        pass

    # CPU/PIL Fallback path
    try:
        for color_filter in color_filters_dict[color_code]:
            # both range from -127 to 127,
            # http://gimp.sourcearchive.com/documentation/2.6.1/\
            # gimpbrightnesscontrastconfig_8c-source.html
            if color_filter[0] == "brightness-contrast":
                (brightness, contrast) = color_filter[1:3]
                if brightness >= 0:
                    im = im.point(
                        lambda i: 128
                        + tan(pi / 4 * (1 + contrast / 128))
                        * (brightness + (255 - brightness) / 255 * i - 128)
                    )
                else:
                    im = im.point(
                        lambda i: 128
                        + tan(pi / 4 * (1 + contrast / 128))
                        * ((255 + brightness) / 255 * i - 128)
                    )
            elif color_filter[0] == "saturation":
                saturation = color_filter[1]
                im = ImageEnhance.Color(im).enhance(1 + saturation / 100)
            elif color_filter[0] == "sharpness":
                im = ImageEnhance.Sharpness(im).enhance(color_filter[1])
            elif color_filter[0] == "blur":
                im = im.filter(ImageFilter.GaussianBlur(color_filter[1]))
            # levels range between 0 and 255, gamma is neutral at 1
            # https://pippin.gimp.org/image-processing/chap_point.html
            elif color_filter[0] == "levels":
                bands = im.split()
                for j in [0, 1, 2]:
                    in_min, gamma, in_max, out_min, out_max = color_filter[
                        5 * j + 1 : 5 * j + 6
                    ]
                    bands[j].paste(
                        bands[j].point(
                            lambda i: out_min
                            + (out_max - out_min)
                            * (
                                (max(in_min, min(i, in_max)) - in_min)
                                / (in_max - in_min)
                            )
                            ** (1 / gamma)
                        )
                    )
                im = Image.merge(im.mode, bands)
        return im
    except:
        return im


################################################################################

################################################################################
def gpu_batch_color_filter_supported(color_code):
    """Return whether ASHelper batch arguments represent this filter completely."""
    supported_filters = {"brightness-contrast", "saturation"}
    filters = color_filters_dict.get(color_code)
    if filters is None:
        return False
    return all(
        color_filter and color_filter[0] in supported_filters
        for color_filter in filters
    )


def can_defer_gpu_batch(provider_code):
    """Return whether a direct provider can use the ASHelper batch path."""
    if provider_code not in providers_dict:
        return False
    if provider_code in local_combined_providers_dict:
        return False
    return gpu_batch_color_filter_supported(
        providers_dict[provider_code].get("color_filters", "none")
    )


def can_defer_gpu_batch_for_texture(
    tile, til_x_left, til_y_top, zoomlevel, provider_code
):
    """Keep WebP inputs on the normal path so they are decoded to PNG first."""
    if not can_defer_gpu_batch(provider_code):
        return False
    file_dir = FNAMES.jpeg_file_dir_from_attributes(
        tile.lat, tile.lon, zoomlevel, providers_dict[provider_code]
    )
    cache_path = CACHE.find_cache_path(
        file_dir, til_x_left, til_y_top, zoomlevel, provider_code
    )
    return not (cache_path and cache_path.lower().endswith(".webp"))


################################################################################

################################################################################
def combine_textures(tile, til_x_left, til_y_top, zoomlevel, provider_code):
    big_image = Image.new("RGBA", (4096, 4096))
    (y0, x0) = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
    (y1, x1) = GEO.gtile_to_wgs84(til_x_left + 16, til_y_top + 16, zoomlevel)
    mask_weight_below = numpy.zeros((4096, 4096), dtype=numpy.uint16)
    # we do not need to bother with masks then
    if len(local_combined_providers_dict[provider_code]) == 1:
        rlayer = local_combined_providers_dict[provider_code][0]
        layer = _prepare_combined_layer(
            tile,
            til_x_left,
            til_y_top,
            zoomlevel,
            rlayer,
            x0,
            y0,
            x1,
            y1,
            collect_mask=False,
        )
        true_im, _ = layer
        UI.vprint(2, "Finished imprinting", til_x_left, til_y_top)
        return true_im
    # the real situation now where there are more than one layer with data
    for rlayer in local_combined_providers_dict[provider_code][::-1]:
        layer = _prepare_combined_layer(
            tile,
            til_x_left,
            til_y_top,
            zoomlevel,
            rlayer,
            x0,
            y0,
            x1,
            y1,
            collect_mask=True,
            clean_mask=False,
        )
        if layer is None:
            continue
        true_im, mask = layer
        # in case the smoothing of the extent mask was too strong we remove the
        # the mask (where it is nor 0 nor 255) the pixels for which the true_im
        # is all white or all black
        true_arr = numpy.asarray(true_im, dtype=numpy.uint16)
        true_sum = numpy.sum(true_arr, axis=2)
        mask_valid = (mask >= 1) * (mask <= 253)
        mask[(true_sum >= 735) * mask_valid] = 0
        mask[(true_sum <= 35) * mask_valid] = 0
        if rlayer["priority"] == "low":
            # low priority layers, do not increase mask_weight_below
            wasnt_zero = (mask_weight_below + mask) != 0
            mask[wasnt_zero] = (
                255 * mask[wasnt_zero] / (mask_weight_below + mask)[wasnt_zero]
            )
        elif rlayer["priority"] in ["high", "mask"]:
            mask_weight_below += mask
        elif rlayer["priority"] == "medium":
            not_zero = mask != 0
            mask_weight_below += mask
            mask[not_zero] = 255 * mask[not_zero] / mask_weight_below[not_zero]
            # undecided about the next two lines
            # was_zero=mask_weight_below==0
            # mask[was_zero]=255
        # we turn back the array mask into an image
        mask = Image.fromarray(mask.astype(numpy.uint8))
        big_image = Image.composite(true_im, big_image, mask)
    UI.vprint(2, "Finished imprinting", til_x_left, til_y_top)
    return big_image


def _prepare_combined_layer(
    tile,
    til_x_left,
    til_y_top,
    zoomlevel,
    rlayer,
    x0,
    y0,
    x1,
    y1,
    collect_mask=False,
    clean_mask=False,
):
    provider = providers_dict[rlayer["layer_code"]]
    if collect_mask:
        mask = has_data(
            (x0, y0, x1, y1),
            rlayer["extent_code"],
            return_mask=True,
            is_mask_layer=(tile.lat, tile.lon, tile.mask_zl)
            if rlayer["priority"] == "mask"
            else False,
        )
        if not mask:
            return None
        mask = numpy.asarray(mask, dtype=numpy.uint16)
    else:
        mask = None

    true_til_x_left = til_x_left
    true_til_y_top = til_y_top
    true_zl = zoomlevel
    crop = False
    if "max_zl" in provider:
        max_zl = int(provider["max_zl"])
        if max_zl < zoomlevel:
            (latmed, lonmed) = GEO.gtile_to_wgs84(
                til_x_left + 8, til_y_top + 8, zoomlevel
            )
            (true_til_x_left, true_til_y_top) = GEO.wgs84_to_orthogrid(
                latmed, lonmed, max_zl
            )
            true_zl = max_zl
            crop = True
            pixx0 = round(
                256 * (til_x_left * 2 ** (max_zl - zoomlevel) - true_til_x_left)
            )
            pixy0 = round(
                256 * (til_y_top * 2 ** (max_zl - zoomlevel) - true_til_y_top)
            )
            pixx1 = round(pixx0 + 2 ** (12 - zoomlevel + max_zl))
            pixy1 = round(pixy0 + 2 ** (12 - zoomlevel + max_zl))

    true_file_name = FNAMES.jpeg_file_name_from_attributes(
        true_til_x_left, true_til_y_top, true_zl, rlayer["layer_code"]
    )
    true_file_dir = FNAMES.jpeg_file_dir_from_attributes(
        tile.lat, tile.lon, true_zl, provider
    )
    true_file_path = CACHE.find_cache_path(
        true_file_dir,
        true_til_x_left,
        true_til_y_top,
        true_zl,
        rlayer["layer_code"],
    )
    if not true_file_path:
        raise FileNotFoundError(
            f"missing imagery cache for {rlayer['layer_code']} at {true_file_dir}"
        )
    UI.vprint(2, "Imprinting for provider", rlayer, til_x_left, til_y_top)
    with Image.open(true_file_path) as source_im:
        true_im = color_transform(source_im, rlayer["color_code"])
        if rlayer["priority"] == "mask" and tile.sea_texture_blur:
            UI.vprint(2, "Blur of a mask !")
            true_im = true_im.filter(
                ImageFilter.GaussianBlur(
                    tile.sea_texture_blur * 2 ** (true_zl - 17)
                )
            )
        if crop:
            true_im = true_im.crop((pixx0, pixy0, pixx1, pixy1)).resize(
                (4096, 4096), Image.BICUBIC
            )
        true_im = true_im.copy()

    if collect_mask and clean_mask:
        true_arr = numpy.asarray(true_im, dtype=numpy.uint16)
        true_sum = numpy.sum(true_arr, axis=2)
        mask_valid = (mask >= 1) * (mask <= 253)
        mask[(true_sum >= 735) * mask_valid] = 0
        mask[(true_sum <= 35) * mask_valid] = 0

    return true_im, mask


################################################################################

################################################################################
# Support for multiprocessing initialization
def init_worker(config_data):
    global use_magick, use_texture_converter, dds_convert_cmd, gdal_transl_cmd, gdalwarp_cmd, as_helper_cmd, upscale_backend, upscale_scope, fp8_model_path, imagery_cache_format, imagery_cache_quality
    global providers_dict, local_combined_providers_dict, color_filters_dict, extents_dict
    global is_worker_process
    
    # Restore globals from passed config
    use_magick = config_data['use_magick']
    use_texture_converter = config_data.get('use_texture_converter', False)
    dds_convert_cmd = config_data['dds_convert_cmd']
    gdal_transl_cmd = config_data['gdal_transl_cmd']
    gdalwarp_cmd = config_data['gdalwarp_cmd']
    as_helper_cmd = config_data.get('as_helper_cmd')
    providers_dict = config_data['providers_dict']
    local_combined_providers_dict = config_data['local_combined_providers_dict']
    color_filters_dict = config_data['color_filters_dict']
    extents_dict = config_data['extents_dict']
    UI.Ortho4XP_dir = config_data['Ortho4XP_dir']
    UI.verbosity = config_data['verbosity']
    UI.cleaning_level = config_data['cleaning_level']
    upscale_backend = normalize_upscale_backend(config_data.get('upscale_backend', 'none'))
    upscale_scope = normalize_upscale_scope(config_data.get('upscale_scope', 'all'))
    fp8_model_path = config_data.get('fp8_model_path', globals().get('fp8_model_path', ''))
    imagery_cache_format = config_data.get(
        'imagery_cache_format', globals().get('imagery_cache_format', 'jpg')
    )
    imagery_cache_quality = config_data.get(
        'imagery_cache_quality', globals().get('imagery_cache_quality', '')
    )
    UI.dds_converter = config_data.get('dds_converter', getattr(UI, 'dds_converter', 'nvcompress'))
    UI.dds_format = config_data.get('dds_format', getattr(UI, 'dds_format', 'BC3'))
    UI.upscale_scope = upscale_scope
    UI.use_gpu_acceleration = config_data.get('use_gpu_acceleration', getattr(UI, 'use_gpu_acceleration', True))
    UI.use_gpu_for_color_filters = config_data.get(
        'use_gpu_for_color_filters', getattr(UI, 'use_gpu_for_color_filters', False)
    )
    UI.defer_gpu_batch = config_data.get('defer_gpu_batch', False)
    UI.defer_fp8_batch = config_data.get('defer_fp8_batch', False)
    UI.preserve_batch_inputs = config_data.get('preserve_batch_inputs', False)
    is_worker_process = True


UPSCALE_BACKENDS = ("none", "ci_lanczos", "metalfx_spatial", "tensorops")
UPSCALE_BACKEND_ALIASES = {
    "lanczos": "ci_lanczos",
    "fp8_tensorops": "tensorops",
}


def normalize_upscale_backend(value):
    value = UPSCALE_BACKEND_ALIASES.get(value, value)
    if value in UPSCALE_BACKENDS:
        return value
    if value is True or str(value).lower() == "true":
        return "ci_lanczos"
    return "none"


def current_upscale_backend():
    backend = normalize_upscale_backend(globals().get("upscale_backend", "none"))
    # Keep direct callers that still set the pre-backend compatibility flag
    # working while all persisted configuration uses upscale_backend.
    if backend == "none" and getattr(UI, "use_lanczos_upscale", False):
        return "ci_lanczos"
    return backend


def upscale_output_path(input_path, backend):
    suffix = {
        "ci_lanczos": "_ci_lanczos_upscaled.png",
        "metalfx_spatial": "_metalfx_spatial_upscaled.png",
        "tensorops": "_tensorops_upscaled.png",
    }.get(backend)
    if suffix is None:
        return None
    return os.path.join(
        UI.Ortho4XP_dir,
        "tmp",
        os.path.basename(os.path.splitext(input_path)[0]) + suffix,
    )


def _image_has_non_opaque_alpha(path):
    try:
        with Image.open(path) as image:
            if "A" not in image.getbands() and "transparency" not in image.info:
                return False
            return image.convert("RGBA").getchannel("A").getextrema()[0] < 255
    except Exception:
        return False


def _upscale_command(as_helper_cmd, backend, input_path, output_path, fp8_model_path=None):
    backend = normalize_upscale_backend(backend)
    if backend == "ci_lanczos":
        return [as_helper_cmd, "--ci-lanczos-upscale", input_path, output_path]
    if backend == "metalfx_spatial":
        return [as_helper_cmd, "--metalfx-spatial-upscale", input_path, output_path]
    if backend == "tensorops":
        return [
            as_helper_cmd,
            "--tensorops-upscale",
            fp8_model_path,
            input_path,
            output_path,
        ]
    return None


def _valid_upscale_output(input_path, output_path):
    if not output_path or not os.path.isfile(output_path):
        return False
    try:
        with Image.open(output_path) as image:
            with Image.open(input_path) as source:
                if image.size != (source.width * 2, source.height * 2):
                    return False
                # PNG/JPEG inputs are integer images.  This check also catches
                # truncated files that Pillow can otherwise defer until read.
                image.load()
        return True
    except Exception:
        return False


def _python_lanczos_fallback(input_path, output_path):
    """Last-resort Lanczos fallback when ASHelper itself is unavailable."""
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with Image.open(input_path) as source:
            source.resize(
                (source.width * 2, source.height * 2),
                Image.Resampling.LANCZOS,
            ).save(output_path, format="PNG")
        return _valid_upscale_output(input_path, output_path)
    except Exception:
        return False


def _run_lanczos_fallback(input_path, output_path, as_helper_cmd):
    if as_helper_cmd:
        try:
            result = subprocess.run(
                _upscale_command(as_helper_cmd, "ci_lanczos", input_path, output_path),
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if result.stdout:
                for line in result.stdout.splitlines():
                    UI.vprint(2, "      " + line)
            if result.returncode == 0 and _valid_upscale_output(input_path, output_path):
                return True
        except (OSError, subprocess.SubprocessError):
            pass
    return _python_lanczos_fallback(input_path, output_path)


def run_upscale(input_path, backend, as_helper_cmd, fp8_model_path=None):
    """Run the requested 2x backend and return (path, effective, reason)."""
    backend = normalize_upscale_backend(backend)
    if backend == "none":
        return input_path, "none", None
    effective_backend = backend
    fallback_reason = None
    fallback_chain = []
    alpha_mode = "rgba" if _image_has_non_opaque_alpha(input_path) else "opaque"
    # MetalFX Spatial handles non-opaque inputs in ASHelper by sending
    # straight RGB through MetalFX and resizing alpha separately. TensorOps
    # still requires an opaque source, so it is skipped for RGBA and MetalFX
    # becomes the first fallback rather than jumping directly to CI.
    if backend == "tensorops" and alpha_mode == "rgba":
        fallback_reason = "alpha"
        fallback_chain.append("tensorops_alpha")
        effective_backend = "metalfx_spatial"

    if backend == "tensorops" and fallback_reason is None and (
        not fp8_model_path
        or not os.path.isdir(fp8_model_path)
        or not os.path.isfile(os.path.join(fp8_model_path, "manifest.json"))
    ):
        fallback_reason = "fp8_model_unavailable"
        fallback_chain.append("tensorops_pack")
        effective_backend = "metalfx_spatial"

    if not as_helper_cmd and effective_backend != "ci_lanczos":
        fallback_reason = fallback_reason or "ashelper_unavailable"
        effective_backend = "ci_lanczos"

    output_path = upscale_output_path(input_path, effective_backend)
    if output_path is None:
        return None, None, "invalid_backend"
    try:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
    except OSError:
        return None, None, "output_directory_unavailable"
    for candidate in (
        upscale_output_path(input_path, "ci_lanczos"),
        upscale_output_path(input_path, "metalfx_spatial"),
        upscale_output_path(input_path, "tensorops"),
    ):
        if candidate:
            try:
                os.remove(candidate)
            except OSError:
                pass

    started = time.perf_counter()
    def run_helper_once(candidate_backend, candidate_output, model_path=None):
        command = _upscale_command(
            as_helper_cmd,
            candidate_backend,
            input_path,
            candidate_output,
            model_path,
        )
        if command is None:
            return None, "", False
        try:
            result = subprocess.run(
                command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        except (OSError, subprocess.SubprocessError):
            return None, "", False
        diagnostics = result.stdout or ""
        if diagnostics:
            for line in diagnostics.splitlines():
                UI.vprint(2, "      " + line)
        return result, diagnostics, bool(
            result.returncode == 0
            and _valid_upscale_output(input_path, candidate_output)
        )

    def helper_metadata(diagnostics):
        helper_effective = None
        helper_alpha_mode = None
        helper_reason = None
        for line in diagnostics.splitlines():
            fields = dict(
                field.split("=", 1)
                for field in line.split()
                if "=" in field
            )
            if fields.get("backend") == "metalfx_spatial":
                helper_effective = fields.get("effective_backend") or helper_effective
                helper_alpha_mode = fields.get("alpha_mode") or helper_alpha_mode
                helper_reason = fields.get("fallback_reason") or helper_reason
        return helper_effective, helper_alpha_mode, helper_reason

    def report_success(path, result_backend, reason=None, chain=()):
        duration_ms = (time.perf_counter() - started) * 1000.0
        message = (
            "      backend=" + backend
            + " effective_backend=" + result_backend
            + " alpha_mode=" + alpha_mode
            + " dispatch=single duration_ms=" + f"{duration_ms:.2f}"
            + (" fallback_reason=" + reason if reason else "")
            + (" fallback_chain=" + ",".join(chain) if chain else "")
        )
        UI.vprint(2, message)
        return path, result_backend, reason

    if effective_backend == "ci_lanczos":
        output_path = upscale_output_path(input_path, "ci_lanczos")
        if _run_lanczos_fallback(input_path, output_path, as_helper_cmd):
            return report_success(output_path, "ci_lanczos", fallback_reason, fallback_chain)
        failure_reason = fallback_reason or "ci_lanczos_failed"
        UI.vprint(
            1,
            "      backend=" + backend
            + " effective_backend=failed alpha_mode=" + alpha_mode
            + " dispatch=single duration_ms="
            + f"{(time.perf_counter() - started) * 1000.0:.2f}"
            + " fallback_reason=" + failure_reason,
        )
        return None, None, failure_reason

    result, diagnostics, valid_output = run_helper_once(
        effective_backend,
        output_path,
        fp8_model_path if effective_backend == "tensorops" else None,
    )
    helper_effective, helper_alpha_mode, helper_reason = helper_metadata(diagnostics)
    if helper_alpha_mode:
        alpha_mode = helper_alpha_mode
    if helper_reason and fallback_reason is None:
        fallback_reason = helper_reason
    if valid_output:
        if effective_backend == "metalfx_spatial" and helper_effective in (
            "metalfx_spatial",
            "ci_lanczos",
        ):
            effective_backend = helper_effective
            if effective_backend != "metalfx_spatial" and fallback_reason is None:
                fallback_reason = "alpha_processing"
        return report_success(output_path, effective_backend, fallback_reason, fallback_chain)

    if backend == "tensorops" and effective_backend == "tensorops":
        exit_code = result.returncode if result is not None else "unavailable"
        fallback_reason = fallback_reason or f"tensorops_exit_{exit_code}"
        fallback_chain.append(f"tensorops_exit_{exit_code}")
        metalfx_output = upscale_output_path(input_path, "metalfx_spatial")
        metalfx_result, metalfx_diagnostics, metalfx_valid = run_helper_once(
            "metalfx_spatial",
            metalfx_output,
        )
        metalfx_effective, metalfx_alpha_mode, metalfx_reason = helper_metadata(
            metalfx_diagnostics
        )
        if metalfx_alpha_mode:
            alpha_mode = metalfx_alpha_mode
        if metalfx_valid:
            result_backend = metalfx_effective or "metalfx_spatial"
            if result_backend == "ci_lanczos" and metalfx_reason:
                fallback_chain.append("metalfx_ci")
            return report_success(
                metalfx_output,
                result_backend,
                fallback_reason,
                fallback_chain,
            )
        metalfx_exit = (
            metalfx_result.returncode if metalfx_result is not None else "unavailable"
        )
        fallback_chain.append(f"metalfx_exit_{metalfx_exit}")

    elif effective_backend == "metalfx_spatial":
        metalfx_exit = result.returncode if result is not None else "unavailable"
        fallback_reason = fallback_reason or f"metalfx_exit_{metalfx_exit}"
        fallback_chain.append(f"metalfx_exit_{metalfx_exit}")

    output_path = upscale_output_path(input_path, "ci_lanczos")
    if _run_lanczos_fallback(input_path, output_path, as_helper_cmd):
        return report_success(output_path, "ci_lanczos", fallback_reason, fallback_chain)

    failure_reason = fallback_reason or f"{effective_backend}_failed"
    UI.vprint(
        1,
        "      backend=" + backend
        + " effective_backend=failed alpha_mode=" + alpha_mode
        + " dispatch=single duration_ms="
        + f"{(time.perf_counter() - started) * 1000.0:.2f}"
        + " fallback_reason=" + failure_reason
        + (" fallback_chain=" + ",".join(fallback_chain) if fallback_chain else ""),
    )
    return None, None, failure_reason


def _run_dds_converter(command):
    """Return the converter exit code, or None if conversion was cancelled."""
    if UI.is_cancel_requested():
        return None
    deadline = time.monotonic() + _DDS_CONVERTER_TIMEOUT_S
    with subprocess.Popen(
        command, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
    ) as process:
        try:
            while not UI.is_cancel_requested():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, _DDS_CONVERTER_TIMEOUT_S)
                try:
                    return process.wait(timeout=min(remaining, 0.2))
                except subprocess.TimeoutExpired:
                    continue
            return None
        finally:
            if process.poll() is None:
                process.kill()


def convert_texture(
    tile,
    til_x_left,
    til_y_top,
    zoomlevel,
    provider_code,
    type="dds",
    prepared_file=None,
    source_file=None,
    cleanup_preserved_inputs=False,
):
    upscaled_file_to_delete = None
    external_file_to_delete = None
    tmp_tif_file_name = None
    dds_tmp_file_path = None
    if type == "dds":
        out_file_name = FNAMES.dds_file_name_from_attributes(
            til_x_left, til_y_top, zoomlevel, provider_code
        )
        png_file_name = out_file_name.replace("dds", "png")
        dds_converter = getattr(UI, 'dds_converter', 'nvcompress')
        dds_format = getattr(UI, 'dds_format', 'BC3')
        dds_error = dds_format_support_error(dds_converter, dds_format)
        if dds_error:
            UI.vprint(1, f"   Error: {dds_error}")
            return 0
    elif type == "tif":
        out_file_name = FNAMES.geotiff_file_name_from_attributes(
            til_x_left, til_y_top, zoomlevel, provider_code
        )
        if os.path.exists(os.path.join(FNAMES.Geotiff_dir, out_file_name)):
            try:
                os.remove(os.path.join(FNAMES.Geotiff_dir, out_file_name))
            except:
                pass
        png_file_name = out_file_name.replace("tif", "png")
        tmp_tif_file_name = os.path.join(
            UI.Ortho4XP_dir, "tmp", out_file_name.replace("4326", "3857")
        )
    UI.vprint(
        2, "   Converting orthophoto(s) to build texture " + out_file_name + "."
    )
    temporary_png = None
    erase_tmp_tif = False
    dxt5 = False
    masked_texture = False

    def cleanup_conversion_temp_files():
        preserve_batch_inputs = (
            getattr(UI, "preserve_batch_inputs", False)
            and not cleanup_preserved_inputs
        )
        if private_png and temporary_png and use_upscale:
            for backend in UPSCALE_BACKENDS[1:]:
                try:
                    os.remove(upscale_output_path(temporary_png, backend))
                except OSError:
                    pass
        elif upscaled_file_to_delete and not preserve_batch_inputs:
            try:
                os.remove(upscaled_file_to_delete)
            except OSError:
                pass
        if temporary_png and (not preserve_batch_inputs or private_png):
            try:
                os.remove(temporary_png)
            except OSError:
                pass
        if erase_tmp_tif and tmp_tif_file_name and not preserve_batch_inputs:
            try:
                os.remove(tmp_tif_file_name)
            except:
                pass
        if external_file_to_delete and not preserve_batch_inputs:
            try:
                os.remove(external_file_to_delete)
            except OSError:
                pass
        if dds_tmp_file_path:
            try:
                os.remove(dds_tmp_file_path)
            except:
                pass

    if prepared_file is None and tile.imprint_masks_to_dds and type == "dds":
        mask_path = os.path.join(
            tile.build_dir,
            "textures",
            FNAMES.mask_file(
                til_x_left, til_y_top, zoomlevel, provider_code
            ),
        )
        if os.path.exists(mask_path):
            masked_texture = True
            mask_im = Image.open(mask_path).convert("L")
        elif int(zoomlevel) >= tile.mask_zl:
            # Fallback to lower-resolution mask file (e.g. for high-res airport ZL18 tiles)
            factor = 2 ** (zoomlevel - tile.mask_zl)
            m_til_x = (int(til_x_left / factor) // 16) * 16
            m_til_y = (int(til_y_top / factor) // 16) * 16
            rx = int((til_x_left - factor * m_til_x) / 16)
            ry = int((til_y_top - factor * m_til_y) / 16)
            mask_file = os.path.join(
                FNAMES.mask_dir(tile.lat, tile.lon),
                FNAMES.legacy_mask(m_til_x, m_til_y),
            )
            if os.path.isfile(mask_file):
                big_img = Image.open(mask_file)
                x0 = int(rx * 4096 / factor)
                y0 = int(ry * 4096 / factor)
                mask_im = big_img.crop(
                    (x0, y0, x0 + 4096 // factor, y0 + 4096 // factor)
                )
                small_array = numpy.array(mask_im, dtype=numpy.uint8)
                if small_array.max() > 30:
                    masked_texture = True
    elif prepared_file is None and tile.imprint_masks_to_dds:  # type = 'tif'
        if int(zoomlevel) >= tile.mask_zl:
            factor = 2 ** (zoomlevel - tile.mask_zl)
            m_til_x = (int(til_x_left / factor) // 16) * 16
            m_til_y = (int(til_y_top / factor) // 16) * 16
            rx = int((til_x_left - factor * m_til_x) / 16)
            ry = int((til_y_top - factor * m_til_y) / 16)
            mask_file = os.path.join(
                FNAMES.mask_dir(tile.lat, tile.lon),
                FNAMES.legacy_mask(m_til_x, m_til_y),
            )
            if os.path.isfile(mask_file):
                big_img = Image.open(mask_file)
                x0 = int(rx * 4096 / factor)
                y0 = int(ry * 4096 / factor)
                mask_im = big_img.crop(
                    (x0, y0, x0 + 4096 // factor, y0 + 4096 // factor)
                )
                small_array = numpy.array(mask_im, dtype=numpy.uint8)
                if small_array.max() > 30:
                    masked_texture = True



    jpeg_path = None
    jpeg_file_name = None
    if provider_code in providers_dict:
        file_dir = FNAMES.jpeg_file_dir_from_attributes(
            tile.lat, tile.lon, zoomlevel, providers_dict[provider_code]
        )
        jpeg_path = CACHE.find_cache_path(
            file_dir, til_x_left, til_y_top, zoomlevel, provider_code
        )
        jpeg_ready = bool(jpeg_path)
        jpeg_file_name = (
            os.path.basename(jpeg_path)
            if jpeg_path
            else FNAMES.jpeg_file_name_from_attributes(
                til_x_left, til_y_top, zoomlevel, provider_code
            )
        )
    else:
        jpeg_ready = False
    if source_file is not None:
        source_file = os.path.abspath(source_file)
        jpeg_path = source_file if os.path.isfile(source_file) else None
        jpeg_ready = bool(jpeg_path)
        jpeg_file_name = os.path.basename(source_file)
    is_combined = (provider_code in local_combined_providers_dict) and (
        (provider_code not in providers_dict)
        or not jpeg_ready
    )
    upscale_backend = current_upscale_backend()
    use_upscale = should_upscale_texture(
        tile, til_x_left, til_y_top, zoomlevel, provider_code
    )
    is_worker = globals().get('is_worker_process', False)
    direct_color_filter_supported = True
    if not is_combined and provider_code in providers_dict:
        direct_color_filter_supported = gpu_batch_color_filter_supported(
            providers_dict[provider_code].get("color_filters", "none")
        )
    
    defer_gpu_batch = (
        getattr(UI, "defer_gpu_batch", False)
        and is_worker
        and not is_combined
        and type == "dds"
        and direct_color_filter_supported
        and prepared_file is None
        and not (jpeg_path and jpeg_path.lower().endswith(".webp"))
    )
    defer_tensorops_batch = (
        getattr(UI, "defer_fp8_batch", False)
        and is_worker
        and upscale_backend == "tensorops"
        and use_upscale
        and not is_combined
        and type == "dds"
        and direct_color_filter_supported
        and prepared_file is None
        and not (jpeg_path and jpeg_path.lower().endswith(".webp"))
    )
    if defer_tensorops_batch or (defer_gpu_batch and not use_upscale):
        return 1

    # Deferred workers still publish the names the batch collector expects.
    private_png = type == "dds" and not defer_gpu_batch
    if private_png:
        png_file_name = f"{uuid.uuid4().hex}_{png_file_name}"
    image_to_save = None
    file_to_convert = (
        prepared_file
        if prepared_file is not None
        else (jpeg_path if jpeg_ready else None)
    )
    if prepared_file is not None:
        if not os.path.isfile(prepared_file):
            UI.vprint(1, f"   ERROR: prepared texture source unavailable for {out_file_name}")
            return 0
        try:
            with Image.open(prepared_file) as prepared_image:
                if (
                    prepared_image.mode in ("RGBA", "LA")
                    or (prepared_image.mode == "P" and "transparency" in prepared_image.info)
                ):
                    dxt5 = True
        except Exception as error:
            UI.vprint(1, f"   ERROR: could not inspect prepared texture {prepared_file}: {error}")
            return 0
    elif (provider_code in local_combined_providers_dict) and (
        (provider_code not in providers_dict)
        or not jpeg_ready
    ):
        big_image = combine_textures(
            tile, til_x_left, til_y_top, zoomlevel, provider_code
        )
        if masked_texture:
            UI.vprint(2, "      Applying alpha mask directly to orthophoto.")
            big_image.putalpha(mask_im.resize((4096, 4096), Image.BICUBIC))
            if type == "dds" and not getattr(UI, "defer_gpu_batch", False) and not getattr(UI, "preserve_batch_inputs", False):
                try:
                    os.remove(
                        os.path.join(
                            tile.build_dir,
                            "textures",
                            FNAMES.mask_file(
                                til_x_left, til_y_top, zoomlevel, provider_code
                            ),
                        )
                    )
                except:
                    pass
            dxt5 = True
        image_to_save = big_image
        # If one wanted to distribute jpegs instead of dds, uncomment the
        # next line.
        # big_image.convert('RGB').save(os.path.join(tile.build_dir,
        #     'textures', out_file_name.replace('dds', 'jpg')), quality=70)
    # now if provider_code was not in local_combined_providers_dict but
    # color correction is required.
    elif prepared_file is None and (
        (provider_code in providers_dict and providers_dict[provider_code]["color_filters"] != "none")
        or masked_texture
        or (int(zoomlevel) >= 18)
    ):
        jpeg_full_path = jpeg_path
        if not jpeg_full_path or not _jpeg_file_is_ready(jpeg_full_path):
            UI.vprint(1, f"   ERROR: missing orthophoto {jpeg_file_name}")
            return 0
        big_image = Image.open(jpeg_full_path, "r").convert("RGB")
        if providers_dict[provider_code]["color_filters"] != "none":
            big_image = color_transform(
                big_image, providers_dict[provider_code]["color_filters"]
            )
        if masked_texture:
            UI.vprint(2, "      Applying alpha mask directly to orthophoto.")
            big_image.putalpha(mask_im.resize((4096, 4096), Image.BICUBIC))
            if type == "dds" and not getattr(UI, "defer_gpu_batch", False) and not getattr(UI, "preserve_batch_inputs", False):
                try:
                    os.remove(
                        os.path.join(
                            tile.build_dir,
                            "textures",
                            FNAMES.mask_file(
                                til_x_left, til_y_top, zoomlevel, provider_code
                            ),
                        )
                    )
                except:
                    pass
            dxt5 = True
        image_to_save = big_image

    if image_to_save is not None:
        temporary_png = os.path.join(UI.Ortho4XP_dir, "tmp", png_file_name)
        try:
            image_to_save.save(temporary_png)
        except Exception:
            cleanup_conversion_temp_files()
            raise
        file_to_convert = temporary_png

    if file_to_convert is None:
        UI.vprint(1, f"   ERROR: orthophoto source unavailable for {out_file_name}")
        return 0

    # External DDS and upscale converters receive a PNG for WebP inputs.
    # Pillow handles the WebP decode here, while JPEG inputs keep their
    # historical direct path.
    if file_to_convert.lower().endswith(".webp"):
        try:
            file_to_convert, external_file_created = prepare_image_for_external_input(
                file_to_convert
            )
            if external_file_created:
                external_file_to_delete = file_to_convert
        except Exception as error:
            UI.vprint(1, f"   ERROR: could not decode WebP cache {jpeg_file_name}: {error}")
            cleanup_conversion_temp_files()
            return 0

    # Optional 2x upscaling. A supplied prepared file already contains the
    # preprocessing requested by the caller; never upscale it a second time.
    if prepared_file is None and use_upscale and os.path.exists(file_to_convert):
        UI.vprint(2, f"      Upscaling texture using {upscale_backend}...")
        upscaled_tmp, effective_backend, fallback_reason = run_upscale(
            file_to_convert,
            upscale_backend,
            as_helper_cmd,
            globals().get("fp8_model_path", ""),
        )
        if upscaled_tmp and effective_backend:
            file_to_convert = upscaled_tmp
            upscaled_file_to_delete = upscaled_tmp
            if effective_backend != upscale_backend:
                UI.vprint(
                    1,
                    f"      Upscale fallback: requested={upscale_backend} "
                    f"effective={effective_backend} reason={fallback_reason}",
                )
        else:
            UI.vprint(
                1,
                f"      ERROR: {upscale_backend} upscale failed "
                f"(reason={fallback_reason}) for {file_to_convert}",
            )
            cleanup_conversion_temp_files()
            return 0

    # A deferred worker has completed all image preparation (including
    # optional upscaling) and leaves those inputs for the main-process batch.
    if defer_gpu_batch:
        return 1

    # finally if nothing needs to be done prior to the conversion
    # eventually the dds conversion
    if type == "dds":
        out_file_path = os.path.join(tile.build_dir, "textures", out_file_name)
        dds_tmp_file_path = out_file_path + ".tmp.dds"
        try:
            os.remove(dds_tmp_file_path)
        except OSError:
            pass
        try:
            with Image.open(file_to_convert) as source_image:
                expected_dds_dimensions = source_image.size
        except Exception as error:
            UI.vprint(1, f"      Error: could not inspect DDS input {file_to_convert}: {error}")
            cleanup_conversion_temp_files()
            return 0

        source_has_non_opaque_alpha = _image_has_non_opaque_alpha(file_to_convert)
        target_fmt = resolve_dds_format(
            dds_format,
            source_has_non_opaque_alpha
            if str(dds_format).strip().upper() == "AUTO"
            else (dxt5 or source_has_non_opaque_alpha),
        )

        if dds_converter == "TextureConverter" and "dar" in sys.platform:
            # Native Apple Silicon conversion via ASHelper
            executable = os.path.join(UI.Ortho4XP_dir, "Utils", "mac", "ASHelper")
            conv_cmd = [executable, "--convert", file_to_convert, dds_tmp_file_path, target_fmt]
            if getattr(UI, 'use_gpu_acceleration', True):
                conv_cmd.append("--gpu")
            UI.vprint(2, f"      ASHelper: Converting texture to DDS ({target_fmt})")
        elif dds_converter == "magick":
            # ImageMagick fallback
            fmt = target_fmt.lower() if target_fmt != "BC7" else "dxt5"
            conv_cmd = [
                "magick",
                file_to_convert,
                "-define", f"dds:compression={fmt}",
                "-define", "dds:cluster-fit=true",
                "-define", f"dds:mipmaps={max(expected_dds_dimensions).bit_length()}",
                dds_tmp_file_path
            ]
            UI.vprint(2, f"      ImageMagick: Converting texture to DDS ({fmt.upper()})")
        else: # Default: nvcompress (uses globally defined dds_convert_cmd)
            dds_tool = dds_convert_cmd
            if target_fmt == "BC7":
                fmt = "-bc7"
            elif target_fmt == "BC3":
                fmt = "-bc3"
            else:
                fmt = "-bc1"
            conv_cmd = [dds_tool, fmt, "-fast", file_to_convert, dds_tmp_file_path]
            UI.vprint(2, f"      nvcompress: Converting texture to DDS ({fmt[1:].upper()})")

        tentative = 0
        while True:
            try:
                try:
                    os.remove(dds_tmp_file_path)
                except OSError:
                    pass
                retcode = _run_dds_converter(conv_cmd)
                if retcode is None or UI.is_cancel_requested():
                    cleanup_conversion_temp_files()
                    return 0
            except subprocess.TimeoutExpired:
                UI.vprint(
                    1,
                    UI.ui_text(
                        f"      DDS conversion timed out after {_DDS_CONVERTER_TIMEOUT_S:g}s: {out_file_path}",
                        f"      DDS 変換は {_DDS_CONVERTER_TIMEOUT_S:g} 秒でタイムアウトしました: {out_file_path}",
                    ),
                )
                if "--gpu" not in conv_cmd:
                    cleanup_conversion_temp_files()
                    return 0
                retcode = -1
            except Exception as e:
                UI.vprint(1, f"      Error during DDS conversion execution: {str(e)}")
                cleanup_conversion_temp_files()
                return 0
            if retcode == 0:
                dds_valid, dds_error = validate_dds_file(
                    dds_tmp_file_path,
                    expected_format=target_fmt,
                    expected_dimensions=expected_dds_dimensions,
                    require_mipmaps=True,
                )
                if dds_valid:
                    try:
                        os.replace(dds_tmp_file_path, out_file_path)
                    except OSError as error:
                        UI.vprint(1, f"      Error: could not activate DDS {out_file_path}: {error}")
                        dds_error = str(error)
                    else:
                        break
                UI.vprint(
                    1,
                    f"      Error: DDS converter produced invalid output for {out_file_path}: {dds_error}",
                )
                retcode = -1

            tentative += 1
            if tentative == 10:
                UI.vprint(1, f"      Error: DDS conversion failed with return code {retcode} ({dds_converter})")
                cleanup_conversion_temp_files()
                return 0

            if "--gpu" in conv_cmd:
                conv_cmd = [x for x in conv_cmd if x != "--gpu"]
                UI.lvprint(
                    1,
                    "WARNING: Retrying DDS conversion with CPU fallback (removed --gpu) for",
                    out_file_path,
                )
            else:
                UI.lvprint(
                    1,
                    "WARNING: Could not convert texture",
                    out_file_path,
                )
            time.sleep(1 + random.uniform(-0.5, 0.5))
    else:
        (latmax, lonmin) = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
        (latmin, lonmax) = GEO.gtile_to_wgs84(
            til_x_left + 16, til_y_top + 16, zoomlevel
        )
        (xmin, ymin) = GEO.geo_to_webm(lonmin, latmin)
        (xmax, ymax) = GEO.geo_to_webm(lonmax, latmax)
        if latmax - latmin < 0.04:
            conv_cmd = [
                gdal_transl_cmd,
                "-of",
                "Gtiff",
                "-co",
                "COMPRESS=JPEG",
                "-a_ullr",
                str(lonmin),
                str(latmax),
                str(lonmax),
                str(latmin),
                "-a_srs",
                "epsg:4326",
                file_to_convert,
                os.path.join(FNAMES.Geotiff_dir, out_file_name),
            ]
        else:
            geotag_cmd = [
                gdal_transl_cmd,
                "-of",
                "Gtiff",
                "-co",
                "COMPRESS=JPEG",
                "-a_ullr",
                str(xmin),
                str(ymax),
                str(xmax),
                str(ymin),
                "-a_srs",
                "epsg:3857",
                file_to_convert,
                tmp_tif_file_name,
            ]
            erase_tmp_tif = True
            if subprocess.call(
                geotag_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
            ):
                UI.vprint(
                    1,
                    "ERROR: Could not geotag texture (gdal not present ?) ",
                    os.path.join(tile.build_dir, "textures", out_file_name),
                )
                cleanup_conversion_temp_files()
                return 0
            conv_cmd = [
                gdalwarp_cmd,
                "-of",
                "Gtiff",
                "-co",
                "COMPRESS=JPEG",
                "-s_srs",
                "epsg:3857",
                "-t_srs",
                "epsg:4326",
                "-ts",
                "4096",
                "4096",
                "-rb",
                tmp_tif_file_name,
                os.path.join(FNAMES.Geotiff_dir, out_file_name),
            ]
        tentative = 0
        while True:
            retcode = subprocess.call(
                conv_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT
            )
            geotiff_output = os.path.join(FNAMES.Geotiff_dir, out_file_name)
            if retcode == 0 and os.path.isfile(geotiff_output) and os.path.getsize(geotiff_output) > 0:
                break
            tentative += 1
            if tentative == 10:
                UI.lvprint(
                    1,
                    "ERROR: Could not convert texture",
                    os.path.join(tile.build_dir, "textures", out_file_name),
                    "(10 tries)",
                )
                cleanup_conversion_temp_files()
                return 0

            # CPU Fallback: If GPU-accelerated ASHelper failed, try without --gpu next
            if "--gpu" in conv_cmd:
                conv_cmd = [x for x in conv_cmd if x != "--gpu"]
                UI.lvprint(
                    1,
                    "WARNING: Retrying DDS conversion with CPU fallback (removed --gpu) for",
                    os.path.join(tile.build_dir, "textures", out_file_name),
                )
            else:
                UI.lvprint(
                    1,
                    "WARNING: Could not convert texture",
                    os.path.join(tile.build_dir, "textures", out_file_name),
                )

            # Add random jitter to avoid lockstep retry collisions among multiprocessing workers
            time.sleep(1 + random.uniform(-0.5, 0.5))
    cleanup_conversion_temp_files()
    return 1


################################################################################

################################################################################
def geotag(input_file_name):
    suffix = input_file_name.split(".")[-1]
    out_file_name = input_file_name.replace(suffix, "tiff")
    items = input_file_name.split("_")
    til_y_top = int(items[0])
    til_x_left = int(items[1])
    zoomlevel = int(items[-1][-6:-4])
    (latmax, lonmin) = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
    (latmin, lonmax) = GEO.gtile_to_wgs84(
        til_x_left + 16, til_y_top + 16, zoomlevel
    )
    conv_cmd = [
        gdal_transl_cmd,
        "-of",
        "Gtiff",
        "-co",
        "COMPRESS=JPEG",
        "-a_ullr",
        str(lonmin),
        str(latmax),
        str(lonmax),
        str(latmin),
        "-a_srs",
        "epsg:4326",
        input_file_name,
        out_file_name,
    ]
    tentative = 0
    while True:
        if not subprocess.call(conv_cmd):
            break
        tentative += 1
        if tentative == 10:
            print(
                "ERROR: Could not convert texture", out_file_name, "(10 tries)"
            )
            break
        print("WARNING: Could not convert texture", out_file_name)
        time.sleep(1)


################################################################################
