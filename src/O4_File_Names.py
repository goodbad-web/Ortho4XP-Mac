import os
import re
import sys
from math import floor
from pathlib import Path

g2xpl_16_prefix = ""
g2xpl_16_suffix = ""

Ortho4XP_dir = (
    ".." if getattr(sys, "frozen", False)
    else os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
)
Preview_dir = os.path.join(Ortho4XP_dir, "Previews")
Provider_dir = os.path.join(Ortho4XP_dir, "Providers")
Extent_dir = os.path.join(Ortho4XP_dir, "Extents")
Filter_dir = os.path.join(Ortho4XP_dir, "Filters")
OSM_dir = os.path.join(Ortho4XP_dir, "OSM_data")
Mask_dir = os.path.join(Ortho4XP_dir, "Masks")
Imagery_dir = os.path.join(Ortho4XP_dir, "Orthophotos")
Elevation_dir = os.path.join(Ortho4XP_dir, "Elevation_data")
Geotiff_dir = os.path.join(Ortho4XP_dir, "Geotiffs")
Patch_dir = os.path.join(Ortho4XP_dir, "Patches")
Utils_dir = os.path.join(Ortho4XP_dir, "Utils")
Tile_dir = os.path.join(Ortho4XP_dir, "Tiles")
Tmp_dir = os.path.join(Ortho4XP_dir, "tmp")
Overlay_dir = os.path.join(Ortho4XP_dir, "yOrtho4XP_Overlays")
##############################################################################
def short_latlon(lat, lon):
    strlat = "{:+.0f}".format(lat).zfill(3)
    strlon = "{:+.0f}".format(lon).zfill(4)
    return strlat + strlon


def round_latlon(lat, lon):
    strlatround = "{:+.0f}".format(floor(lat / 10) * 10).zfill(3)
    strlonround = "{:+.0f}".format(floor(lon / 10) * 10).zfill(4)
    return strlatround + strlonround


def long_latlon(lat, lon):
    strlat = "{:+.0f}".format(lat).zfill(3)
    strlon = "{:+.0f}".format(lon).zfill(4)
    strlatround = "{:+.0f}".format(floor(lat / 10) * 10).zfill(3)
    strlonround = "{:+.0f}".format(floor(lon / 10) * 10).zfill(4)
    return os.path.join(strlatround + strlonround, strlat + strlon)


def hem_latlon(lat, lon):
    hemisphere = "N" if lat >= 0 else "S"
    greenwichside = "E" if lon >= 0 else "W"
    return (
        hemisphere
        + "{:.0f}".format(abs(lat)).zfill(2)
        + greenwichside
        + "{:.0f}".format(abs(lon)).zfill(3)
    )


##############################################################################


def tile_dir(lat, lon):
    return "zOrtho4XP_" + short_latlon(lat, lon)


def build_dir(lat, lon, custom_build_dir):
    if not custom_build_dir:
        return os.path.join(Tile_dir, tile_dir(lat, lon))
    elif custom_build_dir[-1] == "/":
        return os.path.join(custom_build_dir, tile_dir(lat, lon))
    else:
        return custom_build_dir


def osm_dir(lat, lon):
    return os.path.join(OSM_dir, long_latlon(lat, lon))


def mask_dir(lat, lon):
    return os.path.join(Mask_dir, long_latlon(lat, lon))


def patch_dir(lat, lon):
    return os.path.join(Patch_dir, long_latlon(lat, lon))


def input_node_file(tile):
    if tile.iterate:
        return os.path.join(
            tile.build_dir,
            "Data"
            + short_latlon(tile.lat, tile.lon)
            + "."
            + str(tile.iterate)
            + ".node",
        )
    else:
        return os.path.join(
            tile.build_dir, "Data" + short_latlon(tile.lat, tile.lon) + ".node"
        )


def input_poly_file(tile):
    if tile.iterate:
        return os.path.join(
            tile.build_dir,
            "Data"
            + short_latlon(tile.lat, tile.lon)
            + "."
            + str(tile.iterate)
            + ".poly",
        )
    else:
        return os.path.join(
            tile.build_dir, "Data" + short_latlon(tile.lat, tile.lon) + ".poly"
        )


def input_ele_file(tile):
    if tile.iterate:
        return os.path.join(
            tile.build_dir,
            "Data"
            + short_latlon(tile.lat, tile.lon)
            + "."
            + str(tile.iterate)
            + ".ele",
        )
    else:
        return os.path.join(
            tile.build_dir, "Data" + short_latlon(tile.lat, tile.lon) + ".ele"
        )


def output_node_file(tile):
    return os.path.join(
        tile.build_dir,
        "Data"
        + short_latlon(tile.lat, tile.lon)
        + "."
        + str(tile.iterate + 1)
        + ".node",
    )


def output_poly_file(tile):
    return os.path.join(
        tile.build_dir,
        "Data"
        + short_latlon(tile.lat, tile.lon)
        + "."
        + str(tile.iterate + 1)
        + ".poly",
    )


def output_ele_file(tile):
    return os.path.join(
        tile.build_dir,
        "Data"
        + short_latlon(tile.lat, tile.lon)
        + "."
        + str(tile.iterate + 1)
        + ".ele",
    )


def alt_file(tile):
    if tile.iterate:
        return os.path.join(
            tile.build_dir,
            "Data"
            + short_latlon(tile.lat, tile.lon)
            + "."
            + str(tile.iterate)
            + ".alt",
        )
    else:
        return os.path.join(
            tile.build_dir, "Data" + short_latlon(tile.lat, tile.lon) + ".alt"
        )


def apt_file(tile):
    return os.path.join(
        tile.build_dir, "Data" + short_latlon(tile.lat, tile.lon) + ".apt"
    )


def weight_file(tile):
    return os.path.join(
        tile.build_dir, "Data" + short_latlon(tile.lat, tile.lon) + ".weight"
    )


def mesh_file(build_dir, lat, lon):
    return os.path.join(build_dir, "Data" + short_latlon(lat, lon) + ".mesh")


def dsf_file(build_dir, lat, lon):
    return os.path.join(
        build_dir, "Earth nav data", long_latlon(lat, lon) + ".dsf"
    )


def _global_scenery_search_roots(global_scenery_root):
    root = os.path.abspath(os.path.expanduser(str(global_scenery_root)))
    roots = [root]
    # Also accept an X-Plane installation root such as
    # ``/Users/.../X-Plane``.  ``Global Scenery`` is a known container name;
    # do not recurse through arbitrary descendants.
    container = os.path.join(root, "Global Scenery")
    if os.path.isdir(container) and os.path.normcase(container) != os.path.normcase(root):
        roots.append(container)
    return roots


def _is_xplane_global_scenery_package(root):
    """Return whether *root* looks like X-Plane's base scenery package."""
    name = os.path.basename(os.path.normpath(root)).casefold()
    return name.startswith("x-plane") and name.endswith("global scenery")


def _global_scenery_package_roots(global_scenery_root):
    """Resolve package directories without descending into arbitrary scenery."""
    if not global_scenery_root:
        return []

    direct_roots = []
    child_roots = []
    for root in _global_scenery_search_roots(global_scenery_root):
        if os.path.isdir(os.path.join(root, "Earth nav data")):
            direct_roots.append(root)

        try:
            entries = sorted(os.listdir(root))
        except OSError:
            entries = []
        for entry in entries:
            child_root = os.path.join(root, entry)
            if os.path.isdir(os.path.join(child_root, "Earth nav data")):
                child_roots.append(child_root)

    # A path that already contains Earth nav data is an explicit package
    # selection.  It must win even if its name is non-standard.
    roots = direct_roots if direct_roots else child_roots
    roots = list(dict.fromkeys(roots))
    if direct_roots:
        return roots

    # Installation roots also contain packages such as Global Airports.  They
    # have DSFs but are not the base mesh/elevation scenery used here.
    preferred = [root for root in roots if _is_xplane_global_scenery_package(root)]
    return preferred or roots


def global_scenery_dsf_candidates(global_scenery_root, lat, lon):
    """Return matching Global Scenery DSFs at the configured hierarchy.

    X-Plane installations commonly configure either the scenery package
    itself (``.../X-Plane 12 Global Scenery``) or its parent
    ``.../Global Scenery`` directory.  Only the configured directory and its
    immediate children are considered so that an ambiguous installation is
    never selected silently.
    """
    if not global_scenery_root:
        return []

    relative_path = os.path.join(
        "Earth nav data", long_latlon(lat, lon) + ".dsf"
    )
    candidates = []
    for root in _global_scenery_package_roots(global_scenery_root):
        direct_path = os.path.join(root, relative_path)
        if os.path.isfile(direct_path):
            candidates.append(direct_path)
    return list(dict.fromkeys(candidates))


def global_scenery_roots(global_scenery_root):
    """Return configured scenery roots containing an Earth nav data folder."""
    return _global_scenery_package_roots(global_scenery_root)


def resolve_global_scenery_root(global_scenery_root):
    """Return the unique selected scenery package, otherwise ``None``."""
    roots = global_scenery_roots(global_scenery_root)
    return roots[0] if len(roots) == 1 else None


def resolve_global_scenery_dsf(global_scenery_root, lat, lon):
    """Return the unique matching Global Scenery DSF, otherwise ``None``."""
    candidates = global_scenery_dsf_candidates(global_scenery_root, lat, lon)
    return candidates[0] if len(candidates) == 1 else None


def obj_file(til_x_left, til_y_top, zoomlevel, provider_code):
    return os.path.join(
        Geotiff_dir,
        str(til_y_top)
        + "_"
        + str(til_x_left)
        + "_"
        + provider_code
        + str(zoomlevel)
        + ".obj",
    )


def mtl_file(til_x_left, til_y_top, zoomlevel, provider_code):
    return os.path.join(
        Geotiff_dir,
        str(til_y_top)
        + "_"
        + str(til_x_left)
        + "_"
        + provider_code
        + str(zoomlevel)
        + ".mtl",
    )


##############################################################################

##############################################################################
def preview(lat, lon, zoomlevel, provider_code):
    return os.path.join(
        Preview_dir,
        short_latlon(lat, lon) + "_" + provider_code + str(zoomlevel) + ".jpg",
    )


##############################################################################

##############################################################################
def custom_coastline(lat, lon):
    return os.path.join(
        OSM_dir,
        long_latlon(lat, lon),
        short_latlon(lat, lon) + "_custom_coastline.osm.bz2",
    )


def custom_coastline_dir(lat, lon):
    return os.path.join(OSM_dir, long_latlon(lat, lon), "custom_coastline")


def custom_water(lat, lon):
    return os.path.join(
        OSM_dir,
        long_latlon(lat, lon),
        short_latlon(lat, lon) + "_custom_water.osm.bz2",
    )


def custom_water_dir(lat, lon):
    return os.path.join(OSM_dir, long_latlon(lat, lon), "custom_water")


def osm_cached(lat, lon, cached_suffix):
    return os.path.join(
        OSM_dir,
        long_latlon(lat, lon),
        short_latlon(lat, lon) + "_" + cached_suffix + ".osm.bz2",
    )


def osm_cache_manifest(lat, lon, cached_suffix):
    return osm_cached(lat, lon, cached_suffix) + ".manifest.json"


def osm_query_cached(lat, lon, cached_suffix, query_signature):
    """Return the stable cache path for one logical OSM query."""
    return os.path.join(
        OSM_dir,
        long_latlon(lat, lon),
        short_latlon(lat, lon)
        + "_"
        + str(cached_suffix)
        + "_q_"
        + str(query_signature)
        + ".osm.bz2",
    )


def osm_old_cached(lat, lon, query):
    subtags = query.split('"')
    return os.path.join(
        OSM_dir,
        long_latlon(lat, lon),
        short_latlon(lat, lon)
        + "_"
        + subtags[0][0:-1]
        + "_"
        + subtags[1]
        + "_"
        + subtags[3]
        + ".osm",
    )


##############################################################################
def base_file_name(lat, lon):
    return os.path.join(
        Elevation_dir, round_latlon(lat, lon), hem_latlon(lat, lon)
    )


##############################################################################

##############################################################################
def elevation_data(source, lat, lon):
    if source == "View":
        return base_file_name(lat, lon) + ".hgt"
    elif source == "SRTM":
        return base_file_name(lat, lon) + "_SRTMv3.hgt"
    elif source == "ALOS":
        return base_file_name(lat, lon) + "_ALOS3W30.tif"
    elif source == "NED1/3":
        return base_file_name(lat, lon) + "_NED13.tif"
    elif source == "NED1":
        return base_file_name(lat, lon) + "_NED1.tif"
##############################################################################

##############################################################################
def generic_tif(lat, lon):
    return base_file_name(lat, lon) + ".tif"


##############################################################################

##############################################################################
def viewfinderpanorama(lat, lon):
    return base_file_name(lat, lon) + ".hgt"


##############################################################################

##############################################################################
def SRTM_1sec(lat, lon):
    return base_file_name(lat, lon) + "_SRTM_1sec.hgt"


##############################################################################

##############################################################################
def legacy_mask(m_til_x_left, m_til_y_top):
    return str(m_til_y_top) + "_" + str(m_til_x_left) + ".png"

def distance_mask(m_til_x_left, m_til_y_top):
    return str(m_til_y_top) + "_" + str(m_til_x_left) + "_dist.png"


def mask_file(til_x_left, til_y_top, zoomlevel, provider_code):
    return (
        str(til_y_top)
        + "_"
        + str(til_x_left)
        + "_"
        + provider_code
        + "_ZL"
        + str(zoomlevel)
        + ".png"
    )


##############################################################################

##############################################################################
def imagery_file_name_from_attributes(
    til_x_left, til_y_top, zoomlevel, provider_code, file_ext="jpg"
):
    """Return a cache filename for an imagery format.

    The coordinate/provider stem is deliberately shared by JPEG and WebP so
    that changing the cache codec does not change the imagery identity.
    """
    normalized_ext = str(file_ext).strip().lower().lstrip(".")
    if normalized_ext == "jpeg":
        normalized_ext = "jpg"
    if normalized_ext not in ("jpg", "webp"):
        raise ValueError(f"unsupported imagery cache extension: {file_ext}")
    if provider_code == "g2xpl_16":
        file_name = (
            g2xpl_16_prefix
            + str(zoomlevel)
            + "_"
            + str(til_x_left)
            + "_"
            + str(2 ** zoomlevel - 16 - til_y_top)
            + g2xpl_16_suffix
            + "."
            + normalized_ext
        )
    else:
        file_name = (
            str(til_y_top)
            + "_"
            + str(til_x_left)
            + "_"
            + provider_code
            + str(zoomlevel)
            + "."
            + normalized_ext
        )
    return file_name


##############################################################################

##############################################################################
def imagery_file_names_from_attributes(
    til_x_left, til_y_top, zoomlevel, provider_code
):
    """Return cache candidates in the stable WebP-first lookup order."""
    return [
        imagery_file_name_from_attributes(
            til_x_left, til_y_top, zoomlevel, provider_code, "webp"
        ),
        imagery_file_name_from_attributes(
            til_x_left, til_y_top, zoomlevel, provider_code, "jpg"
        ),
    ]


##############################################################################

##############################################################################
def jpeg_file_name_from_attributes(
    til_x_left, til_y_top, zoomlevel, provider_code
):
    """Backward-compatible JPEG cache filename wrapper."""
    return imagery_file_name_from_attributes(
        til_x_left, til_y_top, zoomlevel, provider_code, "jpg"
    )


##############################################################################

##############################################################################
def imagery_file_dir_from_attributes(lat, lon, zoomlevel, provider):
    if not provider:
        file_dir = "."
    elif provider["imagery_dir"] == "normal":
        file_dir = os.path.join(
            Imagery_dir,
            short_latlon(lat, lon),
            provider["code"] + "_" + str(zoomlevel),
        )
    elif provider["imagery_dir"] == "grouped":
        file_dir = os.path.join(
            Imagery_dir,
            long_latlon(lat, lon),
            provider["code"] + "_" + str(zoomlevel),
        )
    elif provider["imagery_dir"] == "code":
        file_dir = os.path.join(
            Imagery_dir,
            provider["code"],
            provider["code"] + "_" + str(zoomlevel),
        )
    else:
        file_dir = os.path.join(
            Imagery_dir,
            provider["imagery_dir"],
            provider["code"] + "_" + str(zoomlevel),
        )
    return file_dir


##############################################################################

##############################################################################
def jpeg_file_dir_from_attributes(lat, lon, zoomlevel, provider):
    """Backward-compatible imagery cache directory wrapper."""
    return imagery_file_dir_from_attributes(lat, lon, zoomlevel, provider)


def imagery_cache_files_for_tile(lat, lon, providers, root=None):
    """Yield tile-owned images, keeping shared textures that cross tile edges.

    An explicit root limits the search to that RAM or SSD cache tree.
    """
    from O4_Geo_Utils import gtile_to_wgs84

    default_root = Path(os.path.abspath(Imagery_dir))
    restrict_root = root is not None
    root = Path(os.path.abspath(root)) if restrict_root else default_root
    if root.is_symlink():
        return
    resolved_root = root.resolve()
    short = root / short_latlon(lat, lon)
    grouped = root / round_latlon(lat, lon)
    legacy = root / long_latlon(lat, lon)
    coordinate_name = re.compile(r"[+-][0-9]{2}[+-][0-9]{3}")
    provider_zoom = re.compile(r"(.+)_([0-9]{1,2})")
    layouts = {
        code: Path(
            os.path.abspath(imagery_file_dir_from_attributes(lat, lon, 0, provider))
        ).parent
        for code, provider in providers.items()
    }
    if restrict_root:
        layouts = {
            code: root / directory.relative_to(default_root)
            if directory.is_relative_to(default_root) else directory
            for code, directory in layouts.items()
        }
    scanned = set()

    def files_in(directory, code, zoom):
        if directory in scanned or directory.is_symlink():
            return
        scanned.add(directory)
        parent = directory.parent
        provider = providers.get(code)
        layout = provider["imagery_dir"] if provider else None
        known_shared = (
            layout not in (None, "normal", "grouped") and layouts[code] == parent
        )
        dedicated = (parent == legacy or parent == short) and not known_shared
        # At a 10-degree boundary a normal tile also names a group folder.
        if parent == grouped and layout != "normal":
            dedicated = False
        if code == "g2xpl_16":
            name_pattern = (
                re.escape(g2xpl_16_prefix) + rf"{zoom}_([0-9]+)_([0-9]+)"
                + re.escape(g2xpl_16_suffix)
            )
        else:
            name_pattern = rf"([0-9]+)_([0-9]+)_{re.escape(code)}{zoom}"
        image_name = re.compile(name_pattern + r"\.(?:jpg|webp)")
        for path in directory.iterdir():
            match = image_name.fullmatch(path.name)
            if not match or path.is_symlink() or not path.is_file():
                continue
            if not dedicated:
                first, second = map(int, match.groups())
                if code == "g2xpl_16":
                    x, y = first, 2 ** zoom - 16 - second
                else:
                    x, y = second, first
                limit = 2 ** zoom - 16
                if x % 16 or y % 16 or not (0 <= x <= limit and 0 <= y <= limit):
                    continue
                north, west = gtile_to_wgs84(x, y, zoom)
                south, east = gtile_to_wgs84(x + 16, y + 16, zoom)
                if not (
                    lat - 1e-9 <= south <= north <= lat + 1 + 1e-9
                    and lon <= west <= east <= lon + 1
                ):
                    continue
            yield path

    for current, directories, files in os.walk(root):
        directory = Path(current)
        if directory == legacy:
            for name in files:
                path = directory / name
                if path.suffix.lower() in (".jpg", ".webp") and not path.is_symlink() and path.is_file():
                    yield path
        for name in directories[:]:
            child = directory / name
            match = provider_zoom.fullmatch(name)
            if match:
                directories.remove(name)
                yield from files_in(child, match[1], int(match[2]))
            elif coordinate_name.fullmatch(name) and child not in (short, grouped, legacy):
                directories.remove(name)

    # Explicit layouts can be outside the root or below a pruned directory.
    for code, directory in layouts.items():
        if restrict_root and not directory.is_relative_to(root):
            continue
        if not directory.is_dir():
            continue
        if directory.is_relative_to(root):
            if directory.resolve() != resolved_root / directory.relative_to(root):
                continue
        for path in directory.iterdir():
            match = provider_zoom.fullmatch(path.name)
            if match and match[1] == code and path.is_dir():
                yield from files_in(path, code, int(match[2]))


##############################################################################

##############################################################################
def dds_file_name_from_attributes(
    til_x_left, til_y_top, zoomlevel, provider_code, file_ext="dds"
):
    if provider_code == "g2xpl_16":
        file_name = (
            g2xpl_16_prefix
            + str(zoomlevel)
            + "_"
            + str(til_x_left)
            + "_"
            + str(2 ** zoomlevel - 16 - til_y_top)
            + g2xpl_16_suffix
            + "."
            + file_ext
        )
    else:
        file_name = (
            str(til_y_top)
            + "_"
            + str(til_x_left)
            + "_"
            + provider_code
            + str(zoomlevel)
            + "."
            + file_ext
        )
    return file_name


##############################################################################

##############################################################################
def geotiff_file_name_from_attributes(
    til_x_left, til_y_top, zoomlevel, provider_code
):
    return (
        str(til_y_top)
        + "_"
        + str(til_x_left)
        + "_"
        + provider_code
        + str(zoomlevel)
        + "-WGS84.tif"
    )


##############################################################################
