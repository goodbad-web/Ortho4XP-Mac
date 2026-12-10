import time
import sys
import os
import json
import pickle
import queue
import subprocess
import threading
import numpy
import requests
from math import sqrt, cos, pi
import O4_DEM_Utils as DEM
import O4_UI_Utils as UI
import O4_File_Names as FNAMES
import O4_Geo_Utils as GEO
import O4_Vector_Utils as VECT
from O4_DSF_Budget import stable_id_key
import O4_OSM_Utils as OSM
import O4_Version

if "dar" in sys.platform:
    Triangle4XP_cmd = os.path.join(FNAMES.Utils_dir, "mac", "Triangle4XP ")
    triangle_cmd = os.path.join(FNAMES.Utils_dir, "mac", "triangle ")
    sort_mesh_cmd = os.path.join(FNAMES.Utils_dir, "mac", "moulinette ")
    unzip_cmd = "7z "
elif "win" in sys.platform:
    Triangle4XP_cmd = os.path.join(FNAMES.Utils_dir, "win", "Triangle4XP.exe ")
    triangle_cmd = os.path.join(FNAMES.Utils_dir, "win", "triangle.exe ")
    sort_mesh_cmd = os.path.join(FNAMES.Utils_dir, "win", "moulinette.exe ")
    unzip_cmd = os.path.join(FNAMES.Utils_dir, "win", "7z.exe ")
else:
    Triangle4XP_cmd = os.path.join(FNAMES.Utils_dir, "lin", "Triangle4XP ")
    triangle_cmd = os.path.join(FNAMES.Utils_dir, "lin", "triangle ")
    sort_mesh_cmd = os.path.join(FNAMES.Utils_dir, "lin", "moulinette ")
    unzip_cmd = "7z "


community_server = False
if os.path.exists(os.path.join(FNAMES.Ortho4XP_dir, "community_server.txt")):
    try:
        f = open(os.path.join(FNAMES.Ortho4XP_dir, "community_server.txt"), "r")
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            if "#" in line:
                if line[0] == "#":
                    continue
                else:
                    line = line.split("#")[0].strip()
            if not line:
                continue
            community_server = True
            community_prefix = line
            break
    except:
        pass


def community_mesh(tile):
    if not community_server:
        UI.exit_message_and_bottom_line(
            "\nERROR: No community server defined in community_server.txt"
        )
        return 0
    url = (
        community_prefix
        + os.path.basename(FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon))
        + ".7z"
    )
    timer = time.time()
    UI.vprint(0, "Querying", url, "...")
    try:
        r = requests.get(url, timeout=30)
        if "[200]" in str(r):
            UI.vprint(0, "We've got something !")
            f = open(
                FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon) + ".7z",
                "wb",
            )
            f.write(r.content)
            f.close()
            if subprocess.call(
                [
                    unzip_cmd.strip(),
                    "e",
                    "-y",
                    "-o" + tile.build_dir,
                    FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon)
                    + ".7z",
                ]
            ):
                UI.exit_message_and_bottom_line(
                    "\nERROR: Could not extract community_mesh from archive."
                )
                return 0
            os.remove(
                FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon) + ".7z"
            )
            UI.timings_and_bottom_line(timer)
            return 1
        elif "[40" in str(r):
            UI.exit_message_and_bottom_line(
                "\nSORRY: Community server does not propose that mesh: "
                + str(r)
            )
            return 0
        elif "[50" in str(r):
            UI.exit_message_and_bottom_line(
                "\nSORRY: Community server seems to be down or struggling: "
                + str(r)
            )
            return 0
        else:
            UI.exit_message_and_bottom_line(
                "\nSORRY: Community server seems to be down or struggling: "
                + str(r)
            )
            return 0
    except Exception as e:
        UI.exit_message_and_bottom_line(
            "\nERROR: Network or server unreachable:\n" + str(e)
        )
        return 0


##############################################################################
def is_in_region(lat, lon, latmin, latmax, lonmin, lonmax):
    return lat >= latmin and lat <= latmax and lon >= lonmin and lon <= lonmax


##############################################################################


##############################################################################
def build_curv_tol_weight_map(tile, weight_array):
    osm_degraded = False
    if tile.apt_curv_tol != tile.curvature_tol and tile.apt_curv_tol > 0:
        UI.vprint(
            1, "-> Modifying curv_tol weight map according to runway locations."
        )
        try:
            f = open(FNAMES.apt_file(tile), "rb")
            dico_airports = pickle.load(f)
            f.close()
        except:
            UI.vprint(
                1,
                "   WARNING: File",
                FNAMES.apt_file(tile),
                "is missing (erased after Step 1?), cannot check airport info ",
                "for upgraded zoomlevel.",
            )
            dico_airports = {}
        for airport in dico_airports:
            (xmin, ymin, xmax, ymax) = dico_airports[airport]["boundary"].bounds
            x_shift = 1000 * tile.apt_curv_ext * GEO.m_to_lon(tile.lat)
            y_shift = 1000 * tile.apt_curv_ext * GEO.m_to_lat
            colmin = max(round((xmin - x_shift) * 1000), 0)
            colmax = min(round((xmax + x_shift) * 1000), 1000)
            rowmax = min(round(((1 - ymin) + y_shift) * 1000), 1000)
            rowmin = max(round(((1 - ymax) - y_shift) * 1000), 0)
            weight_array[rowmin : rowmax + 1, colmin : colmax + 1] = (
                tile.curvature_tol / tile.apt_curv_tol
            )
    if tile.coast_curv_tol != tile.curvature_tol:
        UI.vprint(
            1,
            "-> Modifying curv_tol weight map according to coastline location.",
        )
        sea_layer = OSM.OSM_layer()
        custom_coastline = FNAMES.custom_coastline(tile.lat, tile.lon)
        custom_coastline_dir = FNAMES.custom_coastline_dir(tile.lat, tile.lon)
        if os.path.isfile(custom_coastline):
            UI.vprint(1, "    * User defined custom coastline data detected.")
            if not sea_layer.update_dicosm(
                custom_coastline, input_tags=None, target_tags=None
            ):
                UI.exit_message_and_bottom_line("ERROR: Could not read custom coastline data.")
                return 0
        elif os.path.isdir(custom_coastline_dir):
            UI.vprint(
                1,
                "    * User defined custom coastline data detected ",
                "(multiple files).",
            )
            for osm_file in sorted(os.listdir(custom_coastline_dir), key=stable_id_key):
                UI.vprint(2, "      ", osm_file)
                if not sea_layer.update_dicosm(
                    os.path.join(custom_coastline_dir, osm_file),
                    input_tags=None,
                    target_tags=None,
                ):
                    UI.exit_message_and_bottom_line(
                        "ERROR: Could not read custom coastline data:", osm_file
                    )
                    return 0
            if not sea_layer.write_to_file(custom_coastline):
                UI.exit_message_and_bottom_line(
                    "ERROR: Could not update custom coastline cache."
                )
                return 0
        else:
            queries = ['way["natural"="coastline"]']
            tags_of_interest = []
            if "coastline" in getattr(tile, "osm_degraded_layers", set()):
                UI.vprint(
                    0,
                    UI.ui_text(
                        "WARNING: Coastline OSM data is already degraded; skipping coastline curvature adjustment.",
                        "警告: 海岸線OSMデータは既にdegradedのため、海岸線の曲率調整をスキップします。",
                    ),
                )
                osm_degraded = True
            else:
                osm_result = OSM.run_osm_layer_with_policy(
                    tile,
                    "coastline",
                    queries,
                    sea_layer,
                    tags_of_interest=tags_of_interest,
                    cached_suffix="coastline",
                )
                if osm_result == OSM.OSM_FAILED:
                    return 0
                if osm_result == OSM.OSM_DEGRADED:
                    osm_degraded = True
                    if not hasattr(tile, "osm_degraded_layers"):
                        tile.osm_degraded_layers = set()
                    tile.osm_degraded_layers.add("coastline")
                    return OSM.OSM_DEGRADED
        if osm_degraded:
            del sea_layer
            return OSM.OSM_DEGRADED
        for nodeid in sea_layer.dicosmn:
            (lonp, latp) = [float(x) for x in sea_layer.dicosmn[nodeid]]
            if (
                lonp < tile.lon
                or lonp > tile.lon + 1
                or latp < tile.lat
                or latp > tile.lat + 1
            ):
                continue
            x_shift = 1000 * tile.coast_curv_ext * GEO.m_to_lon(tile.lat)
            y_shift = tile.coast_curv_ext / (111.12)
            colmin = max(round((lonp - tile.lon - x_shift) * 1000), 0)
            colmax = min(round((lonp - tile.lon + x_shift) * 1000), 1000)
            rowmax = min(round((tile.lat + 1 - latp + y_shift) * 1000), 1000)
            rowmin = max(round((tile.lat + 1 - latp - y_shift) * 1000), 0)
            weight_array[
                rowmin : rowmax + 1, colmin : colmax + 1
            ] = numpy.maximum(
                weight_array[rowmin : rowmax + 1, colmin : colmax + 1],
                tile.curvature_tol / tile.coast_curv_tol,
            )
        del sea_layer
    # It could be of interest to write the weight file as a png for user
    # editing from PIL import Image
    # Image.fromarray((weight_array!=1).astype(numpy.uint8)*255).save(
    # 'weight.png')
    return OSM.OSM_DEGRADED if osm_degraded else OSM.OSM_COMPLETE


################################################################################
def post_process_nodes_altitudes(tile):
    dico_attributes = VECT.Vector_Map.dico_attributes
    UI.vprint(1, "-> Loading of the mesh computed by Triangle4XP.")
    
    node_path = FNAMES.output_node_file(tile)
    with open(node_path, "r") as f_node:
        init_line_f_node = f_node.readline()
        nbr_pt = int(init_line_f_node.split()[0])
        # Fast loading using numpy
        data = numpy.loadtxt(f_node, skiprows=0, usecols=range(1, 7))
        vertices = data.flatten()
        # Read the last line if it exists (usually just a newline or empty)
        end_line_f_node = "" # Triangle usually doesn't have an 'end line' in .node, just nodes
    
    UI.vprint(1, "-> Post processing of altitudes according to vector data")
    f_ele = open(FNAMES.output_ele_file(tile), "r")
    nbr_tri = int(f_ele.readline().split()[0])
    tri_rows = []
    water_tris = set()
    sea_tris = set()
    interp_alt_tris = set()
    for i in range(nbr_tri):
        line = f_ele.readline()
        if not line: break
        parts = line.split()
        tri_rows.append(" ".join(parts[1:]))
        # triangle attributes are powers of 2, except for the dummy attributed
        if line[-2] == "0":
            continue
        if len(parts) < 5: continue
        (v1, v2, v3, attr) = [int(x) - 1 for x in parts[1:5]]
        attr += 1
        if attr >= dico_attributes.get("INTERP_ALT", 1000000):
            interp_alt_tris.add((v1, v2, v3))
        elif attr & dico_attributes.get("SEA", 0):
            sea_tris.add((v1, v2, v3))
        elif (
            attr & dico_attributes.get("WATER", 0)
            or attr & dico_attributes.get("SEA_EQUIV", 0)
        ):
            water_tris.add((v1, v2, v3))
    f_ele.close()

    if tile.water_smoothing:
        UI.vprint(1, "   Smoothing inland water.")
        v_indices = numpy.array(sorted(water_tris))
        if v_indices.size > 0:
            for j in range(tile.water_smoothing):
                v1, v2, v3 = v_indices[:, 0], v_indices[:, 1], v_indices[:, 2]
                zmean = (vertices[6 * v1 + 2] + vertices[6 * v2 + 2] + vertices[6 * v3 + 2]) / 3.0
                vertices[6 * v1 + 2] = zmean
                vertices[6 * v2 + 2] = zmean
                vertices[6 * v3 + 2] = zmean

    UI.vprint(1, "   Smoothing of sea water.")
    s_indices = numpy.array(sorted(sea_tris))
    if s_indices.size > 0:
        v1, v2, v3 = s_indices[:, 0], s_indices[:, 1], s_indices[:, 2]
        if tile.sea_smoothing_mode == "zero":
            vertices[6 * v1 + 2] = 0
            vertices[6 * v2 + 2] = 0
            vertices[6 * v3 + 2] = 0
        elif tile.sea_smoothing_mode == "mean":
            zmean = (vertices[6 * v1 + 2] + vertices[6 * v2 + 2] + vertices[6 * v3 + 2]) / 3.0
            vertices[6 * v1 + 2] = zmean
            vertices[6 * v2 + 2] = zmean
            vertices[6 * v3 + 2] = zmean
        else:
            vertices[6 * v1 + 2] = numpy.maximum(vertices[6 * v1 + 2], 0)
            vertices[6 * v2 + 2] = numpy.maximum(vertices[6 * v2 + 2], 0)
            vertices[6 * v3 + 2] = numpy.maximum(vertices[6 * v3 + 2], 0)
    
    UI.vprint(1, "   Treatment of airports, roads and patches.")
    i_indices = numpy.array(sorted(interp_alt_tris))
    if i_indices.size > 0:
        v1, v2, v3 = i_indices[:, 0], i_indices[:, 1], i_indices[:, 2]
        for v in [v1, v2, v3]:
            vertices[6 * v + 2] = vertices[6 * v + 5]
            vertices[6 * v + 3] = 0
            vertices[6 * v + 4] = 0
            
    if getattr(tile, "clamp_land_elevation", False):
        UI.vprint(1, "   Clamping land elevations below 0m to 0m.")
        vertices[2::6] = numpy.maximum(vertices[2::6], 0.0)
            
    UI.vprint(1, "-> Writing output nodes file.")
    with open(FNAMES.output_node_file(tile), "w") as f_node:
        f_node.write(init_line_f_node)
        v_matrix = vertices.reshape((-1, 6))
        indices = numpy.arange(1, len(v_matrix) + 1).reshape((-1, 1))
        out_data = numpy.hstack([indices, v_matrix])
        numpy.savetxt(f_node, out_data, fmt='%d %.15f %.15f %.15f %.15f %.15f %.15f')
    return vertices, tri_rows


################################################################################
def write_mesh_file(tile, vertices, tri_rows=None):
    UI.vprint(
        1,
        "-> Writing final mesh to the file "
        + FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon),
    )
    nbr_vert = len(vertices) // 6
    if nbr_vert > 900000:
        UI.vprint(
            0,
            "\nWARNING: Mesh node count ({:,}) is high (900,000-point advisory).".format(nbr_vert)
        )
        UI.vprint(
            0,
            "         The final DSF point-pool budget is evaluated after DSF construction.\n"
        )
    if tri_rows is None:
        f_ele = open(FNAMES.output_ele_file(tile), "r")
        nbr_tri = int(f_ele.readline().split()[0])
        tri_rows = []
        for _ in range(nbr_tri):
            line = f_ele.readline()
            tri_rows.append(" ".join(line.split()[1:]))
        f_ele.close()
    else:
        nbr_tri = len(tri_rows)
    mesh_path = FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon)
    try:
        with open(mesh_path, "w") as f:
            f.write("MeshVersionFormatted 2\n")
            f.write("Dimension 3\n\n")
            f.write("Vertices\n")
            f.write(str(nbr_vert) + "\n")
            for i in range(0, nbr_vert):
                f.write(
                    "{:.15f}".format(vertices[6 * i] + tile.lon)
                    + " "
                    + "{:.15f}".format(vertices[6 * i + 1] + tile.lat)
                    + " "
                    + "{:.15f}".format(vertices[6 * i + 2] / 100000)
                    + " 0\n"
                )
            f.write("\n")
            f.write("Normals\n")
            f.write(str(nbr_vert) + "\n")
            for i in range(0, nbr_vert):
                f.write(
                    "{:.2f}".format(vertices[6 * i + 3])
                    + " "
                    + "{:.2f}".format(vertices[6 * i + 4])
                    + " 0\n"
                )
            f.write("\n")
            f.write("Triangles\n")
            f.write(str(nbr_tri) + "\n")
            for row in tri_rows:
                f.write(row + "\n")
    except OSError as error:
        UI.vprint(0, "ERROR: Could not write mesh file:", mesh_path, error)
        return 0
    return int(os.path.isfile(mesh_path) and os.path.getsize(mesh_path) > 0)


################################################################################
# Build a textured .obj wavefront over the extent of an orthogrid cell
################################################################################
def extract_mesh_to_obj(
    mesh_file, til_x_left, til_y_top, zoomlevel, provider_code
):
    UI.red_flag = False
    timer = time.time()
    (latmax, lonmin) = GEO.gtile_to_wgs84(til_x_left, til_y_top, zoomlevel)
    (latmin, lonmax) = GEO.gtile_to_wgs84(
        til_x_left + 16, til_y_top + 16, zoomlevel
    )
    obj_file_name = FNAMES.obj_file(
        til_x_left, til_y_top, zoomlevel, provider_code
    )
    mtl_file_name = FNAMES.mtl_file(
        til_x_left, til_y_top, zoomlevel, provider_code
    )
    f_mesh = open(mesh_file, "r")
    for i in range(4):
        f_mesh.readline()
    nbr_pt_in = int(f_mesh.readline())
    UI.vprint(1, "    Reading nodes...")
    pt_in = numpy.zeros(5 * nbr_pt_in, "float")
    for i in range(nbr_pt_in):
        pt_in[5 * i : 5 * i + 3] = [
            float(x) for x in f_mesh.readline().split()[:3]
        ]
    for i in range(3):
        f_mesh.readline()
    for i in range(nbr_pt_in):
        pt_in[5 * i + 3 : 5 * i + 5] = [
            float(x) for x in f_mesh.readline().split()[:2]
        ]
    for i in range(0, 2):  # skip 2 lines
        f_mesh.readline()
    if UI.is_cancel_requested():
        UI.exit_message_and_bottom_line()
        return 0
    UI.vprint(1, "    Reading triangles...")
    nbr_tri_in = int(f_mesh.readline())  # read nbr of tris
    textured_nodes = {}
    textured_nodes_inv = {}
    nodes_st_coord = {}
    len_textured_nodes = 0
    dico_new_tri = {}
    len_dico_new_tri = 0
    for i in range(0, nbr_tri_in):
        (n1, n2, n3) = [int(x) - 1 for x in f_mesh.readline().split()[:3]]
        (lon1, lat1, z1, u1, v1) = pt_in[5 * n1 : 5 * n1 + 5]
        (lon2, lat2, z2, u2, v2) = pt_in[5 * n2 : 5 * n2 + 5]
        (lon3, lat3, z3, u3, v3) = pt_in[5 * n3 : 5 * n3 + 5]
        if is_in_region(
            (lat1 + lat2 + lat3) / 3.0,
            (lon1 + lon2 + lon3) / 3.0,
            latmin,
            latmax,
            lonmin,
            lonmax,
        ):
            if n1 not in textured_nodes_inv:
                len_textured_nodes += 1
                textured_nodes_inv[n1] = len_textured_nodes
                textured_nodes[len_textured_nodes] = n1
                nodes_st_coord[len_textured_nodes] = GEO.st_coord(
                    lat1, lon1, til_x_left, til_y_top, zoomlevel, provider_code
                )
            n1new = textured_nodes_inv[n1]
            if n2 not in textured_nodes_inv:
                len_textured_nodes += 1
                textured_nodes_inv[n2] = len_textured_nodes
                textured_nodes[len_textured_nodes] = n2
                nodes_st_coord[len_textured_nodes] = GEO.st_coord(
                    lat2, lon2, til_x_left, til_y_top, zoomlevel, provider_code
                )
            n2new = textured_nodes_inv[n2]
            if n3 not in textured_nodes_inv:
                len_textured_nodes += 1
                textured_nodes_inv[n3] = len_textured_nodes
                textured_nodes[len_textured_nodes] = n3
                nodes_st_coord[len_textured_nodes] = GEO.st_coord(
                    lat3, lon3, til_x_left, til_y_top, zoomlevel, provider_code
                )
            n3new = textured_nodes_inv[n3]
            dico_new_tri[len_dico_new_tri] = (n1new, n2new, n3new)
            len_dico_new_tri += 1
    nbr_vert = len_textured_nodes
    nbr_tri = len_dico_new_tri
    if UI.is_cancel_requested():
        UI.exit_message_and_bottom_line()
        return 0
    UI.vprint(1, "    Writing the obj file.")
    # first the obj file
    f = open(obj_file_name, "w")
    for i in range(1, nbr_vert + 1):
        j = textured_nodes[i]
        f.write(
            "v "
            + "{:.9f}".format(pt_in[5 * j] - lonmin)
            + " "
            + "{:.9f}".format(pt_in[5 * j + 1] - latmin)
            + " "
            + "{:.9f}".format(pt_in[5 * j + 2])
            + "\n"
        )
    f.write("\n")
    for i in range(1, nbr_vert + 1):
        j = textured_nodes[i]
        f.write(
            "vn "
            + "{:.9f}".format(pt_in[5 * j + 3])
            + " "
            + "{:.9f}".format(pt_in[5 * j + 4])
            + " "
            + "{:.9f}".format(
                sqrt(max(1 - pt_in[5 * j + 3] ** 2 - pt_in[5 * j + 4] ** 2, 0))
            )
            + "\n"
        )
    f.write("\n")
    for i in range(1, nbr_vert + 1):
        j = textured_nodes[i]
        f.write(
            "vt "
            + "{:.9f}".format(nodes_st_coord[i][0])
            + " "
            + "{:.9f}".format(nodes_st_coord[i][1])
            + "\n"
        )
    f.write("\n")
    f.write("usemtl orthophoto\n\n")
    for i in range(0, nbr_tri):
        (one, two, three) = dico_new_tri[i]
        f.write(
            "f "
            + str(one)
            + "/"
            + str(one)
            + "/"
            + str(one)
            + " "
            + str(two)
            + "/"
            + str(two)
            + "/"
            + str(two)
            + " "
            + str(three)
+ "/"
            + str(three)
            + "/"
            + str(three)
            + "\n"
        )
    f_mesh.close()
    f.close()
    # then the mtl file
    f = open(mtl_file_name, "w")
    f.write(
        "newmtl orthophoto\nmap_Kd "
        + FNAMES.geotiff_file_name_from_attributes(
            til_x_left, til_y_top, zoomlevel, provider_code
        )
        + "\n"
    )
    f.close()
    UI.timings_and_bottom_line(timer)
    if not os.path.isfile(obj_file_name) or not os.path.isfile(mtl_file_name):
        UI.vprint(0, "ERROR: OBJ mesh extraction did not produce its output files.")
        return 0
    return 1


################################################################################
def _cached_alt_matches(filename, dem):
    filename = os.fspath(filename)
    stamp = dem._file_stamp(filename)
    if stamp is None or stamp["size"] != 4 * dem.nxdem * dem.nydem:
        return False
    try:
        with open(filename + ".json", encoding="utf-8") as stream:
            signature = json.load(stream)
    except FileNotFoundError:
        UI.vprint(0, "WARNING: Legacy elevation cache has no DEM signature:", filename)
        if dem._strict_custom:
            # Older GSI caches could contain the NoData sentinel.
            with open(filename, "rb") as stream:
                while True:
                    values = numpy.fromfile(stream, dtype=numpy.float32, count=1048576)
                    if not values.size:
                        break
                    if not numpy.isfinite(values).all() or (values == dem.nodata).any():
                        return False
        return True
    except (OSError, ValueError):
        return False
    if not isinstance(signature, dict) or not isinstance(signature.get("raster"), dict):
        return False
    # Build transactions restore .alt with shutil.copy2, which keeps size and
    # mtime_ns but not the inode, so the inode is not part of cache identity.
    def raster_identity(raster_stamp):
        return {key: raster_stamp.get(key) for key in ("size", "mtime_ns")}

    return signature.get("dem") == dem.raster_signature() and raster_identity(
        signature["raster"]
    ) == raster_identity(stamp)


def _run_triangle4xp(command):
    if UI.is_cancel_requested():
        return
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as process:
        lines = queue.Queue()
        eof = object()

        def read_output():
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(eof)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        output_closed = False
        try:
            while not UI.is_cancel_requested():
                try:
                    if output_closed:
                        return process.wait(timeout=0.1)
                    line = lines.get(timeout=0.1)
                    if line is eof:
                        output_closed = True
                    else:
                        print(line.decode("utf-8", errors="replace").rstrip("\r\n"))
                except (queue.Empty, subprocess.TimeoutExpired):
                    continue
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            reader.join()


def build_mesh(tile):
    if not UI.is_building_all:
        UI.initialize_build_log(tile.build_dir, tile)
    tile.mesh_retry_count = 0
    tile.original_curvature_tol = tile.curvature_tol
    try:
        return _build_mesh(tile)
    finally:
        # Keep subsequent GUI operations usable after an unexpected worker
        # exception.
        UI.is_working = 0
        if hasattr(tile, "original_curvature_tol"):
            tile.curvature_tol = tile.original_curvature_tol
        UI.flush_build_log(tile.build_dir)

def _build_mesh(tile):
    if UI.is_working:
        return 0
    UI.is_working = 1
    if not UI.is_building_all and UI.active_cancel_event is None:
        UI.red_flag = False
    VECT.scalx = cos((tile.lat + 0.5) * pi / 180)
    UI.logprint(
        "Step 2 for tile lat=", tile.lat, ", lon=", tile.lon, ": starting."
    )
    UI.vprint(
        0,
        "\nStep 2 : Building mesh for tile "
        + FNAMES.short_latlon(tile.lat, tile.lon)
        + " : \n--------\n",
    )
    UI.progress_bar(1, 0, "Building mesh")
    poly_file = FNAMES.input_poly_file(tile)
    node_file = FNAMES.input_node_file(tile)
    alt_file = FNAMES.alt_file(tile)
    weight_file = FNAMES.weight_file(tile)
    if not os.path.isfile(node_file):
        UI.exit_message_and_bottom_line("\nERROR: Could not find ", node_file)
        return 0
    if not tile.iterate and not os.path.isfile(poly_file):
        UI.exit_message_and_bottom_line("\nERROR: Could not find ", poly_file)
        return 0
    if not tile.iterate:
        if not os.path.isfile(alt_file):
            UI.exit_message_and_bottom_line(
                "\nERROR: Could not find",
                alt_file,
                ". You must run Step 1 first.",
            )
            return 0
        try:
            fill_nodata = tile.fill_nodata or "to zero"
            source = tile.custom_dem.split(";", 1)[0] if tile.custom_dem else ""
            tile.dem = DEM.DEM(
                tile.lat, tile.lon, source, fill_nodata, info_only=True
            )
            tile.dem.check_mesh_extent()
            if not _cached_alt_matches(alt_file, tile.dem):
                UI.exit_message_and_bottom_line(
                    "\nERROR: Cached raster elevation does not match the ",
                    "current custom DEM specs.\n       You must run Step 1 ",
                    "and Step 2 with the same elevation base.",
                )
                return 0
        except DEM.DEMError as e:
            UI.exit_message_and_bottom_line("\nERROR:", str(e))
            return 0
        except Exception as e:
            print(e)
            UI.exit_message_and_bottom_line(
                "\nERROR: Could not determine the appropriate source. Please ",
                "check your custom_dem entry.",
            )
            return 0
    else:
        try:
            sources = tile.custom_dem.split(";") if tile.custom_dem else [""]
            if len(sources) > 1 and tile.iterate >= len(sources):
                UI.exit_message_and_bottom_line(
                    "\nERROR: custom_dem has fewer sources than iterate index.",
                    " Please check your custom_dem entry.",
                )
                return 0
            source = sources[tile.iterate] if len(sources) > 1 else sources[0]
            tile.dem = DEM.DEM(
                tile.lat, tile.lon, source, fill_nodata=False, info_only=True
            )
            if tile.dem._strict_custom:
                tile.dem._mesh_fill_nodata = tile.fill_nodata or "to zero"
            tile.dem.check_mesh_extent()
            if not _cached_alt_matches(alt_file, tile.dem):
                tile.dem = DEM.DEM(
                    tile.lat,
                    tile.lon,
                    source,
                    fill_nodata=tile.dem._mesh_fill_nodata,
                    info_only=False,
                )
                tile.dem.write_to_file(FNAMES.alt_file(tile))
        except DEM.DEMError as e:
            UI.exit_message_and_bottom_line("\nERROR:", str(e))
            return 0
        except Exception as e:
            print(e)
            UI.exit_message_and_bottom_line(
                "\nERROR: Could not determine the appropriate source. Please ",
                "check your custom_dem entry.",
            )
            return 0
    try:
        f = open(node_file, "r")
        input_nodes = int(f.readline().split()[0])
        f.close()
    except:
        UI.exit_message_and_bottom_line("\nERROR: In reading ", node_file)
        return 0

    timer = time.time()
    tri_verbosity = "Q" if UI.verbosity <= 1 else "V"
    output_poly = "P" if UI.cleaning_level else ""
    do_refine = "r" if tile.iterate else "A"
    try:
        max_tris = float(tile.limit_tris) * 1e6
    except:
        UI.vprint(1, "   Warning : limit_tris wrongly set, defaults to 5M.")
        max_tris = 5e6
    if max_tris <= 0 or max_tris >= 5e7:
        max_tris = 5e6
    max_steiner = max_tris / 1.9 - input_nodes
    max_steiner = max(max_steiner, 2e4)

    limit_tris = "S" + str(max_steiner)
    def make_tri_option(min_angle):
        return (
            "-pq" + "{:.9g}".format(min_angle) + do_refine +
            "uYB" + tri_verbosity + output_poly + limit_tris
        )

    Tri_option = make_tri_option(tile.min_angle)

    weight_array = numpy.ones((1001, 1001), dtype=numpy.float32)
    weight_map_result = build_curv_tol_weight_map(tile, weight_array)
    if weight_map_result == OSM.OSM_FAILED:
        return 0
    mesh_degraded = weight_map_result == OSM.OSM_DEGRADED
    weight_array.tofile(weight_file)
    del weight_array

    # Hack
    # Better meshes by not modifying curv_tol but having limit_tris set
    # tu a reasonable value.
    #curv_tol_scaling = sqrt(tile.dem.nxdem / (3601 * (tile.dem.x1 - tile.dem.x0))
    #)

    mesh_cmd = [
        Triangle4XP_cmd.strip(),
        Tri_option.strip(),
        "{:.9g}".format(GEO.lon_to_m(tile.lat)),
        "{:.9g}".format(GEO.lat_to_m),
        "{:n}".format(tile.dem.nxdem),
        "{:n}".format(tile.dem.nydem),
        "{:.9g}".format(tile.dem.x0),
        "{:.9g}".format(tile.dem.y0),
        "{:.9g}".format(tile.dem.x1),
        "{:.9g}".format(tile.dem.y1),
        "{:.9g}".format(tile.dem.nodata),
        "{:.9g}".format(tile.curvature_tol),
        alt_file,
        weight_file,
        poly_file,
    ]

    del tile.dem  # for machines with not much RAM, we do not need it anymore
    tile.dem = None
    UI.vprint(1, "-> Start of the mesh algorithm Triangle4XP.")
    UI.vprint(2, "   Mesh command:", " ".join(mesh_cmd))
    returncode = _run_triangle4xp(mesh_cmd)
    if returncode is None or UI.is_cancel_requested():
        UI.exit_message_and_bottom_line()
        return 0
    if returncode:
        UI.vprint(
            0,
            "\nWARNING: Triangle4XP could not achieve the requested quality ",
            "(min_angle), most probably due to an uncatched OSM error.\n",
            "It will be tempted now with no angle constraint ",
            "(i.e. min_angle=0).",
        )
        mesh_cmd[1] = make_tri_option(0)
        returncode = _run_triangle4xp(mesh_cmd)
        if returncode is None or UI.is_cancel_requested():
            UI.exit_message_and_bottom_line()
            return 0
        if returncode:
            UI.exit_message_and_bottom_line(
                "\nERROR: Triangle4XP really couldn't make it !\n\n",
                "If the reason is not due to the limited amount of ",
                "RAM please\n",
                "file a bug including the .node and .poly files that you\n",
                "will find in ",
                str(tile.build_dir),
                ".\n",
            )
            return 0

    if UI.is_cancel_requested():
        UI.exit_message_and_bottom_line()
        return 0

    vertices, tri_rows = post_process_nodes_altitudes(tile)

    if UI.is_cancel_requested():
        UI.exit_message_and_bottom_line()
        return 0

    nbr_vert = len(vertices) // 6
    if nbr_vert > 900000:
        UI.vprint(
            0,
            "WARNING: Mesh node count ({:,}) is high; the final DSF "
            "point-pool budget is evaluated after DSF construction.".format(nbr_vert),
        )

    if not write_mesh_file(tile, vertices, tri_rows):
        UI.exit_message_and_bottom_line("\nERROR: Could not write final mesh file.")
        return 0
    #
    if UI.cleaning_level:
        try:
            os.remove(FNAMES.weight_file(tile))
        except:
            pass
        try:
            os.remove(FNAMES.output_node_file(tile))
        except:
            pass
        try:
            os.remove(FNAMES.output_ele_file(tile))
        except:
            pass
    if UI.cleaning_level > 2:
        try:
            os.remove(FNAMES.alt_file(tile))
        except:
            pass
        try:
            os.remove(alt_file + ".json")
        except OSError:
            pass
        try:
            os.remove(FNAMES.input_node_file(tile))
        except:
            pass
        try:
            os.remove(FNAMES.input_poly_file(tile))
        except:
            pass

    UI.timings_and_bottom_line(timer)
    UI.logprint(
        "Step 2 for tile lat=", tile.lat, ", lon=", tile.lon, ": normal exit."
    )
    return OSM.OSM_DEGRADED if mesh_degraded else OSM.OSM_COMPLETE


################################################################################
def sort_mesh(tile):
    if UI.is_working:
        return 0
    UI.is_working = 1
    UI.red_flag = False
    mesh_file = FNAMES.mesh_file(tile.build_dir, tile.lat, tile.lon)
    if not os.path.isfile(mesh_file):
        UI.exit_message_and_bottom_line("\nERROR: Could not find ", mesh_file)
        return 0
    
    UI.vprint(1, "-> Reorganizing mesh triangles (Native Python/NumPy).")
    timer = time.time()
    
    try:
        with open(mesh_file, "r") as f:
            lines = f.readlines()
        
        header = lines[:4]
        ptr = 4
        
        # Nodes
        # Nodes
        nbr_nodes = int(float(lines[ptr].split()[0]))
        ptr += 1
        nodes_data = [l.strip() for l in lines[ptr : ptr + nbr_nodes]]
        ptr += nbr_nodes

        # Skip to Normals
        while ptr < len(lines) and "Normals" not in lines[ptr]:
            ptr += 1
        ptr += 1
        nbr_norms = int(float(lines[ptr].split()[0]))
        ptr += 1
        norms_data = [l.strip() for l in lines[ptr : ptr + nbr_norms]]
        ptr += nbr_norms

        # Skip to Triangles
        while ptr < len(lines) and "Triangles" not in lines[ptr]:
            ptr += 1
        ptr += 1
        nbr_tris = int(float(lines[ptr].split()[0]))
        ptr += 1
        # tris_data: v1, v2, v3, attr (4 columns)
        tris_list = [l.split()[:4] for l in lines[ptr : ptr + nbr_tris]]
        tris_data = numpy.array(tris_list, dtype=float).astype(int)

        # Sort triangles by attribute (column index 3)
        sorted_indices = numpy.argsort(tris_data[:, 3])
        sorted_tris = tris_data[sorted_indices]

        # Write back (MeshVersionFormatted 2)
        with open(mesh_file, "w") as f:
            f.write("MeshVersionFormatted 2\n")
            f.write("Dimension 3\n\n")
            f.write("Vertices\n")
            f.write(f"{nbr_nodes}\n")
            for line in nodes_data:
                f.write(line + "\n")
            f.write("\nNormals\n")
            f.write(f"{nbr_norms}\n")
            for line in norms_data:
                f.write(line + "\n")
            f.write("\nTriangles\n")
            f.write(f"{nbr_tris}\n")
            for i in range(nbr_tris):
                # Triangles format: v1 v2 v3 attr
                f.write(f"{sorted_tris[i,0]} {sorted_tris[i,1]} {sorted_tris[i,2]} {sorted_tris[i,3]}\n")
            
    except Exception as e:
        UI.vprint(1, f"   WARNING: Native sorting failed ({e}), skipping. Scenery might be slightly larger.")
        return 0

    UI.timings_and_bottom_line(timer)
    UI.logprint(
        "Native Python Moulinette applied for tile lat=",
        tile.lat,
        ", lon=",
        tile.lon,
        " and ZL",
        tile.default_zl,
    )
    return 1


################################################################################
def triangulate(name, path_to_Ortho4XP_dir):
    Tri_option = " -pAYPQ "
    mesh_cmd = [
        os.path.join(path_to_Ortho4XP_dir, triangle_cmd).strip(),
        Tri_option.strip(),
        name + ".poly",
    ]
    fingers_crossed = subprocess.Popen(
        mesh_cmd, stdout=subprocess.PIPE, bufsize=0
    )
    while True:
        line = fingers_crossed.stdout.readline()
        if not line:
            break
        else:
            print(line.decode("utf-8")[:-1])
    fingers_crossed.poll()
    if fingers_crossed.returncode:
        print("\nERROR: triangle crashed, check osm mask data.\n")
        return 0
    return 1


##############################################################################
def read_mesh_file(mesh_file):
    
    f = open(mesh_file,"r")
    mesh_version = float(f.readline().strip().split()[-1])
    
    # skip 3 lines 
    for i in range(3):
        f.readline()
    
    nbr_nodes = int(float(f.readline()))
    node_coords = numpy.zeros(5 * nbr_nodes)
    
    # read positions
    for i in range(nbr_nodes):
        node_coords[5 * i : 5 * i + 3] = [
            float(x) for x in f.readline().split()[:3]
        ]
    # altitutes are encoded in .mesh files with a 100000 scaling factor
    node_coords[2::5] *= 100000
    
    # skip 3 lines
    for i in range(3):
        f.readline()
    
    # read normals
    for i in range(nbr_nodes):
        node_coords[5 * i + 3 : 5 * i + 5] = [
            float(x) for x in f.readline().split()[:2]
        ]
    
    # skip 2 lines
    for i in range(0, 2): 
        f.readline()
 
    # read nbr of tris
    nbr_tris = int(float(f.readline()))      

    tri_idx  = numpy.zeros(3 * nbr_tris, dtype = numpy.uint32)
    tri_types = numpy.zeros(nbr_tris, dtype = numpy.uint32)
    for i in range(nbr_tris):
        (n1, n2, n3, t) = [
            int(float(x)) - 1 for x in f.readline().split()[:4]
        ]
        tri_idx[3 * i: 3 * i + 3] = (n1, n2, n3)
        tri_types[i] = t + 1
    f.close()

    return (mesh_version, nbr_nodes, node_coords, nbr_tris, tri_idx, tri_types)
##############################################################################
