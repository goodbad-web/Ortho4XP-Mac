import ast
import os
import re
import sys
from math import ceil
import tkinter as tk
import tkinter.ttk as ttk
from tkinter import RIDGE, N, S, E, W, filedialog, messagebox
import O4_File_Names as FNAMES
import O4_UI_Utils as UI
import O4_DEM_Utils as DEM
import O4_OSM_Utils as OSM
import O4_Vector_Map as VMAP
import O4_Imagery_Utils as IMG
import O4_Tile_Utils as TILE
import O4_Overlay_Utils as OVL
import O4_DSF_Budget as DSF_BUDGET


cfg_vars = {
    # App
    "verbosity": {
        "module": "UI",
        "type": int,
        "default": 1,
        "values": (0, 1, 2, 3),
        "hint": 
"Verbosity determines the amount of information about the whole process which \
is printed on screen.  Critical errors, if any, are reported in all states as \
well as in the Log. Values above 1 are probably only useful for for debug \
purposes.",
    },
    "cleaning_level": {
        "module": "UI",
        "type": int,
        "default": 1,
        "values": (0, 1, 2, 3),
        "hint": 
"Determines which temporary files are removed. Level 3 erases everything \
except the config and what is needed for X-Plane; Level 2 erases everything \
except what is needed to redo the current step only; Level 1 allows you to \
redo any prior step; Level 0 keeps every single file.",
    },
    "overpass_server_choice": {
        "module": "OSM",
        "type": str,
        "default": "random",
        "values": ["random"] + sorted(OSM.overpass_servers.keys()),
        "hint": 
"The (country) of the Overpass OSM server used to grab vector data. It can be \
modified on the fly (as all _Application_ variables) in case of problem with \
a particular server.",
    },
    "osm_download_failure_policy": {
        "module": "OSM",
        "type": str,
        "default": "abort",
        "values": ("abort", "continue_degraded", "prompt"),
        "short_name": "OSM failure policy",
        "short_name_japanese": "OSM失敗時の動作",
        "hint": (
            "What to do when OSM vector data cannot be downloaded after all "
            "retries. Stop tile is safest; Continue as degraded keeps failed "
            "layers out of a staging-only build; Ask per tile prompts in the GUI."
        ),
    },
    "skip_downloads": {
        "module": "TILE",
        "type": bool,
        "default": False,
        "hint": "Will only build the DSF and TER files but not the textures (neither download nor convert). This could be useful in cases where imagery cannot be shared.",
    },
    "skip_converts": {
        "module": "TILE",
        "type": bool,
        "default": False,
        "hint": "Imagery will be downloaded but not converted from jpg to dds. Some user prefer to postprocess imagery with third party softwares prior to the dds conversion. In that case Step 3 needs to be run a second time after the retouch work.",
    },
    "max_convert_slots": {
        "module": "TILE",
        "type": int,
        "default": os.cpu_count() if os.cpu_count() else (8 if "dar" in sys.platform else 4),
        "values": (1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32),
        "hint": "Number of parallel threads for dds conversion. Should be mainly dictated by the number of cores in your CPU.",
    },
    "max_download_slots": {
        "module": "TILE",
        "type": int,
        "default": 8 if "dar" in sys.platform else 4,
        "values": (1, 2, 4, 8, 16, 32, 64, 128),
        "hint": "Number of parallel threads for texture downloading. Should be dictated by your bandwidth and the server tolerance.",
    },
    "enable_streaming_conversion": {
        "module": "TILE",
        "type": bool,
        "default": False,
        "short_name": "Streaming conversion",
        "short_name_japanese": "ストリーミング変換",
        "hint": "Start DDS conversion as each imagery download completes instead of waiting for all downloads. The legacy barrier remains available while this feature is validated.\n\n日本語: すべての画像ダウンロードを待たず、完了した画像からDDS変換を開始します。検証中は旧経路へ戻せます。",
    },
    "conversion_queue_size": {
        "module": "TILE",
        "type": int,
        "default": 0,
        "short_name": "Conversion queue",
        "short_name_japanese": "変換キュー上限",
        "hint": "Bounded conversion queue size. Zero selects an automatic value based on max_convert_slots.",
    },
    "gpu_batch_size": {
        "module": "TILE",
        "type": int,
        "default": 0,
        "short_name": "GPU batch size",
        "short_name_japanese": "GPUバッチサイズ",
        "hint": "GPU batch item limit. Zero keeps the backend-specific safe default.",
    },
    "gpu_dds_workers": {
        "module": "TILE",
        "type": int,
        "default": 8,
        "values": tuple(range(1, 13)),
        "short_name": "GPU DDS workers",
        "short_name_japanese": "GPU DDS worker数",
        "hint": "Number of bounded concurrent DDS conversions inside the resident ASHelper process. M5 Max starts at 8; tune between 4 and 12 using the performance metrics.",
    },
    "gpu_batch_wait_ms": {
        "module": "TILE",
        "type": int,
        "default": 50,
        "short_name": "GPU batch wait ms",
        "short_name_japanese": "GPUバッチ待ち時間(ms)",
        "hint": "Maximum wait before flushing a partially filled GPU batch.",
    },
    "enable_shared_memory_handoff": {
        "module": "TILE",
        "type": bool,
        "default": False,
        "short_name": "Shared-memory handoff",
        "short_name_japanese": "共有メモリ受け渡し",
        "hint": "Experimental: hand off eligible RGB8 imagery and DDS output through bounded shared memory. SSD cache and transaction activation remain the source of truth.\n\n日本語: 対応するRGB8画像とDDS出力を上限付き共有メモリで受け渡します。SSDキャッシュとtransactionの有効化が正本です。",
    },
    "shared_memory_budget_gb": {
        "module": "TILE",
        "type": int,
        "default": 0,
        "values": (0, 2, 4, 8, 16, 32, 64),
        "short_name": "Shared-memory budget (GiB)",
        "short_name_japanese": "共有メモリ予算(GiB)",
        "hint": "Shared-memory budget per tile. Zero selects eight percent of physical memory, clamped to 2--8 GiB.",
    },
    "enable_parallel_overlay": {
        "module": "TILE",
        "type": bool,
        "default": False,
        "short_name": "Parallel overlay",
        "short_name_japanese": "overlay並列",
        "hint": "Experimental: run overlay extraction in an isolated worker. Disabled by default.",
    },
    "max_parallel_tiles": {
        "module": "TILE",
        "type": int,
        "default": 1,
        "short_name": "Parallel tiles",
        "short_name_japanese": "タイル並列数",
        "hint": "Experimental tile concurrency. One is the safe default; two is the initial opt-in limit.",
    },
    "check_tms_response": {
        "module": "IMG",
        "type": bool,
        "default": True,
        "hint": "When set, internal server errors (HTTP [500] and the likes) yields new requests, if not a white texture is used in place.",
    },
    "http_timeout": {
        "module": "IMG",
        "type": float,
        "default": 10,
        "hint": "Delay before we decide that a http request is timed out.",
    },
    "max_connect_retries": {
        "module": "IMG",
        "type": int,
        "default": 5,
        "hint": "How much times do we try again after a failed connection for imagery request. Only used if check_tms_response is set to True.",
    },
    "max_baddata_retries": {
        "module": "IMG",
        "type": int,
        "default": 5,
        "hint": "How much times do we try again after an internal server error for an imagery request. Only used if check_tms_response is set to True.",
    },
    "dds_converter": {
        "module": "UI",
        "type": str,
        "default": "nvcompress",
        "values": ("nvcompress", "TextureConverter", "magick"),
        "hint": "The tool used to convert orthophotos to DDS. nvcompress is standard and is the only tool that supports BC7 here; TextureConverter is for Apple Silicon Metal acceleration, and magick is a fallback.",
    },
    "dds_format": {
        "module": "UI",
        "type": str,
        "default": "BC3",
        "values": ("AUTO", "BC1", "BC3", "BC7"),
        "hint": "The texture compression format. AUTO selects BC1 (DXT1) for fully opaque images and BC3 (DXT5) when alpha is present. BC7 is only supported when the DDS converter is nvcompress.",
    },
    "imagery_cache_format": {
        "module": "IMG",
        "type": str,
        "default": "jpg",
        "values": ("jpg", "webp"),
        "short_name": "Imagery cache",
        "short_name_japanese": "画像キャッシュ",
        "hint": "Format used only for new Orthophotos cache files. Existing JPEG files remain usable and are never converted automatically. WebP is decoded to PNG before DDS conversion.\n\n日本語: 新規のOrthophotosキャッシュだけに使う形式です。既存JPEGはそのまま利用し、自動変換しません。WebPはDDS変換前にPNGへデコードします。",
    },
    "imagery_cache_quality": {
        "module": "IMG",
        "type": str,
        "default": "",
        "short_name": "WebP quality",
        "short_name_japanese": "WebP品質",
        "hint": "Required when Imagery cache is WebP. Enter an integer from 80 to 100.\n\n日本語: 画像キャッシュがWebPの場合は必須です。80〜100の整数を入力してください。",
    },
    "upscale_scope": {
        "module": "IMG",
        "type": str,
        "default": "all",
        "values": ("none", "all", "airport"),
        "short_name": "Upscale Scope",
        "short_name_japanese": "アップスケール範囲",
        "hint": "Select which textures use the selected 2x upscale backend. 'airport' uses explicit airport high-resolution texture metadata; missing airport data safely disables upscaling.\n\n日本語: 選択した2倍アップスケール方式を適用するテクスチャ範囲です。「airport」は空港由来の高解像度テクスチャだけを対象にし、空港データがない場合は安全のため拡大を無効にします。",
    },
    "use_gpu_acceleration": {
        "module": "UI",
        "type": bool,
        "default": True,
        "hint": "Use Apple Silicon GPU (Metal) for DDS texture conversion. Dramatically reduces CPU load and increases speed on M1/M2/M3 Mac.",
    },
    "upscale_backend": {
        "module": "IMG",
        "type": str,
        "default": "metalfx_spatial",
        "values": ("none", "ci_lanczos", "metalfx_spatial", "tensorops"),
        "short_name": "Upscale Backend",
        "short_name_japanese": "アップスケール方式",
        "hint": "Select the 2x orthophoto upscaling backend. New or missing settings use MetalFX Spatial by default; existing explicit settings are preserved. Core Image Lanczos is the compatibility path; TensorOps uses an external FP8SR pack on macOS 27 or newer and falls back to MetalFX Spatial, then Core Image Lanczos, when required.\n\n日本語: オルソフォトの2倍拡大バックエンドを選択します。新規または未設定の場合はMetalFX Spatialを既定値として使い、既存の明示設定は保持します。Core Image Lanczosは互換経路、TensorOpsはmacOS 27以降で外部FP8SRパックを使い、必要時はMetalFX Spatial、さらにCore Image Lanczosの順にフォールバックします。",
    },
    "fp8_model_path": {
        "module": "IMG",
        "type": str,
        "default": "",
        "short_name": "FP8SR Model Pack",
        "short_name_japanese": "FP8SRモデルパック",
        "hint": "Path to an external FP8SR pack used by FP8 TensorOps. The pack must contain manifest.json and is never bundled with Ortho4XP.\n\n日本語: FP8 TensorOpsで使用する外部FP8SRパックのパスです。パックにはmanifest.jsonが必要で、Ortho4XP本体には同梱しません。",
    },
    # Kept only so existing global and tile config files can be migrated. They
    # are intentionally not included in any visible config-variable list.
    "use_lanczos_upscale": {
        "module": "IMG",
        "type": bool,
        "default": False,
        "hint": "Deprecated compatibility key. Use upscale_backend=ci_lanczos for the existing Core Image Lanczos filter.",
    },
    "use_neural_upscale": {
        "module": "IMG",
        "type": bool,
        "default": False,
        "hint": "Deprecated compatibility key. Use upscale_backend=ci_lanczos for the existing Core Image Lanczos filter; this key never enabled Neural Engine inference.",
    },
    "use_gpu_for_masks": {
        "module": "UI",
        "type": bool,
        "default": False,
        "hint": "Use Apple Silicon GPU (OpenCL / cv2.UMat) for drawing and blurring water masks. Dramatically speeds up the masking step on Apple Silicon Mac.",
    },
    "use_gpu_for_color_filters": {
        "module": "UI",
        "type": bool,
        "default": False,
        "hint": "Use Apple Silicon GPU (OpenCL / cv2.UMat) for texture color transformation. Speed up the color correction step in Step 3.",
    },
    "use_gpu_for_dem_smoothing": {
        "module": "UI",
        "type": bool,
        "default": False,
        "hint": "Use Apple Silicon GPU (OpenCL / cv2.UMat) for smoothing DEM raster elevation data. Dramatically speeds up Step 2 mesh prep.",
    },
    "ovl_exclude_pol": {
        "module": "OVL",
        "type": list,
        "default": [0],
        "hint": 'Indices of polygon types which one would like to left aside in the extraction of overlays. The list of these indices in front of their name can be obtained by running the "extract overlay" process with verbosity = 2 (skip facades that can be numerous) or 3. Index 0 corresponds to beaches in Global and HD sceneries. Strings can be used in places of indices, in that case any polygon_def that contains that string is excluded, and the string can begin with a ! to invert the matching. As an exmaple, ["!.for"] would exclude everything but forests.',
    },
    "ovl_exclude_net": {
        "module": "OVL",
        "type": list,
        "default": [],
        "hint": "Indices of road types which one would like to left aside in the extraction of overlays. The list of these indices is can be in the roads.net file within X-Plane Resources, but some sceneries use their own corresponding net definition file. Powerlines have index 22001 in XP11 roads.net default file.",
    },
    "custom_scenery_dir": {
        "type": str,
        "default": "",
        "hint": 'Your X-Plane Custom Scenery. Used only for "1-click" creation (or deletion) of symbolic links from Ortho4XP tiles to there.',
    },
    "custom_overlay_src": {
        "module": "OVL",
        "type": str,
        "default": "",
        "hint": "The directory containing the sceneries with the overlays you would like to extract. You need to select the level of directory just _ABOVE_ Earth nav data.",
    },
    "muxp_folder": {
        "type": str,
        "default": "MUXP",
        "short_name": "MUXP folder",
        "short_name_japanese": "MUXPフォルダ",
        "hint": "Project-relative folder searched recursively for .muxp files. The default is MUXP/.",
    },
    "muxp_enabled": {
        "type": bool,
        "default": False,
        "short_name": "Enable MUXP",
        "short_name_japanese": "MUXPを有効化",
        "hint": "Apply matching MUXP files to this tile during Build Imagery/DSF and Build All. Disabled by default.",
    },
    "muxp_allow_side_effects": {
        "type": bool,
        "default": False,
        "short_name": "MUXP side effects",
        "short_name_japanese": "MUXP副作用を許可",
        "hint": "Allow MUXP commands that write external apt.dat or OBJ files. Use only when explicitly intended.",
    },
    # Vector
    "apt_smoothing_pix": {
        "type": int,
        "default": 8,
        "hint": "How much gaussian blur is applied to the elevation raster for the look up of altitude over airports. Unit is the evelation raster pixel size.",
    },
    "road_level": {
        "type": int,
        "default": 1,
        "values": (0, 1, 2, 3, 4, 5),
        "hint": 'Allows to level the mesh along roads and railways. Zero means nothing such is included; "1" looks for banking ways among motorways, primary and secondary roads and railway tracks; "2" adds tertiary roads; "3" brings residential and unclassified roads; "4" takes service roads, and 5 finishes with tracks. Purge the small_roads.osm cached data if you change your mind in between the levels 2-5.',
    },
    "road_banking_limit": {
        "type": float,
        "default": 0.5,
        "hint": "How much sloped does a roads need to be to be in order to be included in the mesh levelling process. The value is in meters, measuring the height difference between a point in the center of a road node and its closest point on the side of the road.",
    },
    "lane_width": {
        "type": float,
        "default": 4,
        "hint": "With (in meters) to be used for buffering that part of the road network that requires levelling.",
    },
    "max_levelled_segs": {
        "type": int,
        "default": 200000,
        "hint": "This limits the total number of roads segments included for mesh levelling, in order to keep triangle count under control in case of abundant OSM data.",
    },
    "water_simplification": {
        "type": float,
        "default": 0,
        "hint": "In case the OSM data for water areas would become too large, this parameter (in meter) can be used for node simplification.",
    },
    "min_area": {
        "type": float,
        "default": 0.001,
        "hint": "Minimum area (in km^2) a water patch needs to be in order to be included in the mesh as such. Contiguous water patches are merged before area computation.",
    },
    "max_area": {
        "type": float,
        "default": 200,
        "hint": "Any water patch larger than this quantity (in km^2) will be masked like the sea.",
    },
    "clean_bad_geometries": {
        "type": bool,
        "default": True,
        "hint": "When set, all OSM geometries are checked for self-intersection and merged between themselves in case of overlapping, allowing (hopefully!) to go around most OSM errors. This is computationally expensive, especially in places where OSM road/water data is detailed, and this is the reason for this switch, but if you are not in a hurry it is probably wise leaving it always activated.",
    },
    "mesh_zl": {
        "type": int,
        "default": 19,
        "values": (16, 17, 18, 19, 20),
        "hint": "The mesh will be preprocessed to accept later any combination of imageries up to and including a zoomlevel equal to mesh_zl. Lower value could save a few tens of thousands triangles, but put a limitation on the maximum allowed imagery zoomlevel.",
    },
    # Mesh
    "curvature_tol": {
        "type": float,
        "default": 2,
        "hint": "This parameter is intrinsically linked the mesh final density. Mesh refinement is mostly based on curvature computations on the elevation data (the exact decision rule can be found in _ triunsuitable() _ in Utils/Triangle4XP.c). A higher curvature tolerance yields fewer triangles.",
    },
    "apt_curv_tol": {
        "type": float,
        "default": 0.5,
        "hint": "If smaller, it supersedes curvature_tol over airports neighbourhoods.",
    },
    "apt_curv_ext": {
        "type": float,
        "default": 0.5,
        "hint": "Extent (in km) around the airports where apt_curv_tol applies.",
    },
    "coast_curv_tol": {
        "type": float,
        "default": 1,
        "hint": "If smaller, it supersedes curvature_tol along the coastline.",
    },
    "coast_curv_ext": {
        "type": float,
        "default": 0.5,
        "hint": "Extent (in km) around the coastline where coast_curv_tol applies.",
    },
    "limit_tris": {
        "type": float,
        "default": 3,
        "hint": "If non zero, approx upper bound _in millions_ on the number of final triangles in the mesh. Note: When 0 we impose a hard limit of 5M, to keep X-Plane comfortable. For high resolution DEMS you _should_ use it.",
    },
    "min_angle": {
        "type": float,
        "default": 10,
        "hint": "The mesh algorithm will try to not have mesh triangles with (smallest for water / second smallest for regular land) angle less than the value (in deg) of min_angle.",
    },
    "sea_smoothing_mode": {
        "type": str,
        "default": "zero",
        "values": ["zero", "mean", "none"],
        "hint": "Zero means that all nodes of sea triangles are set to zero elevation. With mean, some kind of smoothing occurs (triangles are levelled one at a time to their mean elevation), None (a value mostly appropriate for DEM resolution of 10m and less), positive altitudes of sea nodes are kept intact, only negative ones are brought back to zero, this avoids to create unrealistic vertical cliffs if the coastline vector data was lower res.",
    },
    "water_smoothing": {
        "type": int,
        "default": 10,
        "hint": "Number of smoothing passes over all inland water triangles (sequentially set to their mean elevation).",
    },
    "iterate": {
        "type": int,
        "default": 0,
        "hint": "Allows to refine a mesh using higher resolution elevation data of local scope only (requires Gdal), typically LIDAR data. Having an iterate number is handy to go backward one step when some choice of parameters needs to be revised. REQUIRES cleaning_level=0.",
    },
    # Masks
    "mask_zl": {
        "type": int,
        "default": 14,
        "values": (14, 15, 16),
        "hint": "The zoomlevel at which the (sea) water masks are built. Masks are used for alpha channel, and this channel usually requires less resolution than the RGB ones, the reason for this (VRAM saving) parameter. If the coastline and elevation data are very detailed, it might be interesting to lift this parameter up so that the masks can reproduce this complexity.",
    },
    "masks_width": {
        "type": list,
        "default": 100,
        "hint": "Maximum extent of the masks perpendicularly to the coastline (rough definition). NOTE: The value is now in meters, it used to be in ZL14 pixel size in earlier verions, the scale is roughly one to ten between both.",
    },
    "masking_mode": {
        "type": str,
        "default": "sand",
        "values": ["sand", "rocks", "3steps"],
        "hint": 'A selection of three tentative masking algorithms (still looking for the Holy Grail...). The first two (sand and rocks) requires masks_width to be a single value; the third one (3steps) requires a list of the form [a,b,c] for masks width: "a" is the length in meters of a first transition from plain imagery at the shoreline towards ratio_water transparency, "b" is the second extent zone where transparency level is kept constant equal to ratio_water, and "c" is the last extent where the masks eventually fade to nothing. The transition with rocks is more abrupt than with sand.',
    },
    "use_masks_for_inland": {
        "type": bool,
        "default": False,
        "hint": "Will use masks for the inland water (lakes, rivers, etc) too, instead of the default constant transparency level determined by ratio_water. This is VRAM expensive and presumably not really worth the price.",
    },
    "imprint_masks_to_dds": {
        "type": bool,
        "default": True,
        "hint": "Will apply masking directly to dds textures (at the Build Imagery/DSF step) rather than using external png files. This doubles the file size of masked textures (dxt5 vs dxt1) but reduce the overall VRAM footprint (a matter of choice!)",
    },
    "distance_masks_too": {
        "type": bool,
        "default": False,
        "hint": "This will additionally build distance to coastline masks that \
are used in Step 3 in order to improve the bathymetric profile (otherwise too \
low res) and avoid steep walls close to piers or rocks. Masks_zl should not be \
too low to grab these details.",
    },
    "masks_use_DEM_too": {
        "type": bool,
        "default": False,
        "hint": "If you have acces to high resolutions DEMs (really shines with 5m or lower), you can use the elevation in addition to the vector data in order to draw masks with higher precision. If the DEM is not high res, this option will yield unpleasant pixellisation.",
    },
    "masks_custom_extent": {
        "type": str,
        "default": "",
        "hint": 'Yet another tentative to draw masks with maximizing the use of the good imagery part. Requires to draw (JOSM) the "good imagery" threshold first, but it could be one order of magnitude faster to do compared to hand tweaking the masks and the imageries one by one.',
    },
    # DSF/Imagery
    "default_website": {"type": str, "default": "", "hint": ""},
    "default_zl": {"type": int, "default": 16, "hint": ""},
    "zone_list": {"type": list, "default": [], "hint": ""},
    "cover_airports_with_highres": {
        "type": str,
        "default": "False",
        "values": ("False", "True", "ICAO", "Existing"),
        "hint": 'When set, textures above airports will be upgraded to a higher zoomlevel, the imagery being the same as the one they would otherwise receive. Can be limited to airports with an ICAO code for tiles with so many airports. Exceptional: use "Existing" to (try to) derive custom zl zones from the textures directory of an existing tile.',
        "short_name": "high_zl_airports",
    },
    "cover_extent": {
        "type": float,
        "default": 1,
        "hint": "The extent (in km) past the airport boundary taken into account for higher ZL. Note that for VRAM efficiency higher ZL textures are fully used on their whole extent as soon as part of them are needed.",
    },
    "cover_zl": {
        "type": int,
        "default": 18,
        "hint": "The zoomlevel with which to cover the airports zone when high_zl_airports is set. Note that if the cover_zl is lower than the zoomlevel which would otherwise be applied on a specific zone, the latter is used.",
    },
    "dsf_node_budget": {
        "type": int,
        "default": DSF_BUDGET.DEFAULT_DSF_NODE_BUDGET,
        "short_name": "DSF point budget / DSF予算",
        "hint": "Advisory DSF point-pool budget used by the full-pipeline auto-reduction. It is a project safety threshold, not a hardware capability probe. / 全工程の自動削減に使うDSFポイントプールの目安です。ハードウェア能力の判定値ではありません。",
    },
    "sea_texture_blur": {
        "type": float,
        "default": 0,
        "hint": 'For layers of type "mask" in combined providers imageries, determines the extent (in meters) of the blur radius applied. This allows to smoothen some sea imageries where the wave or reflection pattern was too much present.',
    },
    "water_tech": {
            "type": str,
            "default": "XP11 + bathy",
            "values" : ("XP12", "XP11 + bathy"),
            "hint" : "Water tech type. XP12 uses a new (partly in construction) rendering tech, XP11 + bathy uses a more traditionnal blend. Both allows for 3D water."
    },
    "clamp_land_elevation": {
        "type": bool,
        "default": False,
        "hint": "When True, forces any mesh vertices with negative elevation (below sea level) to exactly 0m. This prevents X-Plane 12 from overriding dry land with seawater in regions like reclaimed land or polders."
    },
    #"add_low_res_sea_ovl": {
    #    "type": bool,
    #    "default": False,
    #    "hint": "Will add an extra texture layer over the sea (with constant alpha channel given by ratio_water as for inland water), based on a low resolution imagery with global coverage. Masks with their full resolution imagery are still being used when present, the final render is a composite of both. The default imagery with code SEA can be changed as any other imagery defined in the Providers directory, it needs to have a max_zl defined and is used at its max_zl.",
    #},
    #"experimental_water": {
    #    "type": int,
    #    "default": 0,
    #    "values": (0, 1, 2, 3),
    #    "hint": 'If non zero, replaces X-Plane water by a custom normal map over low res ortho-imagery (requires XP11 but turns water rendering more XP10 alike). The value 0 corresponds to legacy X-Plane water, 1 replaces it for inland water only, 2 over sea water only, and 3 over both. Values 2 and 3 should always be used in combination with "imprint_masks_to_dds".\n\nThis experimental feature has two strong downsides: 1) the waves are static rather dynamical (would require a plugin to update the normal_map as X-Plane does) and 2) the wave height is no longer weather dependent. On the other hand, waves might have less repetitive patterns and some blinking in water reflections might be improved too; users are welcome to improve the provided water_normal_map.dds (Gimp can be used to edit the mipmaps individually).',
    #},
    "ratio_water": {
        "type": float,
        "default": 0.25,
        "hint": 'Inland water rendering is made of two layers : one bottom layer of "X-Plane water" and one overlay layer of orthophoto with constant level of transparency applied. The parameter ratio_water (values between 0 and 1) determines how much transparency is applied to the orthophoto. At zero, the orthophoto is fully opaque and X-Plane water cannot be seen ; at 1 the orthophoto is fully transparent and only the X-Plane water is seen.',
    },
    "ratio_bathy": {
        "type": float,
        "default": 1.0,
        "hint": 'Bathymetry multiplier for near shore vertices. In the range [0,1].'
    },
    "normal_map_strength": {
        "type": float,
        "default": 1,
        "hint": 'Orthophotos by essence already contain the part of the shading burned in (here by shading we mean the amount of reflected light in the camera direction as a function of the terrain slope, not the shadows). This option allows to tweak the normal coordinates of the mesh in the DSF to avoid "overshading", but it has side effects on the way X-Plane computes scenery shadows. Used to be 0.3 by default in earlier versions, the default is now 1 which means exact normals.},      ',
    },
    "terrain_casts_shadows": {
        "type": bool,
        "default": True,
        "hint": "If unset, the terrain itself will not cast (but still receive!) shadows. This option is only meaningful if scenery shadows are opted for in the X-Plane graphics settings.",
        "short_name": "terrain_casts_shadow",
    },
    "overlay_lod": {
        "type": float,
        "default": 25000,
        "hint": "Distance until which overlay imageries (that is orthophotos over water) are drawn. Lower distances have a positive impact on frame rate and VRAM usage, and IFR flyers will probably need a higher value than VFR ones.",
    },
    "use_decal_on_terrain": {
        "type": bool,
        "default": False,
        "hint": "Terrain files for all but water triangles will contain the maquify_1_green_key.dcl decal directive. The effect is noticeable at very low altitude and helps to overcome the orthophoto blur at such levels. Can be slightly distracting at higher altitude.",
    },
    # Other
    "custom_dem": {
        "type": str,
        "default": "",
        "hint": "Path to an elevation data file to be used instead of the default Viewfinderpanoramas.org ones (J. de Ferranti). The raster must be in geopgraphical coordinates (EPSG:4326) but the extent need not match the tile boundary (requires Gdal). Regions of the tile that are not covered by the raster are mapped to zero altitude (can be useful for high resolution data over islands in particular).     ",
    },
    "fill_nodata": {
        "type": bool,
        "default": True,
        "hint": "When set, the no_data values in the raster will be filled by a nearest neighbour algorithm. If unset, they are turned into zero (can be useful for rasters with no_data over the whole oceanic part or partial LIDAR data).",
    },
    "gsi_dem_storage_format": {
        "type": str,
        "default": "compact_int16",
        "values": ("compact_int16", "float32_legacy"),
        "short_name": "GSI DEM storage",
        "short_name_japanese": "GSI DEM保存形式",
        "hint": "Storage format used by the GSI DEM generator. compact_int16 stores elevations at 0.25 m steps with GeoTIFF scale/offset metadata; float32_legacy preserves the previous Float32 output.",
    },
    "write_build_log": {
        "module": "UI",
        "type": bool,
        "default": False,
        "hint": "When set, a detailed build log (Ortho4XP_build.log) will be written directly inside the tile's build directory upon completion or failure of the build steps.",
    },
    "use_ram_disk": {
        "module": "UI",
        "type": bool,
        "default": False,
        "hint": "Create a macOS RAM disk in memory for the tmp directory to speed up I/O and reduce SSD wear.",
    },
    "ram_disk_size_gb": {
        "module": "UI",
        "type": int,
        "default": 4,
        "values": (4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104),
        "hint": "Size of the RAM disk in Gigabytes (GB).",
    },
    "use_ram_disk_for_orthophotos": {
        "module": "UI",
        "type": bool,
        "default": False,
        "hint": "Optionally handle downloaded imagery (Orthophotos) in the macOS RAM disk. Automatically backs up existing photos and restores them on exit.",
    },
    "build_overlays_in_all_in_one": {
        "type": bool,
        "default": False,
        "hint": "When set, the 'All in one' process will automatically execute overlay extraction (Extract overlays) after building the DSF/Imagery.",
        "short_name": "build_overlays_in_all",
    },
}

legacy_cfg_aliases = {
    "use_lanczos_upscale": "upscale_backend",
    "use_neural_upscale": "upscale_backend",
}


def _unquote_config_value(value):
    value = value.strip()
    # Config files from version <= 1.20 can quote their values.
    if len(value) >= 2 and value[0] in ("'", '"') and value[-1] == value[0]:
        return value[1:-1]
    return value


def _literal_list(value):
    parsed = ast.literal_eval(value)
    if not isinstance(parsed, list):
        raise ValueError("expected a list")
    return parsed


def _parse_config_value(var, value):
    value = _unquote_config_value(value)
    info = cfg_vars[var]
    value_type = info["type"]
    if value_type is bool:
        value = value.strip().lower()
        if value not in ("true", "false"):
            raise ValueError("expected True or False")
        parsed = value == "true"
    elif value_type is list:
        parsed = _literal_list(value)
    else:
        parsed = value_type(value)
    if "values" in info and parsed not in info["values"]:
        raise ValueError(f"expected one of {info['values']}")
    return parsed


def _is_legacy_zone_append(line):
    return re.match(r"zone_list\s*\.", line) is not None


def _legacy_zone_item(line):
    call = ast.parse(line, mode="eval").body
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and isinstance(call.func.value, ast.Name)
        and call.func.value.id == "zone_list"
        and call.func.attr == "append"
        and len(call.args) == 1
        and not call.keywords
    ):
        return ast.literal_eval(call.args[0])
    raise ValueError("expected zone_list.append(<literal>)")


def _legacy_upscale_backend(values):
    """Convert old boolean upscale keys, preferring the newer legacy key."""
    def as_bool(value):
        return value if isinstance(value, bool) else str(value).lower() == "true"

    if "use_lanczos_upscale" in values:
        return "ci_lanczos" if as_bool(values["use_lanczos_upscale"]) else "none"
    if "use_neural_upscale" in values:
        return "ci_lanczos" if as_bool(values["use_neural_upscale"]) else "none"
    return None


def _upscale_backend_label(value):
    labels = {
        "none": ("None", "なし"),
        "ci_lanczos": ("Core Image Lanczos", "Core Image Lanczos"),
        "metalfx_spatial": ("MetalFX Spatial", "MetalFX Spatial"),
        "tensorops": ("TensorOps", "TensorOps"),
    }
    english, japanese = labels.get(value, (str(value), str(value)))
    return UI.ui_text(english, japanese)


def _osm_failure_policy_label(value):
    labels = {
        "abort": ("Stop tile", "タイルを停止"),
        "continue_degraded": (
            "Continue as degraded",
            "欠落扱いで継続",
        ),
        "prompt": ("Ask per tile", "タイルごとに確認"),
    }
    english, japanese = labels.get(value, (str(value), str(value)))
    return UI.ui_text(english, japanese)


def _config_display_value(var, value):
    if var == "upscale_backend":
        aliases = {"lanczos": "ci_lanczos", "fp8_tensorops": "tensorops"}
        return _upscale_backend_label(aliases.get(value, value))
    if var == "osm_download_failure_policy":
        return _osm_failure_policy_label(value)
    return str(value)


def _config_raw_value(var, value):
    if var == "osm_download_failure_policy":
        for candidate in cfg_vars[var]["values"]:
            if value == candidate or value == _osm_failure_policy_label(candidate):
                return candidate
        return value
    if var != "upscale_backend":
        return value
    aliases = {
        "lanczos": "ci_lanczos",
        "Lanczos": "ci_lanczos",
        "fp8_tensorops": "tensorops",
        "FP8 TensorOps": "tensorops",
    }
    if value in aliases:
        return aliases[value]
    for candidate in cfg_vars[var]["values"]:
        if value == candidate or value == _upscale_backend_label(candidate):
            return candidate
    return value


def _config_widget_values(var):
    if cfg_vars[var]["type"] == bool:
        return [True, False]
    return [_config_display_value(var, value) for value in cfg_vars[var]["values"]]


def _config_short_name(var):
    info = cfg_vars[var]
    return UI.ui_text(
        info.get("short_name", var),
        info.get("short_name_japanese", info.get("short_name", var)),
    )

list_app_vars = [
    "verbosity",
    "cleaning_level",
    "overpass_server_choice",
    "osm_download_failure_policy",
    "skip_downloads",
    "skip_converts",
    "max_convert_slots",
    "max_download_slots",
    "check_tms_response",
    "http_timeout",
    "max_connect_retries",
    "use_ram_disk",
    "ram_disk_size_gb",
    "use_ram_disk_for_orthophotos",
    "max_baddata_retries",
    "imagery_cache_format",
    "imagery_cache_quality",
    "ovl_exclude_pol",
    "ovl_exclude_net",
    "custom_scenery_dir",
    "custom_overlay_src",
    "muxp_folder",
]
gui_app_vars_short = list_app_vars[:-2]
gui_app_vars_long = list_app_vars[-2:]

list_vector_vars = [
    "apt_smoothing_pix",
    "road_level",
    "road_banking_limit",
    "lane_width",
    "max_levelled_segs",
    "water_simplification",
    "min_area",
    "max_area",
    "clean_bad_geometries",
    "mesh_zl",
]
list_mesh_vars = [
    "curvature_tol",
    "apt_curv_tol",
    "apt_curv_ext",
    "coast_curv_tol",
    "coast_curv_ext",
    "limit_tris",
    "min_angle",
    "sea_smoothing_mode",
    "water_smoothing",
    "use_gpu_for_dem_smoothing",
    "iterate",
    "clamp_land_elevation",
]
list_mask_vars = [
    "mask_zl",
    "masks_width",
    "masking_mode",
    "use_masks_for_inland",
    "imprint_masks_to_dds",
    "distance_masks_too",
    "masks_use_DEM_too",
    "masks_custom_extent",
    "use_gpu_for_masks",
]
list_dsf_vars = [
    "cover_airports_with_highres",
    "cover_extent",
    "cover_zl",
    "dsf_node_budget",
    "upscale_backend",
    "upscale_scope",
    "fp8_model_path",
    "use_gpu_acceleration",
    "use_gpu_for_color_filters",
    "dds_converter",
    "dds_format",
    "water_tech",
    "ratio_bathy",
    "ratio_water",
    "overlay_lod",
    "sea_texture_blur",
    #"add_low_res_sea_ovl",
    #"experimental_water",
    "normal_map_strength",
    "terrain_casts_shadows",
    "use_decal_on_terrain",
    "write_build_log",
    "build_overlays_in_all_in_one",
    "muxp_enabled",
    "muxp_allow_side_effects",
]
list_other_vars = ["custom_dem", "fill_nodata", "gsi_dem_storage_format"]
list_performance_vars = [
    "enable_streaming_conversion",
    "conversion_queue_size",
    "gpu_batch_size",
    "gpu_dds_workers",
    "gpu_batch_wait_ms",
    "enable_shared_memory_handoff",
    "shared_memory_budget_gb",
    "enable_parallel_overlay",
    "max_parallel_tiles",
]
list_tile_vars = (
    list_vector_vars
    + list_mesh_vars
    + list_mask_vars
    + list_dsf_vars
    + list_other_vars
    + list_performance_vars
    + ["default_website", "default_zl", "zone_list"]
)

list_global_cfg = (
    list_app_vars
    + list_vector_vars
    + list_mesh_vars
    + list_mask_vars
    + list_dsf_vars
    + list_other_vars
    + list_performance_vars
)

################################################################################
# Initialization to default values
for var in cfg_vars:
    val = cfg_vars[var]["default"]
    if "module" in cfg_vars[var]:
        module_name = cfg_vars[var]["module"]
        if module_name == "UI": setattr(UI, var, val)
        elif module_name == "OSM": setattr(OSM, var, val)
        elif module_name == "IMG": setattr(IMG, var, val)
        elif module_name == "TILE": setattr(TILE, var, val)
        elif module_name == "OVL": setattr(OVL, var, val)
    else:
        globals()[var] = val
################################################################################
# Update from Global Ortho4XP.cfg
legacy_config_values = {}
configured_vars = set()
try:
    f = open(os.path.join(FNAMES.Ortho4XP_dir, "Ortho4XP.cfg"), "r")
    for line in f.readlines():
        line = line.strip()
        if not line:
            continue
        if line[0] == "#":
            continue
        try:
            (var, value) = line.split("=", 1)
            var = var.strip()
            if var not in cfg_vars:
                continue
            val = _parse_config_value(var, value)

            if var in legacy_cfg_aliases:
                legacy_config_values[var] = val
                continue
            
            if "module" in cfg_vars[var]:
                module_name = cfg_vars[var]["module"]
                if module_name == "UI": setattr(UI, var, val)
                elif module_name == "OSM": setattr(OSM, var, val)
                elif module_name == "IMG": setattr(IMG, var, val)
                elif module_name == "TILE": setattr(TILE, var, val)
                elif module_name == "OVL": setattr(OVL, var, val)
            else:
                globals()[var] = val
            configured_vars.add(var)
            UI.vprint(2, "   Config variable", var, "set to", val)
        except:
            pass
    f.close()
except:
    print("No global config file found. Reverting to default values.")

if "upscale_backend" not in configured_vars:
    legacy_backend = _legacy_upscale_backend(legacy_config_values)
    if legacy_backend is not None:
        setattr(IMG, "upscale_backend", legacy_backend)


################################################################################
class Tile:
    def __init__(self, lat, lon, custom_build_dir):

        self.lat = lat
        self.lon = lon
        self.custom_build_dir = custom_build_dir
        self.grouped = (
            True
            if (custom_build_dir and custom_build_dir[-1] != "/")
            else False
        )
        self.build_dir = FNAMES.build_dir(lat, lon, custom_build_dir)
        self.dem = None
        self.last_dsf_metrics = None
        for var in list_tile_vars:
            if "module" in cfg_vars[var]:
                module_name = cfg_vars[var]["module"]
                if module_name == "UI": val = getattr(UI, var)
                elif module_name == "OSM": val = getattr(OSM, var)
                elif module_name == "IMG": val = getattr(IMG, var)
                elif module_name == "TILE": val = getattr(TILE, var)
                elif module_name == "OVL": val = getattr(OVL, var)
                else: val = globals().get(var, cfg_vars[var]["default"])
            else:
                val = globals().get(var, cfg_vars[var]["default"])
            setattr(self, var, val)

    def __getstate__(self):
        """Exclude process-local runtime handles from spawn worker state.

        Tile instances are part of the historical ``convert_texture`` task
        payload.  Metrics and the resident ASHelper client belong to the
        parent tile process and contain locks, threads, and subprocess pipes;
        none of them is needed by an image conversion worker.
        """
        state = self.__dict__.copy()
        state.pop("_performance_metrics", None)
        state.pop("_ashelper_jsonl_server", None)
        state.pop("_cancel_event", None)
        state.pop("_muxp_result", None)
        return state

    def make_dirs(self):
        if os.path.isdir(self.build_dir):
            if not os.access(self.build_dir, os.W_OK):
                UI.vprint(
                    0,
                    "OS error: Tile directory",
                    self.build_dir,
                    " is write protected.",
                )
                raise Exception
        else:
            try:
                os.makedirs(self.build_dir)
            except:
                UI.vprint(
                    0,
                    "OS error: Cannot create tile directory",
                    self.build_dir,
                    " check file permissions.",
                )
                raise Exception

    def _find_config(self):
        for name in (
            "Ortho4XP_" + FNAMES.short_latlon(self.lat, self.lon) + ".cfg",
            "Ortho4XP.cfg",
        ):
            path = os.path.join(self.build_dir, name)
            if os.path.isfile(path):
                return path
        return None

    def read_from_config(self, config_file=None, *, strict=False):
        if not config_file:
            config_file = self._find_config()
        if not config_file:
            UI.lvprint(
                0,
                "CFG error: No config file found for tile",
                FNAMES.short_latlon(self.lat, self.lon),
            )
            return 0
        legacy_config_values = {}
        configured_vars = set()
        try:
            with open(config_file, "r") as f:
                for line_number, line in enumerate(f, 1):
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    var, separator, value = line.partition("=")
                    var = var.strip()
                    try:
                        if _is_legacy_zone_append(line):
                            var = "zone_list"
                            val = self.zone_list + [_legacy_zone_item(line)]
                        elif separator and var in cfg_vars:
                            val = _parse_config_value(var, value)
                        else:
                            continue
                    except (SyntaxError, TypeError, ValueError) as error:
                        message = f"{config_file}:{line_number}: {var}: {error}"
                        if strict:
                            raise ValueError(message) from error
                        UI.vprint(2, message)
                        continue
                    if var in legacy_cfg_aliases:
                        legacy_config_values[var] = val
                        continue
                    setattr(self, var, val)
                    configured_vars.add(var)
        except (OSError, UnicodeError) as error:
            if strict:
                raise ValueError(f"{config_file}: {error}") from error
            UI.lvprint(
                0,
                "CFG error: Could not read config file for tile",
                FNAMES.short_latlon(self.lat, self.lon),
            )
            return 0
        if "upscale_backend" not in configured_vars:
            legacy_backend = _legacy_upscale_backend(legacy_config_values)
            if legacy_backend is not None:
                self.upscale_backend = legacy_backend
        return 1

    def write_to_config(self, config_file = None):
        if not config_file:
            config_file = os.path.join(
                self.build_dir,
                "Ortho4XP_" + FNAMES.short_latlon(self.lat, self.lon) + ".cfg",
            )
        config_file_bak = config_file + ".bak"
        config_file_tmp = config_file + ".tmp"
        moved_existing = False
        try:
            config_dir = os.path.dirname(config_file)
            if config_dir:
                os.makedirs(config_dir, exist_ok=True)
            with open(config_file_tmp, "w", encoding="utf-8") as f:
                for var in list_tile_vars:
                    f.write(var + "=" + str(eval("self." + var)) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if os.path.isfile(config_file):
                os.replace(config_file, config_file_bak)
                moved_existing = True
            os.replace(config_file_tmp, config_file)
            return 1
        except Exception as e:
            try:
                os.remove(config_file_tmp)
            except OSError:
                pass
            if moved_existing and not os.path.exists(config_file):
                try:
                    os.replace(config_file_bak, config_file)
                except OSError:
                    pass
            UI.vprint(2, e)
            UI.lvprint(
                0,
                "CFG error: Could not write config file for tile",
                FNAMES.short_latlon(self.lat, self.lon),
            )
            return 0


################################################################################

################################################################################
class Ortho4XP_Config(tk.Toplevel):
    def __init__(self, parent):

        tk.Toplevel.__init__(self)
        self.option_add("*Font", "TkFixedFont")
        self.title("Ortho4XP Config")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        if self.winfo_screenheight() >= 1024:
            self.pady = 5
        else:
            self.pady = 1

        # Ortho4XP main window reference
        self.parent = parent

        # Frames
        self.main_frame = tk.Frame(
            self, border=4, relief=RIDGE, bg=UI.BG_COLOR
        )
        self.main_frame.columnconfigure(0, weight=1)
        self.main_frame.rowconfigure(0, weight=1)
        self.config_view = tk.Frame(
            self.main_frame, border=0, bg=UI.BG_COLOR
        )
        self.config_view.columnconfigure(0, weight=1)
        self.config_view.rowconfigure(0, weight=1)
        self.config_canvas = tk.Canvas(
            self.config_view,
            borderwidth=0,
            highlightthickness=0,
            bg=UI.BG_COLOR,
            xscrollincrement=20,
            yscrollincrement=20,
        )
        self.config_scrollbar_y = ttk.Scrollbar(
            self.config_view,
            orient=tk.VERTICAL,
            command=self.config_canvas.yview,
        )
        self.config_scrollbar_x = ttk.Scrollbar(
            self.config_view,
            orient=tk.HORIZONTAL,
            command=self.config_canvas.xview,
        )
        self.config_canvas.configure(
            xscrollcommand=self.config_scrollbar_x.set,
            yscrollcommand=self.config_scrollbar_y.set,
        )
        self.config_canvas.grid(row=0, column=0, sticky=N + S + E + W)
        self.config_scrollbar_y.grid(row=0, column=1, sticky=N + S)
        self.config_scrollbar_x.grid(row=1, column=0, sticky=E + W)
        self.frame_cfg = tk.Frame(
            self.config_canvas,
            border=0,
            padx=5,
            pady=self.pady,
            bg=UI.BG_COLOR,
        )
        self.frame_dem = tk.Frame(
            self.frame_cfg, border=0, padx=0, pady=self.pady, bg=UI.BG_COLOR
        )
        self.frame_lastbtn = tk.Frame(
            self.main_frame, border=0, padx=5, pady=self.pady, bg=UI.BG_COLOR
        )
        # Frames properties
        for j in range(8):
            self.frame_cfg.columnconfigure(j, weight=1)
        self.frame_cfg.rowconfigure(0, weight=1)
        for j in range(7):
            self.frame_lastbtn.columnconfigure(j, weight=1)
        self.frame_lastbtn.rowconfigure(0, weight=1)

        # Frames placement
        self.main_frame.grid(row=0, column=0, sticky=N + S + W + E)
        self.config_view.grid(
            row=0, column=0, padx=5, pady=10, sticky=N + S + E + W
        )
        self.frame_lastbtn.grid(row=1, column=0, pady=10, sticky=N + S + E + W)
        self.config_window_id = self.config_canvas.create_window(
            (0, 0), window=self.frame_cfg, anchor="nw"
        )
        self.frame_cfg.bind(
            "<Configure>", self._update_config_scrollregion
        )
        self.config_canvas.bind(
            "<Configure>", self._resize_config_frame
        )

        # Variables and widgets and their placement
        self.v_ = {}
        for item in cfg_vars:
            self.v_[item] = tk.StringVar()
        self.entry_ = {}
        self.folder_icon = tk.PhotoImage(
            file=os.path.join(FNAMES.Utils_dir, "Folder.gif")
        )

        col = 0
        next_row = 0
        for (title, sub_list) in (
            ("Vector data", list_vector_vars),
            ("Mesh", list_mesh_vars),
            ("Masks", list_mask_vars),
            ("DSF/Imagery", list_dsf_vars),
        ):
            tk.Label(
                self.frame_cfg,
                text=title,
                bg=UI.BG_COLOR,
                fg=UI.FG_COLOR,
                anchor=W,
                font="TKFixedFont 14",
            ).grid(
                row=0,
                column=col,
                columnspan=2,
                pady=(0, 10),
                sticky=N + S + E + W,
            )
            row = 1
            for item in sub_list:
                text = _config_short_name(item)
                ttk.Button(
                    self.frame_cfg,
                    text=text,
                    takefocus=False,
                    command=lambda item=item: self.popup(
                        item, cfg_vars[item]["hint"]
                    ),
                ).grid(
                    row=row, column=col, padx=2, pady=2, sticky=E + W + N + S
                )
                if cfg_vars[item]["type"] == bool or "values" in cfg_vars[item]:
                    values = _config_widget_values(item)
                    self.entry_[item] = ttk.Combobox(
                        self.frame_cfg,
                        values=values,
                        textvariable=self.v_[item],
                        width=(24 if item == "osm_download_failure_policy" else 6),
                        state="readonly",
                        style="O4.TCombobox",
                    )
                else:
                    self.entry_[item] = ttk.Entry(
                        self.frame_cfg, textvariable=self.v_[item], width=7
                    )
                self.entry_[item].grid(
                    row=row,
                    column=col + 1,
                    padx=(0, 20),
                    pady=2,
                    sticky=N + S + W,
                )
                row += 1
            next_row = max(next_row, row)
            col += 2
        row = next_row

        self.frame_dem.grid(
            row=row, column=0, columnspan=6, sticky=N + S + W + E
        )
        item = "custom_dem"
        ttk.Button(
            self.frame_dem,
            text=item,
            takefocus=False,
            command=lambda item=item: self.popup(item, cfg_vars[item]["hint"]),
        ).grid(row=0, column=0, padx=2, pady=2, sticky=E + W)
        # self.entry_[item]=tk.Entry(self.frame_dem,textvariable=self.v_[item],
        # bg='white',fg='blue',width=80)
        # Collect subdirectories in Elevation_data for the pull-down
        dem_values = list(DEM.available_sources[1::2])
        try:
            for entry in sorted(os.listdir(FNAMES.Elevation_dir)):
                full_path = os.path.join(FNAMES.Elevation_dir, entry)
                if os.path.isdir(full_path) and not entry.startswith("+"):
                    dem_values.append(full_path)
        except:
            pass
        self.entry_[item] = ttk.Combobox(
            self.frame_dem,
            values=dem_values,
            textvariable=self.v_[item],
            width=80,
            style="O4.TCombobox",
        )
        self.entry_[item].grid(
            row=0, column=1, padx=(2, 0), pady=8, sticky=N + S + W + E
        )
        dem_button = ttk.Button(
            self.frame_dem,
            image=self.folder_icon,
            command=self.choose_dem,
            style="Flat.TButton",
        )
        dem_button.grid(row=0, column=2, padx=2, pady=0, sticky=W)
        dem_button.bind("<Shift-ButtonPress-1>", self.add_dem)
        mod_key = "<Command-ButtonPress-1>" if "dar" in sys.platform else "<Control-ButtonPress-1>"
        shift_mod_key = "<Shift-Command-ButtonPress-1>" if "dar" in sys.platform else "<Shift-Control-ButtonPress-1>"
        dem_button.bind(mod_key, self.choose_dem_dir)
        dem_button.bind(shift_mod_key, self.add_dem_dir)
        item = "fill_nodata"
        ttk.Button(
            self.frame_cfg,
            text=item,
            takefocus=False,
            command=lambda item=item: self.popup(item, cfg_vars[item]["hint"]),
        ).grid(row=row, column=6, padx=2, pady=2, sticky=E + W)
        values = [True, False]
        self.entry_[item] = ttk.Combobox(
            self.frame_cfg,
            values=values,
            textvariable=self.v_[item],
            width=6,
            state="readonly",
            style="O4.TCombobox",
        )
        self.entry_[item].grid(row=row, column=7, padx=2, pady=2, sticky=W)
        item = "gsi_dem_storage_format"
        ttk.Button(
            self.frame_cfg,
            text=_config_short_name(item),
            takefocus=False,
            command=lambda item=item: self.popup(item, cfg_vars[item]["hint"]),
        ).grid(row=row, column=0, padx=2, pady=2, sticky=E + W)
        self.entry_[item] = ttk.Combobox(
            self.frame_cfg,
            values=_config_widget_values(item),
            textvariable=self.v_[item],
            width=18,
            state="readonly",
            style="O4.TCombobox",
        )
        self.entry_[item].grid(row=row, column=1, padx=2, pady=2, sticky=W)
        row += 1

        ttk.Separator(self.frame_cfg, orient=tk.HORIZONTAL).grid(
            row=row, column=0, columnspan=8, sticky=N + S + E + W
        )
        row += 1
        tk.Label(
            self.frame_cfg,
            text="Application ",
            bg=UI.BG_COLOR,
            fg=UI.FG_COLOR,
            anchor=W,
            font="TKFixedFont 14",
        ).grid(row=row, column=0, columnspan=4, pady=10, sticky=N + S + E + W)
        row += 1

        l = ceil((len(gui_app_vars_short)) / 4)
        this_row = row
        j = 0
        for item in gui_app_vars_short:
            col = 2 * (j // l)
            row = this_row + j % l
            text = _config_short_name(item)
            ttk.Button(
                self.frame_cfg,
                text=text,
                takefocus=False,
                command=lambda item=item: self.popup(
                    item, cfg_vars[item]["hint"]
                ),
            ).grid(row=row, column=col, padx=2, pady=2, sticky=E + W + N + S)
            if cfg_vars[item]["type"] == bool or "values" in cfg_vars[item]:
                values = _config_widget_values(item)
                self.entry_[item] = ttk.Combobox(
                    self.frame_cfg,
                    values=values,
                    textvariable=self.v_[item],
                    width=(24 if item == "osm_download_failure_policy" else 6),
                    state="readonly",
                    style="O4.TCombobox",
                )
            else:
                self.entry_[item] = tk.Entry(
                    self.frame_cfg,
                    textvariable=self.v_[item],
                    width=7,
                    bg="white",
                    fg="blue",
                )
            self.entry_[item].grid(
                row=row, column=col + 1, padx=(0, 20), pady=2, sticky=N + S + W
            )
            j += 1

        row = this_row + l

        for item in gui_app_vars_long:
            ttk.Button(
                self.frame_cfg,
                text=item,
                takefocus=False,
                command=lambda item=item: self.popup(
                    item, cfg_vars[item]["hint"]
                ),
            ).grid(row=row, column=0, padx=2, pady=2, sticky=E + W + N + S)
            self.entry_[item] = tk.Entry(
                self.frame_cfg,
                textvariable=self.v_[item],
                bg="white",
                fg="blue",
            )
            self.entry_[item].grid(
                row=row,
                column=1,
                columnspan=5,
                padx=(2, 0),
                pady=2,
                sticky=N + S + E + W,
            )
            ttk.Button(
                self.frame_cfg,
                image=self.folder_icon,
                command=lambda item=item: self.choose_dir(item),
                style="Flat.TButton",
            ).grid(row=row, column=6, padx=2, pady=0, sticky=N + S + W)
            row += 1

        self.button1 = ttk.Button(
            self.frame_lastbtn,
            text="Load Tile Cfg ",
            command=self.load_tile_cfg,
        )
        self.button1.grid(
            row=0, column=0, padx=5, pady=self.pady, sticky=N + S + E + W
        )
        self.button2 = ttk.Button(
            self.frame_lastbtn,
            text="Write Tile Cfg",
            command=self.write_tile_cfg,
        )
        self.button2.grid(
            row=0, column=1, padx=5, pady=self.pady, sticky=N + S + E + W
        )
        self.button3 = ttk.Button(
            self.frame_lastbtn,
            text="Reload App Cfg",
            command=self.load_global_cfg,
        )
        self.button3.grid(
            row=0, column=2, padx=5, pady=self.pady, sticky=N + S + E + W
        )
        self.button4 = ttk.Button(
            self.frame_lastbtn,
            text="Write App Cfg ",
            command=self.write_global_cfg,
        )
        self.button4.grid(
            row=0, column=3, padx=5, pady=self.pady, sticky=N + S + E + W
        )
        self.button5 = ttk.Button(
            self.frame_lastbtn,
            text="    Apply     ",
            command=self.apply_changes,
        )
        self.button5.grid(
            row=0, column=4, padx=5, pady=self.pady, sticky=N + S + E + W
        )
        self.button_clean = ttk.Button(
            self.frame_lastbtn,
            text="Clean Tmp Data",
            command=self.clean_tiles_tmp_files,
        )
        self.button_clean.grid(
            row=0, column=5, padx=5, pady=self.pady, sticky=N + S + E + W
        )
        self.button6 = ttk.Button(
            self.frame_lastbtn, text="     Exit     ", command=self.destroy
        )
        self.button6.grid(
            row=0, column=6, padx=5, pady=self.pady, sticky=N + S + E + W
        )

        self._bind_config_mousewheel()
        self.update_idletasks()
        self._set_initial_geometry()

        # Initialize fields and variables
        self.v_["default_website"] = parent.default_website
        self.v_["default_zl"] = parent.default_zl
        self.load_interface_from_variables()

    def _update_config_scrollregion(self, _event=None):
        self.config_canvas.configure(
            scrollregion=self.config_canvas.bbox("all")
        )

    def _resize_config_frame(self, event):
        frame_width = max(event.width, self.frame_cfg.winfo_reqwidth())
        self.config_canvas.itemconfigure(
            self.config_window_id, width=frame_width
        )
        self._update_config_scrollregion()

    def _bind_config_mousewheel(self):
        widgets = [self.config_canvas, self.frame_cfg]
        pending = list(self.frame_cfg.winfo_children())
        while pending:
            widget = pending.pop()
            widgets.append(widget)
            pending.extend(widget.winfo_children())
        for widget in widgets:
            widget.bind("<MouseWheel>", self._on_config_mousewheel, add="+")
            widget.bind(
                "<Shift-MouseWheel>",
                self._on_config_shift_mousewheel,
                add="+",
            )
            widget.bind("<Button-4>", self._on_config_mousewheel, add="+")
            widget.bind("<Button-5>", self._on_config_mousewheel, add="+")

    @staticmethod
    def _mousewheel_units(event):
        event_num = getattr(event, "num", None)
        if event_num == 4:
            return -1
        if event_num == 5:
            return 1
        delta = getattr(event, "delta", 0)
        if not delta:
            return 0
        if abs(delta) >= 120:
            return -int(delta / 120)
        return -1 if delta > 0 else 1

    def _on_config_mousewheel(self, event):
        units = self._mousewheel_units(event)
        if units:
            self.config_canvas.yview_scroll(units, "units")
        return "break"

    def _on_config_shift_mousewheel(self, event):
        units = self._mousewheel_units(event)
        if units:
            self.config_canvas.xview_scroll(units, "units")
        return "break"

    def _set_initial_geometry(self):
        screen_width = self.winfo_screenwidth()
        screen_height = self.winfo_screenheight()
        available_width = max(320, screen_width - 40)
        available_height = max(320, screen_height - 80)
        desired_width = max(
            self.frame_cfg.winfo_reqwidth() + 30,
            self.frame_lastbtn.winfo_reqwidth() + 20,
            900,
        )
        desired_height = max(
            520,
            self.frame_lastbtn.winfo_reqheight()
            + min(self.frame_cfg.winfo_reqheight(), 900)
            + 40,
        )
        width = min(desired_width, available_width)
        height = min(desired_height, available_height)
        self.minsize(min(900, width), min(420, height))
        x = max(0, (screen_width - width) // 2)
        y = max(0, (screen_height - height) // 2)
        self.geometry("{}x{}+{}+{}".format(width, height, x, y))
        self.after_idle(self._update_config_scrollregion)

    def load_interface_from_variables(self):
        for var in cfg_vars:
            target = (
                cfg_vars[var]["module"] + "." + var
                if "module" in cfg_vars[var]
                else var
            )
            self.v_[var].set(_config_display_value(var, str(eval(target))))

    def choose_dem(self):
        tmp = filedialog.askopenfilename(
            parent=self,
            title="Choose DEM file",
            filetypes=[
                ("DEM files", (".tif", ".hgt", ".raw", ".img")),
                ("all files", ".*"),
            ],
        )
        if tmp:
            self.v_["custom_dem"].set(str(tmp))

    def add_dem(self, event):
        tmp = filedialog.askopenfilename(
            parent=self,
            title="Choose DEM file",
            filetypes=[
                ("DEM files", (".tif", ".hgt", ".raw", ".img")),
                ("all files", ".*"),
            ],
        )
        if tmp:
            if not self.v_["custom_dem"].get():
                self.v_["custom_dem"].set(str(tmp))
            else:
                self.v_["custom_dem"].set(
                    self.v_["custom_dem"].get() + ";" + str(tmp)
                )

    def choose_dem_dir(self, event):
        tmp = filedialog.askdirectory(parent=self, title="Choose DEM folder")
        if tmp:
            self.v_["custom_dem"].set(str(tmp))

    def add_dem_dir(self, event):
        tmp = filedialog.askdirectory(parent=self, title="Choose DEM folder")
        if tmp:
            if not self.v_["custom_dem"].get():
                self.v_["custom_dem"].set(str(tmp))
            else:
                self.v_["custom_dem"].set(
                    self.v_["custom_dem"].get() + ";" + str(tmp)
                )

    def choose_dir(self, item):
        tmp = filedialog.askdirectory(parent=self)
        if tmp:
            self.v_[item].set(str(tmp))

    def load_tile_cfg(self):
        loaded_zones = []
        try:
            (lat, lon) = self.parent.get_lat_lon()
        except:
            return 0
        custom_build_dir = self.parent.custom_build_dir_entry.get()
        build_dir = FNAMES.build_dir(lat, lon, custom_build_dir)
        try:
            f = open(
                os.path.join(
                    build_dir,
                    "Ortho4XP_" + FNAMES.short_latlon(lat, lon) + ".cfg",
                ),
                "r",
            )
        except:
            try:
                f = open(os.path.join(build_dir, "Ortho4XP.cfg"), "r")
            except:
                self.popup("ERROR", "No config file found in " + str(build_dir))
                return 0
        legacy_config_values = {}
        configured_vars = set()
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            if line[0] == "#":
                continue
            try:
                if _is_legacy_zone_append(line):
                    loaded_zones.append(_legacy_zone_item(line))
                    configured_vars.add("zone_list")
                    continue
                (var, value) = line.split("=", 1)
                var = var.strip()
                if var == "zone_list":
                    loaded_zones = _parse_config_value(var, value)
                    configured_vars.add(var)
                    continue
                value = _unquote_config_value(value)
                if var in legacy_cfg_aliases:
                    legacy_config_values[var] = value
                    continue
                self.v_[var].set(_config_display_value(var, value))
                configured_vars.add(var)
            except (KeyError, SyntaxError, TypeError, ValueError) as e:
                UI.vprint(2, e)
        if "upscale_backend" not in configured_vars:
            legacy_backend = _legacy_upscale_backend(legacy_config_values)
            if legacy_backend is not None:
                self.v_["upscale_backend"].set(_config_display_value("upscale_backend", legacy_backend))
        if "zone_list" in configured_vars or not self.v_["zone_list"].get():
            self.v_["zone_list"].set(str(loaded_zones))
        f.close()

    def write_tile_cfg(self):
        try:
            (lat, lon) = self.parent.get_lat_lon()
        except:
            return 0
        custom_build_dir = self.parent.custom_build_dir_entry.get()
        build_dir = FNAMES.build_dir(lat, lon, custom_build_dir)
        try:
            if not os.path.isdir(build_dir):
                os.makedirs(build_dir)
            f = open(
                os.path.join(
                    build_dir,
                    "Ortho4XP_" + FNAMES.short_latlon(lat, lon) + ".cfg",
                ),
                "w",
            )
        except:
            self.popup("ERROR", "Cannot write into " + str(build_dir))
            return 0
        for var in list_tile_vars:
            f.write(var + "=" + str(_config_raw_value(var, self.v_[var].get())) + "\n")
        f.close()
        return

    def load_global_cfg(self):
        try:
            f = open(os.path.join(FNAMES.Ortho4XP_dir, "Ortho4XP.cfg"), "r")
        except:
            return 0
        legacy_config_values = {}
        configured_vars = set()
        for line in f.readlines():
            line = line.strip()
            if not line:
                continue
            if line[0] == "#":
                continue
            try:
                (var, value) = line.split("=", 1)
                var = var.strip()
                value = _unquote_config_value(value)
                if var in legacy_cfg_aliases:
                    legacy_config_values[var] = value
                    continue
                self.v_[var].set(_config_display_value(var, value))
                configured_vars.add(var)
            except:
                pass
        if "upscale_backend" not in configured_vars:
            legacy_backend = _legacy_upscale_backend(legacy_config_values)
            if legacy_backend is not None:
                self.v_["upscale_backend"].set(_config_display_value("upscale_backend", legacy_backend))
        f.close()
        return

    def write_global_cfg(self):
        old_cfg = os.path.join(FNAMES.Ortho4XP_dir, "Ortho4XP.cfg.bak")
        new_cfg = os.path.join(FNAMES.Ortho4XP_dir, "Ortho4XP.cfg")
        try:
            if (os.path.exists(new_cfg)):
                os.replace(new_cfg, old_cfg)
            f = open(new_cfg, "w")
            for var in list_global_cfg:
                f.write(var + "=" + str(_config_raw_value(var, self.v_[var].get())) + "\n")
            f.close()
        except:
            UI.lvprint(1, "Could not write global config.")
        return

    def apply_changes(self):
        errors = []
        restart_required_vars = [
            "use_ram_disk",
            "ram_disk_size_gb",
            "use_ram_disk_for_orthophotos",
            "custom_scenery_dir",
            "custom_overlay_src"
        ]
        restart_needed = False
        changed_vars = []
        try:
            IMG.validate_imagery_cache_settings(
                _config_raw_value(
                    "imagery_cache_format", self.v_["imagery_cache_format"].get()
                ),
                _config_raw_value(
                    "imagery_cache_quality", self.v_["imagery_cache_quality"].get()
                ),
            )
        except ValueError as error:
            messagebox.showerror(
                _config_short_name("imagery_cache_format"),
                UI.ui_text(
                    "Invalid imagery cache settings: {}".format(error),
                    "画像キャッシュ設定が不正です: {}".format(error),
                ),
            )
            return 0
        for var in list_tile_vars + list_app_vars:
            try:
                target = (
                    cfg_vars[var]["module"] + "." + var
                    if "module" in cfg_vars[var]
                    else var
                )
                try:
                    current_val = eval(target)
                except:
                    current_val = None

                value_str = _config_raw_value(var, self.v_[var].get())
                if cfg_vars[var]["type"] == bool:
                    val = (value_str.lower() == "true")
                elif cfg_vars[var]["type"] == list:
                    val = _literal_list(value_str)
                else:
                    val = cfg_vars[var]["type"](value_str)
                if "values" in cfg_vars[var] and val not in cfg_vars[var]["values"]:
                    raise ValueError("invalid configuration value")
                
                if var in restart_required_vars and current_val != val:
                    restart_needed = True
                    changed_vars.append(var)

                if "module" in cfg_vars[var]:
                    module_name = cfg_vars[var]["module"]
                    if module_name == "UI": setattr(UI, var, val)
                    elif module_name == "OSM": setattr(OSM, var, val)
                    elif module_name == "IMG": setattr(IMG, var, val)
                    elif module_name == "TILE": setattr(TILE, var, val)
                    elif module_name == "OVL": setattr(OVL, var, val)
                else:
                    globals()[var] = val
            except:
                default_val = cfg_vars[var]["default"]
                if "module" in cfg_vars[var]:
                    module_name = cfg_vars[var]["module"]
                    if module_name == "UI": setattr(UI, var, default_val)
                    elif module_name == "OSM": setattr(OSM, var, default_val)
                    elif module_name == "IMG": setattr(IMG, var, default_val)
                    elif module_name == "TILE": setattr(TILE, var, default_val)
                    elif module_name == "OVL": setattr(OVL, var, default_val)
                else:
                    globals()[var] = default_val
                self.v_[var].set(_config_display_value(var, default_val))
                errors.append(var)
        if errors:
            error_text = (
                "The following variables had wrong type\nand were reset " + 
                "to their default value!\n\n* "
                + "\n* ".join(errors)
            )
            self.popup("ERROR", error_text)
            restart_needed = False

        dds_error = IMG.dds_format_support_error(
            getattr(UI, "dds_converter", cfg_vars["dds_converter"]["default"]),
            getattr(UI, "dds_format", cfg_vars["dds_format"]["default"]),
        )
        if dds_error:
            self.popup(
                "ERROR",
                dds_error + "\nDDS format has been reset to BC3.",
            )
            setattr(UI, "dds_format", "BC3")
            self.v_["dds_format"].set("BC3")

        if restart_needed:
            msg = "The following settings have been changed and require a restart to take effect:\n\n"
            msg += "\n".join([f"- {v}" for v in changed_vars])
            msg += "\n\nWould you like to save the configuration and restart Ortho4XP now?"
            if messagebox.askyesno("Restart Required", msg, parent=self):
                self.write_global_cfg()
                import sys
                import os
                try:
                    os.execv(sys.executable, [sys.executable] + sys.argv)
                except Exception as e:
                    UI.lvprint(1, f"Failed to restart: {e}")

    def clean_tiles_tmp_files(self):
        import tkinter.messagebox as messagebox
        import glob
        
        tiles_dir = os.path.join(UI.Ortho4XP_dir, "Tiles")
        if not os.path.isdir(tiles_dir):
            messagebox.showinfo("Clean Tiles", "Tiles directory does not exist.", parent=self)
            return
            
        confirm = messagebox.askyesno(
            "Clean Tiles",
            "Are you sure you want to delete all temporary geometry files (Data+*) and leftover PNGs across all tiles?\n\nThis will free up several gigabytes of disk space and won't affect X-Plane gameplay.",
            parent=self
        )
        if not confirm:
            return
            
        deleted_count = 0
        deleted_bytes = 0
        
        # 1. Delete Data+* files
        for path in glob.glob(os.path.join(tiles_dir, "zOrtho4XP_*", "Data+*")):
            try:
                sz = os.path.getsize(path)
                os.remove(path)
                deleted_count += 1
                deleted_bytes += sz
            except Exception as e:
                UI.vprint(2, f"Failed to delete {path}: {str(e)}")
                
        # 2. Delete leftover PNGs in textures
        for path in glob.glob(os.path.join(tiles_dir, "zOrtho4XP_*", "textures", "*.png")):
            if os.path.basename(path) == "water_transition.png":
                continue
            try:
                sz = os.path.getsize(path)
                os.remove(path)
                deleted_count += 1
                deleted_bytes += sz
            except Exception as e:
                UI.vprint(2, f"Failed to delete {path}: {str(e)}")
                
        mb_saved = deleted_bytes / (1024 * 1024)
        messagebox.showinfo(
            "Clean Tiles",
            f"Successfully cleaned up temporary files!\n\nDeleted: {deleted_count} files\nDisk Space Saved: {mb_saved:.1f} MB",
            parent=self
        )

    def popup(self, header, input_text):
        self.popupwindow = tk.Toplevel()
        self.popupwindow.wm_title("Hint!")
        ttk.Label(
            self.popupwindow, text=header + " :", anchor=W, font="TkBoldFont"
        ).pack(side="top", fill="x", padx=5, pady=3)
        ttk.Label(
            self.popupwindow, text=input_text, wraplength=600, anchor=W
        ).pack(side="top", fill="x", padx=5, pady=0)
        ttk.Button(
            self.popupwindow, text="Ok", command=self.popupwindow.destroy
        ).pack(pady=5)
        return
