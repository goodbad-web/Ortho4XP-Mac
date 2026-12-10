import os
import re
import sys
import shutil
import locale
from math import floor, cos, pi
from concurrent.futures import Future
import queue
import threading
from pathlib import Path
import tkinter as tk
from tkinter import (
    RIDGE,
    N,
    S,
    E,
    W,
    NW,
    ALL,
    END,
    LEFT,
    RIGHT,
    CENTER,
    HORIZONTAL,
    filedialog,
)
import tkinter.ttk as ttk
from PIL import Image, ImageTk
import O4_Version
import O4_Imagery_Utils as IMG
import O4_File_Names as FNAMES
import O4_Geo_Utils as GEO
import O4_Vector_Utils as VECT
import O4_Vector_Map as VMAP
import O4_OSM_Utils as OSM
import O4_Mesh_Utils as MESH
import O4_Mask_Utils as MASK
import O4_Tile_Utils as TILE
import O4_UI_Utils as UI
import O4_Config_Utils as CFG
import O4_Overlay_Utils as OVL
import O4_GSI_DEM_Utils as GSI

# Set OsX=True if you prefer the OsX way of drawing existing tiles but 
# are on Linux or Windows.
OsX = "dar" in sys.platform


def _ui_text(english, japanese):
    """Use Japanese for Japanese locales while keeping English as default."""
    language = (
        os.environ.get("ORTHO4XP_LANG")
        or os.environ.get("LC_ALL")
        or os.environ.get("LANG")
        or (locale.getlocale()[0] or "")
    )
    return japanese if language.lower().startswith("ja") else english


_IMAGERY_CACHE_ERROR_TRANSLATIONS = {
    "Tile is required.": "タイルは必須です。",
    "Workers must be at least 1.": "ワーカー数は1以上にしてください。",
    "imagery_cache_format must be jpg or webp":
        "imagery_cache_format は jpg または webp を指定してください。",
    "imagery_cache_quality is required when imagery_cache_format=webp":
        "画像キャッシュ形式がWebPの場合、品質の指定が必要です。",
    "imagery_cache_quality must be an integer from 80 to 100":
        "画像キャッシュ品質は80〜100の整数で指定してください。",
    "Pillow WebP support is unavailable":
        "PillowのWebP対応が利用できません。",
}


def _imagery_cache_error_text(error):
    english = str(error)
    return _ui_text(
        english,
        _IMAGERY_CACHE_ERROR_TRANSLATIONS.get(english, english),
    )

################################################################################
class Ortho4XP_GUI(tk.Tk):

    # Constants
    zl_list = ["12", "13", "14", "15", "16", "17", "18"]

    def __init__(self):
        tk.Tk.__init__(self)
        O4 = ttk.Style()
        O4.theme_use("alt")
        O4.configure(
            "Flat.TButton",
            background=UI.BTN_BG,
            foreground=UI.FG_COLOR,
            highlightbackground=UI.BTN_BG,
            selectbackground=UI.BTN_BG,
            highlightcolor=UI.BTN_BG,
            highlightthickness=0,
            relief="flat",
        )
        O4.map(
            "Flat.TButton",
            background=[
                ("disabled", "pressed", "!focus", "active", UI.BTN_BG)
            ],
            foreground=[
                ("disabled", "pressed", "!focus", "active", UI.FG_COLOR)
            ],
        )
        O4.configure(
            "O4.TCombobox",
            selectbackground=UI.ENTRY_BG,
            selectforeground=UI.ENTRY_FG,
            fieldbackground=UI.ENTRY_BG,
            foreground=UI.ENTRY_FG,
            background=UI.ENTRY_BG,
        )
        O4.map(
            "O4.TCombobox",
            fieldbackground=[
                ("disabled", "!focus", "focus", "active", UI.ENTRY_BG)
            ],
        )
        O4.configure(
            "TEntry",
            fieldbackground=UI.ENTRY_BG,
            foreground=UI.ENTRY_FG,
            insertcolor=UI.FG_COLOR,
        )
        O4.configure(
            "Compact.TButton",
            padding=(4, 1),
            background=UI.BTN_BG,
            foreground=UI.FG_COLOR,
            highlightbackground=UI.BTN_BG,
            selectbackground=UI.BTN_BG,
            highlightcolor=UI.BTN_BG,
            highlightthickness=0,
            relief="flat",
        )
        self.option_add("*Font", "TkFixedFont")

        # Let UI know ourself
        UI.gui = self
        self.status_queue = queue.Queue()
        self.stage_result_queue = queue.Queue()
        # Initialize providers combobox entries
        self.map_list = sorted(
            [
                provider_code
                for provider_code in set(IMG.providers_dict)
                if IMG.providers_dict[provider_code]["in_GUI"]
            ]
            + sorted(set(IMG.combined_providers_dict))
        )
        try:
            self.map_list.remove("OSM")
        except:
            pass
        try:
            self.map_list.remove("SEA")
        except:
            pass

        # Grid behaviour
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        # Resources
        self.title("Ortho4XP " + O4_Version.version)
        self.folder_icon = tk.PhotoImage(
            file=os.path.join(FNAMES.Utils_dir, "Folder.gif")
        )
        self.earth_icon = tk.PhotoImage(
            file=os.path.join(FNAMES.Utils_dir, "Earth.gif")
        )
        self.loupe_icon = tk.PhotoImage(
            file=os.path.join(FNAMES.Utils_dir, "Loupe.gif")
        )
        self.config_icon = tk.PhotoImage(
            file=os.path.join(FNAMES.Utils_dir, "Config.gif")
        )
        self.stop_icon = tk.PhotoImage(
            file=os.path.join(FNAMES.Utils_dir, "Stop.gif")
        )
        self.exit_icon = tk.PhotoImage(
            file=os.path.join(FNAMES.Utils_dir, "Exit.gif")
        )

        # Frame instances and placement
        # Level 0
        self.frame_top = tk.Frame(
            self, border=4, relief=RIDGE, bg=UI.BG_COLOR
        )
        self.frame_top.grid(row=0, column=0, sticky=N + S + W + E)
        self.frame_top.columnconfigure(0, weight=1)
        self.frame_console = tk.Frame(
            self, border=4, relief=RIDGE, bg=UI.BG_COLOR
        )
        self.frame_console.grid(row=1, column=0, sticky=N + S + W + E)
        # Level 1
        self.frame_tile = tk.Frame(
            self.frame_top, border=0, padx=5, pady=5, bg=UI.BG_COLOR
        )
        self.frame_tile.grid(row=0, column=0, sticky=N + S + W + E)
        self.frame_steps = tk.Frame(
            self.frame_top, border=0, padx=5, pady=5, bg=UI.BG_COLOR
        )
        self.frame_steps.grid(row=1, column=0, sticky=N + S + W + E)
        self.frame_aux = tk.Frame(
            self.frame_top, border=0, padx=5, pady=5, bg=UI.BG_COLOR
        )
        self.frame_aux.grid(row=2, column=0, sticky=N + S + W + E)
        self.frame_bars = tk.Frame(
            self.frame_top, border=0, padx=5, pady=5, bg=UI.BG_COLOR
        )
        self.frame_bars.grid(row=3, column=0, sticky=N + S + W + E)
        for i in range(3):
            self.frame_bars.columnconfigure(i, weight=1)
        # Level 2
        self.frame_folder = tk.Frame(
            self.frame_tile, border=0, padx=0, pady=0, bg=UI.BG_COLOR
        )
        self.frame_folder.grid(
            row=2, column=0, columnspan=8, sticky=N + S + W + E
        )

        # Widgets instances and placement
        # First row (Tile data)
        tk.Label(
            self.frame_tile,
            text="Input",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=0, column=0, columnspan=8, sticky=W + E)

        self.lat = tk.StringVar()
        self.lat.trace_add("write", self.tile_change)
        tk.Label(self.frame_tile, text="Latitude:", bg=UI.BG_COLOR, fg=UI.FG_COLOR).grid(
            row=1, column=0, padx=5, pady=5, sticky=E + W
        )
        self.lat_entry = tk.Entry(
            self.frame_tile,
            width=4,
            bg=UI.ENTRY_BG,
            fg=UI.ENTRY_FG,
            textvariable=self.lat,
            insertbackground=UI.FG_COLOR,
        )
        self.lat_entry.grid(row=1, column=1, padx=5, pady=5, sticky=W)

        self.lon = tk.StringVar()
        self.lon.trace_add("write", self.tile_change)
        tk.Label(
            self.frame_tile, anchor=W, text="Longitude:", bg=UI.BG_COLOR, fg=UI.FG_COLOR
        ).grid(row=1, column=2, padx=5, pady=5, sticky=E + W)
        self.lon_entry = tk.Entry(
            self.frame_tile,
            width=4,
            bg=UI.ENTRY_BG,
            fg=UI.ENTRY_FG,
            textvariable=self.lon,
            insertbackground=UI.FG_COLOR,
        )
        self.lon_entry.grid(row=1, column=3, padx=5, pady=5, sticky=W)

        self.default_website = tk.StringVar()
        self.default_website.trace_add("write", self.update_cfg)
        tk.Label(
            self.frame_tile, anchor=W, text="Imagery:", bg=UI.BG_COLOR, fg=UI.FG_COLOR
        ).grid(row=1, column=4, padx=5, pady=5, sticky=E + W)
        self.img_combo = ttk.Combobox(
            self.frame_tile,
            values=self.map_list,
            textvariable=self.default_website,
            state="readonly",
            width=14,
            style="O4.TCombobox",
        )
        self.img_combo.grid(row=1, column=5, padx=5, pady=5, sticky=W)

        self.default_zl = tk.StringVar()
        self.default_zl.trace_add("write", self.update_cfg)
        tk.Label(
            self.frame_tile, anchor=W, text="Zoomlevel:", bg=UI.BG_COLOR, fg=UI.FG_COLOR
        ).grid(row=1, column=6, padx=5, pady=5, sticky=E + W)
        self.zl_combo = ttk.Combobox(
            self.frame_tile,
            values=self.zl_list,
            textvariable=self.default_zl,
            state="readonly",
            width=3,
            style="O4.TCombobox",
        )
        self.zl_combo.grid(row=1, column=7, padx=5, pady=5, sticky=W)

        # Second row (Base Folder)
        self.frame_folder.columnconfigure(1, weight=1)
        tk.Label(
            self.frame_folder, anchor=W, text="Base Folder:", bg=UI.BG_COLOR, fg=UI.FG_COLOR
        ).grid(row=0, column=0, padx=5, pady=5, sticky=E + W)
        self.custom_build_dir = tk.StringVar()
        self.custom_build_dir_entry = tk.Entry(
            self.frame_folder,
            bg=UI.ENTRY_BG,
            fg=UI.ENTRY_FG,
            textvariable=self.custom_build_dir,
            insertbackground=UI.FG_COLOR,
        )
        self.custom_build_dir_entry.grid(
            row=0, column=1, padx=0, pady=0, sticky=E + W
        )
        ttk.Button(
            self.frame_folder,
            takefocus=False,
            image=self.folder_icon,
            command=self.choose_custom_build_dir,
            style="Flat.TButton",
        ).grid(row=0, column=2, padx=0, pady=0, sticky=N + S + E + W)

        # Third row (Steps)
        for i in range(5):
            self.frame_steps.columnconfigure(i, weight=1)
        tk.Label(
            self.frame_steps,
            text="Run",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=0, column=0, columnspan=5, sticky=W + E)
        ttk.Button(
            self.frame_steps,
            text="Assemble Vector data",
            command=self.build_poly_file,
        ).grid(row=1, column=0, padx=5, pady=0, sticky=N + S + E + W)
        build_mesh_button = ttk.Button(
            self.frame_steps, text="Triangulate 3D Mesh"
        )  # ,command=self.build_mesh)
        build_mesh_button.grid(
            row=1, column=1, padx=5, pady=0, sticky=N + S + E + W
        )
        build_mesh_button.bind("<ButtonPress-1>", self.build_mesh)
        build_mesh_button.bind("<Shift-ButtonPress-1>", self.sort_mesh)
        mod_key = "<Command-ButtonPress-1>" if OsX else "<Control-ButtonPress-1>"
        build_mesh_button.bind(mod_key, self.community_mesh)
        build_masks_button = ttk.Button(
            self.frame_steps, text=" Draw Water Masks  "
        )  # ,command=self.build_masks)
        build_masks_button.grid(
            row=1, column=2, padx=5, pady=0, sticky=N + S + E + W
        )
        build_masks_button.bind("<ButtonPress-1>", self.build_masks)
        build_masks_button.bind("<Shift-ButtonPress-1>", self.build_masks)
        ttk.Button(
            self.frame_steps,
            text=" Build Imagery/DSF ",
            command=self.build_tile,
        ).grid(row=1, column=3, padx=5, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_steps, text="    All in one     ", command=self.build_all
        ).grid(row=1, column=4, padx=5, pady=0, sticky=N + S + E + W)

        # Support section
        self.frame_aux.columnconfigure(0, weight=1)
        tk.Label(
            self.frame_aux,
            text="Support",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=0, column=0, sticky=W + E)
        self.frame_aux_main = tk.Frame(
            self.frame_aux, border=0, padx=0, pady=0, bg=UI.BG_COLOR
        )
        self.frame_aux_main.grid(row=1, column=0, sticky=N + S + W + E)
        for i in range(8):
            self.frame_aux_main.columnconfigure(i, weight=1)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="Verify",
            command=self.check_dependencies,
            style="Compact.TButton",
        ).grid(row=0, column=0, padx=3, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="Config",
            command=self.open_config_window,
            style="Compact.TButton",
        ).grid(row=0, column=1, padx=3, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="Preview",
            command=self.open_earth_window,
            style="Compact.TButton",
        ).grid(row=0, column=2, padx=3, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="Custom ZL",
            command=self.open_custom_zl_window,
            style="Compact.TButton",
        ).grid(row=0, column=3, padx=3, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="Stop",
            command=self.set_red_flag,
            style="Compact.TButton",
        ).grid(row=0, column=4, padx=3, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="Cache",
            command=self.open_imagery_cache_window,
            style="Compact.TButton",
        ).grid(row=0, column=5, padx=3, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="GSI DEM",
            command=self.open_gsi_dem_window,
            style="Compact.TButton",
        ).grid(row=0, column=6, padx=3, pady=0, sticky=N + S + E + W)
        ttk.Button(
            self.frame_aux_main,
            takefocus=False,
            text="Exit",
            command=self.exit_prg,
            style="Compact.TButton",
        ).grid(row=0, column=7, padx=3, pady=0, sticky=N + S + E + W)

        # Fourth row (Progress bars and controls)
        # Label(self.frame_left,anchor=W,text="DSF/Masks progress",
        # bg="light green")
        self.progress_titles = {
            1: "Vector / mesh / masks",
            2: "Downloads",
            3: "DDS conversion",
        }
        self.pgrb1v = tk.IntVar()
        self.pgrb2v = tk.IntVar()
        self.pgrb3v = tk.IntVar()
        self.pgrbv = {1: self.pgrb1v, 2: self.pgrb2v, 3: self.pgrb3v}
        self.pgrb_detail = {
            1: tk.StringVar(value="Idle"),
            2: tk.StringVar(value="Idle"),
            3: tk.StringVar(value="Idle"),
        }
        self.pgrb_pct = {
            1: tk.StringVar(value="0%"),
            2: tk.StringVar(value="0%"),
            3: tk.StringVar(value="0%"),
        }
        for i in range(3):
            tk.Label(
                self.frame_bars,
                text=self.progress_titles[i + 1],
                fg=UI.FG_COLOR,
                bg=UI.BG_COLOR,
            ).grid(row=0, column=i, padx=5, pady=(0, 2), sticky=W + E)
        self.pgrb1 = ttk.Progressbar(
            self.frame_bars,
            mode="determinate",
            orient=HORIZONTAL,
            variable=self.pgrb1v,
        )
        self.pgrb1.grid(row=1, column=0, padx=5, pady=0, sticky=W + E)
        tk.Label(
            self.frame_bars,
            textvariable=self.pgrb_pct[1],
            fg=UI.FG_COLOR,
            bg=UI.BG_COLOR,
        ).grid(row=2, column=0, padx=5, pady=(0, 2), sticky=E)
        tk.Label(
            self.frame_bars,
            textvariable=self.pgrb_detail[1],
            fg=UI.FG_COLOR,
            bg=UI.BG_COLOR,
            anchor=W,
        ).grid(row=3, column=0, padx=5, pady=(0, 2), sticky=W + E)
        self.pgrb2 = ttk.Progressbar(
            self.frame_bars,
            mode="determinate",
            orient=HORIZONTAL,
            variable=self.pgrb2v,
        )
        self.pgrb2.grid(row=1, column=1, padx=5, pady=0, sticky=W + E)
        tk.Label(
            self.frame_bars,
            textvariable=self.pgrb_pct[2],
            fg=UI.FG_COLOR,
            bg=UI.BG_COLOR,
        ).grid(row=2, column=1, padx=5, pady=(0, 2), sticky=E)
        tk.Label(
            self.frame_bars,
            textvariable=self.pgrb_detail[2],
            fg=UI.FG_COLOR,
            bg=UI.BG_COLOR,
            anchor=W,
        ).grid(row=3, column=1, padx=5, pady=(0, 2), sticky=W + E)
        self.pgrb3 = ttk.Progressbar(
            self.frame_bars,
            mode="determinate",
            orient=HORIZONTAL,
            variable=self.pgrb3v,
        )
        self.pgrb3.grid(row=1, column=2, padx=5, pady=0, sticky=W + E)
        tk.Label(
            self.frame_bars,
            textvariable=self.pgrb_pct[3],
            fg=UI.FG_COLOR,
            bg=UI.BG_COLOR,
        ).grid(row=2, column=2, padx=5, pady=(0, 2), sticky=E)
        tk.Label(
            self.frame_bars,
            textvariable=self.pgrb_detail[3],
            fg=UI.FG_COLOR,
            bg=UI.BG_COLOR,
            anchor=W,
        ).grid(row=3, column=2, padx=5, pady=(0, 2), sticky=W + E)
        self.status_var = tk.StringVar(value="Idle")
        tk.Label(
            self.frame_bars,
            textvariable=self.status_var,
            fg=UI.FG_COLOR,
            bg=UI.BG_COLOR,
            anchor=W,
            justify=LEFT,
        ).grid(row=4, column=0, columnspan=3, padx=5, pady=(4, 0), sticky=W + E)

        # Console
        self.frame_console.rowconfigure(0, weight=0)
        self.frame_console.rowconfigure(1, weight=1)
        self.frame_console.columnconfigure(0, weight=1)

        self.btn_clear = ttk.Button(
            self.frame_console,
            text="Clear",
            command=self.clear_console,
            style="Flat.TButton",
            takefocus=False,
        )
        self.btn_clear.grid(row=0, column=0, padx=5, pady=2, sticky=E)

        self.console = tk.Text(self.frame_console, bd=0, bg=UI.ENTRY_BG, fg=UI.FG_COLOR, insertbackground=UI.FG_COLOR)
        self.console.grid(row=1, column=0, sticky=N + S + E + W)

        # Update
        self.console_queue = queue.Queue()
        self.console_update()
        self.pgrb_queue = queue.Queue()
        self.pgrb_update()
        self.status_update()

        # Redirection
        self.stdout_orig = sys.stdout
        sys.stdout = self

        # reinitialization from last visit
        try:
            f = open(
                os.path.join(FNAMES.Ortho4XP_dir, ".last_gui_params.txt"), "r"
            )
            (lat, lon, default_website, default_zl) = f.readline().split()
            custom_build_dir = f.readline().strip()
            self.lat.set(lat)
            self.lon.set(lon)
            self.default_website.set(default_website)
            self.default_zl.set(default_zl)
            self.custom_build_dir.set(custom_build_dir)
            f.close()
        except:
            self.lat.set(48)
            self.lon.set(-6)
            self.default_website.set("BI")
            self.default_zl.set(16)
            self.custom_build_dir.set("")

    # GUI methods
    def clear_console(self):
        self.console_queue.put(None)

    def write(self, line):
        self.console_queue.put(line)

    def flush(self):
        return

    def console_update(self):
        try:
            while 1:
                line = self.console_queue.get_nowait()
                at_bottom = self.console.yview()[1] >= 0.99
                if line is None:
                    self.console.delete(1.0, END)
                else:
                    self.console.insert(END, str(line))
                if at_bottom:
                    self.console.see(END)
                self.console.update_idletasks()
        except queue.Empty:
            pass
        self.callback_console = self.after(100, self.console_update)

    def pgrb_update(self):
        try:
            while 1:
                item = self.pgrb_queue.get_nowait()
                if len(item) == 3:
                    (nbr, value, message) = item
                else:
                    (nbr, value) = item
                    message = None
                self.pgrbv[nbr].set(value)
                self.pgrb_pct[nbr].set(f"{value}%")
                if message:
                    self.pgrb_detail[nbr].set(str(message))
        except queue.Empty:
            pass
        self.callback_pgrb = self.after(100, self.pgrb_update)

    def status_update(self):
        try:
            while 1:
                self.status_var.set(self.status_queue.get_nowait())
        except queue.Empty:
            pass
        try:
            while 1:
                label, result, was_cancelled = self.stage_result_queue.get_nowait()
                if was_cancelled:
                    self.status_var.set(_ui_text(f"Cancelled: {label}", f"キャンセル: {label}"))
                elif result == OSM.OSM_DEGRADED:
                    self.status_var.set(_ui_text("Completed as degraded", "degraded状態で完了"))
                elif result == OSM.OSM_COMPLETE:
                    self.status_var.set(_ui_text(f"Completed: {label}", f"完了: {label}"))
                else:
                    self.status_var.set(_ui_text(f"Failed: {label}", f"失敗: {label}"))
        except queue.Empty:
            pass
        self.callback_status = self.after(100, self.status_update)

    def tile_change(self, *args):
        # HACK : user preference is to not trash custom_dem and zone_list on 
        # tile change. Instead added a new shortcut for trashing all high zl 
        # list in the custom ZL window at once.
        return
        CFG.custom_dem = ""
        try:
            self.config_window.v_["custom_dem"].set("")
        except:
            pass
        CFG.zone_list = []

    def update_cfg(self, *args):
        if self.default_website.get():
            CFG.default_website = str(self.default_website.get())
        if self.default_zl.get():
            CFG.default_zl = int(self.default_zl.get())

    def get_lat_lon(self, check=True):
        error_string = ""
        try:
            lat = int(self.lat.get())
            if lat < -85 or lat > 84:
                error_string += (
                    "Latitude out of range (-85,84) for webmercator grid. "
                )
        except:
            error_string += "Latitude wrongly encoded. "
        try:
            lon = int(self.lon.get())
            if lon < -180 or lon > 179:
                error_string += "Longitude out of range (-180,179)."
        except:
            error_string += "Longitude wrongly encoded."
        if error_string and check:
            UI.vprint(0, "Error: " + error_string)
            return None
        elif error_string:
            return (48, -6)
        return (lat, lon)

    def tile_from_interface(self):
        try:
            (lat, lon) = self.get_lat_lon()
            # Current GUI and application settings are authoritative here.
            # Per-tile configuration is loaded explicitly from the config window;
            # reading it implicitly would silently override the user's current
            # imagery, zoom level, and other settings before every build.
            return CFG.Tile(lat, lon, str(self.custom_build_dir.get()))
        except:
            raise Exception

    def _run_background_stage(self, label, target, *args):
        result = 0
        try:
            result = target(*args)
        except Exception as error:
            UI.vprint(0, f"ERROR: {label} failed unexpectedly: {error}")
        finally:
            # Some legacy auxiliary actions do not reset this flag themselves.
            was_cancelled = bool(
                getattr(UI, "last_operation_cancelled", False)
                or UI.is_cancel_requested()
            )
            UI.is_working = 0
            self.stage_result_queue.put((label, result, was_cancelled))
            if getattr(UI, "active_cancel_event", None) is not None:
                UI.end_operation()

    def _start_background_stage(self, label, target, *args):
        if getattr(self, "working_thread", None) is not None and self.working_thread.is_alive():
            message = _ui_text(
                "A process is already running.",
                "すでに別の処理を実行中です。",
            )
            UI.vprint(0, message)
            self.status_var.set(message)
            return 0
        # Do not let a previous operation's stop state leak into this action's
        # completion status; the All in one token is reserved immediately
        # below so a new Stop request has a stable target.
        UI.last_operation_cancelled = False
        UI.red_flag = False
        UI.cancel_reason = None
        if target is TILE.build_all:
            # Reserve the token before starting the thread so Stop cannot win
            # the small window before _start_full_pipeline initializes it.
            UI.begin_operation(threading.Event())
        self.status_var.set(_ui_text(f"Running: {label}", f"実行中: {label}"))
        self.working_thread = threading.Thread(
            target=self._run_background_stage,
            args=(label, target, *args),
        )
        self.working_thread.start()
        return 1

    def build_poly_file(self):
        try:
            tile = self.tile_from_interface()
            tile.make_dirs()
        except:
            UI.vprint(1, "Process aborted.\n")
            return 0
        return self._start_background_stage("Vector data", VMAP.build_poly_file, tile)

    def build_mesh(self, event):
        try:
            tile = self.tile_from_interface()
            tile.make_dirs()
        except:
            UI.vprint(1, "Process aborted.\n")
            return 0
        return self._start_background_stage("Mesh", MESH.build_mesh, tile)

    def sort_mesh(self, event):
        try:
            tile = self.tile_from_interface()
            tile.make_dirs()
        except:
            UI.vprint(1, "Process aborted.\n")
            return 0
        return self._start_background_stage("Sort mesh", MESH.sort_mesh, tile)

    def community_mesh(self, event):
        try:
            tile = self.tile_from_interface()
            tile.make_dirs()
        except:
            UI.vprint(1, "Process aborted.\n")
            return 0
        return self._start_background_stage("Community mesh", MESH.community_mesh, tile)

    def build_masks(self, event):
        for_imagery = "Shift" in str(event) or "shift" in str(event)
        try:
            tile = self.tile_from_interface()
            tile.make_dirs()
        except:
            UI.vprint(1, "Process aborted.\n")
            return 0
        return self._start_background_stage("Masks", MASK.build_masks, tile, for_imagery)

    def build_tile(self):
        try:
            tile = self.tile_from_interface()
            tile.make_dirs()
        except:
            UI.vprint(1, "Process aborted.\n")
            return 0
        return self._start_background_stage("Tile", TILE.build_tile, tile)

    def build_all(self):
        try:
            tile = self.tile_from_interface()
            tile.make_dirs()
        except:
            UI.vprint(1, "Process aborted.\n")
            return 0
        return self._start_background_stage("All steps", TILE.build_all, tile)

    def choose_custom_build_dir(self):
        tmp = filedialog.askdirectory()
        if tmp and not tmp.endswith("/"):
            tmp += "/"
        self.custom_build_dir.set(tmp)

    def open_config_window(self):
        try:
            self.config_window.lift()
            return 1
        except:
            try:
                (lat, lon) = self.get_lat_lon()
            except:
                return 0
            self.config_window = CFG.Ortho4XP_Config(self)
            return 1

    def open_earth_window(self):
        try:
            self.earth_window.lift()
            return 1
        except:
            try:
                (lat, lon) = self.get_lat_lon(check=False)
            except:
                (lat, lon) = (48, -6)
            self.earth_window = Ortho4XP_Earth_Preview(self, lat, lon)
            return 1

    def open_custom_zl_window(self):
        try:
            self.custom_zl_window.lift()
            return 1
        except:
            try:
                (lat, lon) = self.get_lat_lon()
            except:
                return 0
            self.custom_zl_window = Ortho4XP_Custom_ZL(self, lat, lon)
            return 1

    def open_imagery_cache_window(self):
        try:
            self.imagery_cache_window.lift()
            return 1
        except Exception:
            self.imagery_cache_window = Ortho4XP_Imagery_Cache(self)
            return 1

    def open_gsi_dem_window(self):
        try:
            self.gsi_dem_window.lift()
            return 1
        except Exception:
            self.gsi_dem_window = Ortho4XP_GSI_DEM(self)
            return 1

    def set_red_flag(self):
        cache_window = getattr(self, "imagery_cache_window", None)
        cache_running = bool(
            cache_window is not None and getattr(cache_window, "running", False)
        )
        gsi_window = getattr(self, "gsi_dem_window", None)
        gsi_running = bool(
            gsi_window is not None
            and getattr(gsi_window, "worker_thread", None) is not None
            and gsi_window.worker_thread.is_alive()
        )
        if cache_running:
            cache_window.request_cancel()
        if gsi_running:
            gsi_window.request_cancel()
        worker = getattr(self, "working_thread", None)
        worker_running = worker is not None and worker.is_alive()
        if worker_running:
            UI.cancel_operation("user")
        if cache_running or gsi_running or worker_running:
            self.status_var.set(
                _ui_text(
                    "Stop requested. Waiting for the current process to stop...",
                    "停止を要求しました。現在の処理が停止するまでお待ちください...",
                )
            )
            return
        UI.cancel_operation("user")
        self.status_var.set(
            _ui_text(
                "Stop requested. Waiting for the current step to stop...",
                "停止を要求しました。現在の処理が停止するまでお待ちください...",
            )
        )

    def check_dependencies(self):
        UI.vprint(0, _ui_text("\nChecking dependencies...", "\n依存関係を確認しています..."))
        all_found = True
        configured_dds_converter = getattr(UI, "dds_converter", "nvcompress")
        needs_ashelper = OsX and (
            configured_dds_converter == "TextureConverter"
            or getattr(IMG, "upscale_backend", "none") != "none"
            or getattr(UI, "use_gpu_acceleration", False)
        )

        tools = {
            "gdal_translate": ("gdal_translate", "GDAL (for geotagging/conversion)"),
            "gdalwarp": ("gdalwarp", "GDAL (for reprojecting)"),
            "7z": (OVL.unzip_cmd.strip(), "7-Zip (for DSF archives)"),
            "DSFTool": (OVL.dsftool_cmd.strip(), "bundled DSFTool (for overlays)"),
            "Triangle4XP": (MESH.Triangle4XP_cmd.strip(), "bundled Triangle4XP (for meshes)"),
        }
        required_tools = set(tools)
        if OsX:
            tools["ASHelper"] = (
                os.path.join(FNAMES.Utils_dir, "mac", "ASHelper"),
                "bundled ASHelper (for Apple Silicon conversion/upscaling)",
            )
            if configured_dds_converter == "magick":
                tools["magick"] = ("magick", "ImageMagick (configured DDS converter)")
                required_tools.add("magick")
            elif configured_dds_converter == "nvcompress":
                tools["nvcompress"] = (
                    getattr(IMG, "dds_convert_cmd", "nvcompress"),
                    "NVIDIA Texture Tools (configured DDS converter)",
                )
                required_tools.add("nvcompress")
            if needs_ashelper:
                required_tools.add("ASHelper")
        else:
            tools["nvcompress"] = (
                getattr(IMG, "dds_convert_cmd", "nvcompress"),
                "NVIDIA Texture Tools (configured DDS converter)",
            )
            required_tools.add("nvcompress")

        for label, (candidate, desc) in tools.items():
            candidate = str(candidate).strip()
            path = (
                shutil.which(candidate)
                if os.path.basename(candidate) == candidate
                else candidate
            )
            if path and os.path.isfile(path) and os.access(path, os.X_OK):
                suffix = "" if label in required_tools else " (optional)"
                UI.vprint(
                    0,
                    _ui_text(
                        f"  [OK] {label} found{suffix}: {path}",
                        f"  [OK] {label} を検出しました{suffix}: {path}",
                    ),
                )
            else:
                suffix = "" if label in required_tools else " (optional)"
                UI.vprint(
                    0,
                    _ui_text(
                        f"  [!!] {label} NOT FOUND{suffix} ({desc})",
                        f"  [!!] {label} が見つかりません{suffix} ({desc})",
                    ),
                )
                if label in required_tools:
                    all_found = False

        python_modules = ("numpy", "PIL", "requests", "shapely", "rtree", "skfmm", "cv2", "osgeo")
        import importlib
        for module_name in python_modules:
            try:
                importlib.import_module(module_name)
            except Exception as error:
                UI.vprint(
                    0,
                    _ui_text(
                        f"  [!!] Python module {module_name} NOT FOUND ({error})",
                        f"  [!!] Pythonモジュール {module_name} が見つかりません ({error})",
                    ),
                )
                all_found = False
            else:
                UI.vprint(
                    0,
                    _ui_text(
                        f"  [OK] Python module {module_name} available",
                        f"  [OK] Pythonモジュール {module_name} を利用できます",
                    ),
                )

        scenery_root = getattr(OVL, "custom_overlay_src", "")
        scenery_roots = FNAMES.global_scenery_roots(scenery_root)
        resolved_scenery_root = FNAMES.resolve_global_scenery_root(scenery_root)
        if scenery_root and os.path.isdir(scenery_root):
            UI.vprint(
                0,
                _ui_text(
                    f"  [OK] Global Scenery root found: {scenery_root}",
                    f"  [OK] Global Sceneryのルートを検出しました: {scenery_root}",
                ),
            )
            if resolved_scenery_root is not None:
                UI.vprint(
                    0,
                    _ui_text(
                        f"  [OK] Global Scenery hierarchy resolved: {resolved_scenery_root}",
                        f"  [OK] Global Sceneryの配置を解決しました: {resolved_scenery_root}",
                    ),
                )
            elif len(scenery_roots) > 1:
                UI.vprint(
                    0,
                    _ui_text(
                        "  [!!] Global Scenery is ambiguous; choose one scenery package:",
                        "  [!!] Global Sceneryの候補が複数あります。1つのシーナリーパッケージを指定してください:",
                    ),
                )
                for root in scenery_roots:
                    UI.vprint(0, f"       {root}")
                all_found = False
            else:
                UI.vprint(
                    0,
                    _ui_text(
                        "  [!!] Global Scenery Earth nav data directory could not be resolved",
                        "  [!!] Global SceneryのEarth nav dataを解決できませんでした",
                    ),
                )
                all_found = False
        else:
            UI.vprint(
                0,
                _ui_text(
                    f"  [!!] Global Scenery root NOT FOUND: {scenery_root or '(empty)'}",
                    f"  [!!] Global Sceneryのルートが見つかりません: {scenery_root or '(空のパス)'}",
                ),
            )
            all_found = False
        
        if all_found:
            UI.vprint(
                0,
                _ui_text(
                    "All essential dependencies are satisfied!\n",
                    "必要な依存関係はすべて揃っています。\n",
                ),
            )
        else:
            UI.vprint(
                0,
                _ui_text(
                    "Some dependencies are missing. Please install them via Homebrew.\n",
                    "不足している依存関係があります。Homebrewでインストールしてください。\n",
                ),
            )
            if OsX:
                UI.vprint(
                    0,
                    _ui_text(
                        "Try: brew install gdal imagemagick\n",
                        "例: brew install gdal imagemagick\n",
                    ),
                )
        return 1 if all_found else 0

    def _save_gui_params(self):
        try:
            f = open(
                os.path.join(FNAMES.Ortho4XP_dir, ".last_gui_params.txt"), "w"
            )
            f.write(
                self.lat.get()
                + " "
                + self.lon.get()
                + " "
                + self.default_website.get()
                + " "
                + self.default_zl.get()
                + "\n"
            )
            f.write(self.custom_build_dir.get())
            f.close()
        except:
            pass

    def _finish_exit(self):
        worker = getattr(self, "working_thread", None)
        # A partially constructed Tk test double has no ``tk`` attribute;
        # tkinter's __getattr__ would recurse while probing an absent window.
        cache_window = self.__dict__.get("imagery_cache_window")
        cache_worker = (
            getattr(cache_window, "worker_thread", None)
            if cache_window is not None
            else None
        )
        gsi_window = self.__dict__.get("gsi_dem_window")
        gsi_worker = (
            getattr(gsi_window, "worker_thread", None)
            if gsi_window is not None
            else None
        )
        if (worker is not None and worker.is_alive()) or (
            cache_worker is not None and cache_worker.is_alive()
        ) or (
            gsi_worker is not None and gsi_worker.is_alive()
        ):
            self.status_var.set(
                _ui_text(
                    "Stopping the current process before exit...",
                    "終了前に現在の処理が停止するまでお待ちください...",
                )
            )
            self._exit_poll_id = self.after(100, self._finish_exit)
            return
        if worker is not None:
            worker.join(timeout=0)
        for callback_name in ("callback_pgrb", "callback_status", "callback_console"):
            callback = getattr(self, callback_name, None)
            if callback is not None:
                try:
                    self.after_cancel(callback)
                except Exception:
                    pass
        sys.stdout = self.stdout_orig
        self.destroy()

    def exit_prg(self):
        if getattr(self, "_exit_requested", False):
            return
        self._save_gui_params()
        worker = getattr(self, "working_thread", None)
        cache_window = getattr(self, "imagery_cache_window", None)
        gsi_window = getattr(self, "gsi_dem_window", None)
        cache_running = bool(
            cache_window is not None and getattr(cache_window, "running", False)
        )
        gsi_running = bool(
            gsi_window is not None
            and getattr(gsi_window, "worker_thread", None) is not None
            and gsi_window.worker_thread.is_alive()
        )
        if cache_running:
            cache_window.request_cancel()
        if gsi_running:
            gsi_window.request_cancel()
        if worker is not None and worker.is_alive():
            UI.cancel_operation("exit")
        cache_worker = (
            getattr(cache_window, "worker_thread", None)
            if cache_window is not None
            else None
        )
        gsi_worker = (
            getattr(gsi_window, "worker_thread", None)
            if gsi_window is not None
            else None
        )
        if (
            (worker is not None and worker.is_alive())
            or cache_running
            or (cache_worker is not None and cache_worker.is_alive())
            or gsi_running
            or (gsi_worker is not None and gsi_worker.is_alive())
        ):
            self._exit_requested = True
            self.status_var.set(
                _ui_text(
                    "Stop requested. Waiting for the current process before exit...",
                    "停止を要求しました。終了前に現在の処理の完了を待っています...",
                )
            )
            self._exit_poll_id = self.after(100, self._finish_exit)
            return
        self._finish_exit()

################################################################################
class Ortho4XP_GSI_DEM(tk.Toplevel):
    """Manage local GSI archives and build custom DEM rasters."""

    def __init__(self, parent):
        tk.Toplevel.__init__(self, parent)
        self.parent = parent
        self.title(_ui_text("GSI DEM", "GSI DEM"))
        self.resizable(True, True)
        self.minsize(720, 520)
        self.worker_thread = None
        self.cancel_event = None
        self.result_queue = queue.Queue()
        self.last_build_result = None

        defaults = GSI.default_paths(os.path.abspath(FNAMES.Ortho4XP_dir))
        self.input_dir = tk.StringVar(value=str(defaults.input_dir))
        self.import_dir = tk.StringVar()
        self.output_dir = tk.StringVar(value=str(defaults.output_dir))
        self.resolution = tk.StringVar(value="auto")
        self.storage_format_labels = {
            "compact_int16": _ui_text(
                "Compact Int16 (0.25m)", "軽量Int16（0.25m）"
            ),
            "float32_legacy": _ui_text(
                "Float32 legacy", "従来Float32"
            ),
        }
        configured_storage_format = self._configured_storage_format()
        self.storage_format = tk.StringVar(
            value=self.storage_format_labels.get(
                configured_storage_format, self.storage_format_labels["compact_int16"]
            )
        )
        self.hgt_tiles = tk.StringVar()
        self.make_vrt = tk.BooleanVar(value=True)
        self.overwrite = tk.BooleanVar(value=False)
        self.bbox_vars = [tk.StringVar() for _ in range(4)]
        self.status_var = tk.StringVar(value=_ui_text("Idle", "待機中"))

        self.columnconfigure(1, weight=1)
        self.rowconfigure(4, weight=1)

        ttk.Label(
            self,
            text=_ui_text("GSI input management", "GSI入力データ管理"),
        ).grid(row=0, column=0, columnspan=3, padx=8, pady=(8, 3), sticky=W)
        ttk.Label(self, text=_ui_text("Input folder", "入力フォルダ")).grid(
            row=1, column=0, padx=8, pady=3, sticky=E
        )
        ttk.Entry(self, textvariable=self.input_dir).grid(
            row=1, column=1, padx=3, pady=3, sticky=E + W
        )
        ttk.Button(
            self,
            text=_ui_text("Choose", "選択"),
            command=self.choose_input_dir,
        ).grid(row=1, column=2, padx=8, pady=3, sticky=W)

        ttk.Label(self, text=_ui_text("Import from", "取り込み元")).grid(
            row=2, column=0, padx=8, pady=3, sticky=E
        )
        ttk.Entry(self, textvariable=self.import_dir).grid(
            row=2, column=1, padx=3, pady=3, sticky=E + W
        )
        ttk.Button(
            self,
            text=_ui_text("Import ZIPs", "ZIPを取り込む"),
            command=self.choose_import_dir,
        ).grid(row=2, column=2, padx=8, pady=3, sticky=W)

        management_frame = ttk.Frame(self)
        management_frame.grid(row=3, column=0, columnspan=3, padx=8, pady=5, sticky=E + W)
        management_frame.columnconfigure(1, weight=1)
        ttk.Button(
            management_frame,
            text=_ui_text("Scan input", "入力をスキャン"),
            command=self.scan_input,
        ).grid(row=0, column=0, padx=(0, 6), sticky=W)
        self.summary_label = ttk.Label(
            management_frame,
            text=_ui_text("No catalog scan yet", "まだcatalogをスキャンしていません"),
        )
        self.summary_label.grid(row=0, column=1, sticky=W)

        list_frame = ttk.Frame(self)
        list_frame.grid(row=4, column=0, columnspan=3, padx=8, pady=3, sticky=N + S + E + W)
        list_frame.columnconfigure(0, weight=1)
        list_frame.rowconfigure(0, weight=1)
        ttk.Label(
            list_frame,
            text=_ui_text(
                "Third-level mesh codes (multiple selection)",
                "3次メッシュコード（複数選択可）",
            ),
        ).grid(row=0, column=0, columnspan=2, sticky=W)
        self.mesh_list = tk.Listbox(list_frame, selectmode="extended", height=8)
        self.mesh_list.grid(row=1, column=0, sticky=N + S + E + W)
        mesh_scroll = ttk.Scrollbar(
            list_frame, orient="vertical", command=self.mesh_list.yview
        )
        mesh_scroll.grid(row=1, column=1, sticky=N + S)
        self.mesh_list.configure(yscrollcommand=mesh_scroll.set)

        build_frame = ttk.LabelFrame(
            self,
            text=_ui_text("Build", "生成"),
        )
        build_frame.grid(row=5, column=0, columnspan=3, padx=8, pady=5, sticky=E + W)
        build_frame.columnconfigure(1, weight=1)
        ttk.Label(build_frame, text=_ui_text("Output folder", "出力フォルダ")).grid(
            row=0, column=0, padx=5, pady=3, sticky=E
        )
        ttk.Entry(build_frame, textvariable=self.output_dir).grid(
            row=0, column=1, padx=3, pady=3, sticky=E + W
        )
        ttk.Button(
            build_frame,
            text=_ui_text("Choose", "選択"),
            command=self.choose_output_dir,
        ).grid(row=0, column=2, padx=5, pady=3, sticky=W)
        ttk.Label(build_frame, text=_ui_text("Resolution", "解像度")).grid(
            row=1, column=0, padx=5, pady=3, sticky=E
        )
        ttk.Combobox(
            build_frame,
            textvariable=self.resolution,
            values=("auto", "1m", "5m", "10m"),
            state="readonly",
            width=10,
        ).grid(row=1, column=1, padx=3, pady=3, sticky=W)
        ttk.Label(build_frame, text=_ui_text("Storage format", "保存形式")).grid(
            row=2, column=0, padx=5, pady=3, sticky=E
        )
        ttk.Combobox(
            build_frame,
            textvariable=self.storage_format,
            values=tuple(self.storage_format_labels.values()),
            state="readonly",
            width=24,
        ).grid(row=2, column=1, padx=3, pady=3, sticky=W)
        ttk.Label(
            build_frame,
            text=_ui_text("HGT tiles (optional, comma-separated)", "HGTタイル（任意、カンマ区切り）"),
        ).grid(row=3, column=0, padx=5, pady=3, sticky=E)
        ttk.Entry(build_frame, textvariable=self.hgt_tiles).grid(
            row=3, column=1, padx=3, pady=3, sticky=E + W
        )
        ttk.Label(
            build_frame,
            text=_ui_text(
                "BBox S W N E (optional; S W = one-degree tile)",
                "矩形 S W N E（任意、S Wのみで1度四方）",
            ),
        ).grid(row=4, column=0, padx=5, pady=3, sticky=E)
        bbox_frame = ttk.Frame(build_frame)
        bbox_frame.grid(row=4, column=1, columnspan=2, padx=3, pady=3, sticky=W)
        for index, variable in enumerate(self.bbox_vars):
            ttk.Entry(bbox_frame, textvariable=variable, width=10).grid(
                row=0, column=index, padx=(0, 3)
            )
        ttk.Checkbutton(
            build_frame,
            text=_ui_text("Create VRT", "VRTを作成"),
            variable=self.make_vrt,
        ).grid(row=5, column=1, padx=3, pady=3, sticky=W)
        ttk.Checkbutton(
            build_frame,
            text=_ui_text("Allow overwrite", "上書きを許可"),
            variable=self.overwrite,
        ).grid(row=5, column=2, padx=3, pady=3, sticky=W)

        self.progress_var = tk.DoubleVar(value=0.0)
        ttk.Progressbar(
            self,
            variable=self.progress_var,
            maximum=100,
        ).grid(row=6, column=0, columnspan=3, padx=8, pady=(3, 0), sticky=E + W)
        ttk.Label(self, textvariable=self.status_var).grid(
            row=7, column=0, columnspan=3, padx=8, pady=3, sticky=W
        )
        button_frame = ttk.Frame(self)
        button_frame.grid(row=8, column=0, columnspan=3, padx=8, pady=(3, 8), sticky=E + W)
        self.build_button = ttk.Button(
            button_frame,
            text=_ui_text("Build GSI DEM", "GSI DEMを生成"),
            command=self.build_dem,
        )
        self.build_button.pack(side="left", padx=3)
        self.apply_button = ttk.Button(
            button_frame,
            text=_ui_text("Use as custom_dem", "custom_demに適用"),
            command=self.apply_custom_dem,
            state="disabled",
        )
        self.apply_button.pack(side="left", padx=3)
        self.cancel_button = ttk.Button(
            button_frame,
            text=_ui_text("Cancel", "キャンセル"),
            command=self.request_cancel,
            state="disabled",
        )
        self.cancel_button.pack(side="left", padx=3)
        ttk.Button(
            button_frame,
            text=_ui_text("Close", "閉じる"),
            command=self.close,
        ).pack(side="right", padx=3)
        self.protocol("WM_DELETE_WINDOW", self.close)
        self._poll_queue()
        self._refresh_mesh_codes()

    def _configured_storage_format(self):
        coords = self.parent.get_lat_lon()
        if coords is None:
            return CFG.gsi_dem_storage_format
        tile = CFG.Tile(*coords, self.parent.custom_build_dir.get())
        config_file = tile._find_config()
        if config_file:
            tile.read_from_config(config_file)
        return tile.gsi_dem_storage_format

    def choose_input_dir(self):
        selected = filedialog.askdirectory(parent=self, title=_ui_text("Choose GSI input folder", "GSI入力フォルダを選択"))
        if selected:
            self.input_dir.set(selected)
            self._refresh_mesh_codes()

    def choose_import_dir(self):
        selected = filedialog.askdirectory(parent=self, title=_ui_text("Choose source folder", "取り込み元フォルダを選択"))
        if selected:
            self.import_dir.set(selected)
            self.import_zips()

    def choose_output_dir(self):
        selected = filedialog.askdirectory(parent=self, title=_ui_text("Choose output folder", "出力フォルダを選択"))
        if selected:
            self.output_dir.set(selected)

    def _refresh_mesh_codes(self):
        try:
            catalog = GSI.load_catalog(Path(self.input_dir.get()) / "catalog.json")
        except Exception:
            return
        codes = sorted(
            {
                str(code)
                for entry in catalog.get("entries", [])
                if entry.get("status") == "ready"
                for code in entry.get("mesh_codes", [])
                if len(str(code)) == 8
            }
        )
        self.mesh_list.delete(0, END)
        for code in codes:
            self.mesh_list.insert(END, code)

    def _set_running(self, running):
        state = "disabled" if running else "normal"
        for button in (self.build_button, self.apply_button):
            if button is self.apply_button and self.last_build_result is None:
                button_state = "disabled"
            else:
                button_state = state
            button.configure(state=button_state)
        self.cancel_button.configure(state="normal" if running else "disabled")

    def _begin_worker(self, label, target, *args, **kwargs):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            return 0
        self.cancel_event = threading.Event()
        self.last_build_result = None
        self.apply_button.configure(state="disabled")
        self._set_running(True)
        self.progress_var.set(0)
        self.status_var.set(_ui_text(f"Running: {label}", f"実行中: {label}"))

        def worker():
            try:
                value = target(
                    *args,
                    progress=self._progress_callback,
                    cancel_event=self.cancel_event,
                    **kwargs,
                )
                self.result_queue.put(("result", value, None))
            except GSI.GSICancelled:
                self.result_queue.put(("cancelled", None, None))
            except Exception as error:
                self.result_queue.put(("error", None, error))

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()
        return 1

    def _progress_callback(self, stage, completed, total, message):
        self.result_queue.put(("progress", (stage, completed, total, message), None))

    def import_zips(self):
        if not self.import_dir.get():
            self.status_var.set(_ui_text("Choose an import folder first", "取り込み元フォルダを選択してください"))
            return 0
        return self._begin_worker(
            "GSI import",
            GSI.import_gsi_archives,
            Path(self.import_dir.get()),
            Path(self.input_dir.get()),
        )

    def scan_input(self):
        return self._begin_worker(
            "GSI scan",
            GSI.scan_gsi_input,
            Path(self.input_dir.get()),
            write_catalog=True,
            incremental=True,
        )

    def _build_options(self):
        selected = tuple(
            self.mesh_list.get(index) for index in self.mesh_list.curselection()
        )
        bbox_values = [variable.get().strip() for variable in self.bbox_vars]
        bbox = None
        if any(bbox_values):
            if not bbox_values[0] or not bbox_values[1]:
                raise GSI.GSIError("BBox requires south and west")
            if any(bbox_values[2:]) and not all(bbox_values):
                raise GSI.GSIError("BBox requires north and east together")
            try:
                south, west = (float(value) for value in bbox_values[:2])
                if all(bbox_values[2:]):
                    bbox = tuple(float(value) for value in bbox_values)
                else:
                    bbox = (south, west, south + 1.0, west + 1.0)
            except ValueError as error:
                raise GSI.GSIError("BBox values must be decimal degrees") from error
        hgt_tiles = tuple(
            value.strip().upper()
            for value in self.hgt_tiles.get().split(",")
            if value.strip()
        )
        storage_format = next(
            (
                value
                for value, label in self.storage_format_labels.items()
                if label == self.storage_format.get()
            ),
            "compact_int16",
        )
        return GSI.GSIOptions(
            input_dir=Path(self.input_dir.get()),
            output_dir=Path(self.output_dir.get()),
            mesh_codes=selected,
            bbox=bbox,
            resolution=self.resolution.get(),
            make_vrt=bool(self.make_vrt.get()),
            hgt_tiles=hgt_tiles,
            overwrite=bool(self.overwrite.get()),
            storage_format=storage_format,
        )

    def build_dem(self):
        try:
            options = self._build_options()
        except Exception as error:
            self.status_var.set(_ui_text(f"Invalid settings: {error}", f"設定が不正です: {error}"))
            return 0
        return self._begin_worker("GSI DEM build", GSI.build_gsi_dem, options)

    def apply_custom_dem(self):
        if self.last_build_result is None:
            return 0
        path = self.last_build_result.recommended_custom_dem
        if not path:
            self.status_var.set(_ui_text("No custom DEM output is available", "custom DEMの出力がありません"))
            return 0
        CFG.custom_dem = path
        config_window = getattr(self.parent, "config_window", None)
        if config_window is not None:
            try:
                config_window.v_["custom_dem"].set(path)
            except Exception:
                pass
        self.status_var.set(_ui_text(f"custom_dem set to {path}", f"custom_demを設定しました: {path}"))
        return 1

    def request_cancel(self):
        if self.cancel_event is not None:
            self.cancel_event.set()
            self.status_var.set(_ui_text("Cancellation requested...", "キャンセルを要求しました..."))

    def _poll_queue(self):
        try:
            while True:
                kind, value, error = self.result_queue.get_nowait()
                if kind == "progress":
                    stage, completed, total, message = value
                    self.progress_var.set(
                        (completed / total * 100.0) if total else 0.0
                    )
                    stage_labels = {
                        "import": ("Import", "取り込み"),
                        "scan": ("Scan", "スキャン"),
                        "build": ("Build", "生成"),
                        "complete": ("Complete", "完了"),
                    }
                    english_stage, japanese_stage = stage_labels.get(
                        stage, (stage, stage)
                    )
                    english_message = str(message)
                    japanese_message = english_message
                    localized_prefix = False
                    for prefix, japanese_prefix in (
                        ("Verify: ", "検証: "),
                        ("Build: ", "生成: "),
                        ("Complete: ", "完了: "),
                        ("Failed: ", "失敗: "),
                    ):
                        if english_message.startswith(prefix):
                            japanese_message = (
                                japanese_prefix + english_message[len(prefix) :]
                            )
                            localized_prefix = True
                            break
                    if not localized_prefix and english_message == "Finalized":
                        japanese_message = "最終処理完了"
                    self.status_var.set(
                        _ui_text(
                            f"{english_stage}: {english_message}",
                            f"{japanese_stage}: {japanese_message}",
                        )
                    )
                elif kind == "result":
                    self._set_running(False)
                    if isinstance(value, GSI.GSIScanResult):
                        self.summary_label.configure(
                            text=_ui_text(
                                f"ZIPs {value.zip_count}; products {value.product_counts}; dates {value.date_counts}; candidate/unused/duplicate {value.selection_counts.get('candidate', 0)}/{value.selection_counts.get('unused', 0)}/{value.selection_counts.get('duplicate', 0)}; quarantine {value.quarantined}; invalid {value.invalid}; modified {value.modified}; missing {value.missing}",
                                f"ZIP {value.zip_count}件、製品 {value.product_counts}、日付 {value.date_counts}、候補/未使用/重複 {value.selection_counts.get('candidate', 0)}/{value.selection_counts.get('unused', 0)}/{value.selection_counts.get('duplicate', 0)}、隔離 {value.quarantined}、不正 {value.invalid}、変更 {value.modified}、欠落 {value.missing}",
                            )
                        )
                        self._refresh_mesh_codes()
                        self.status_var.set(_ui_text("Scan completed", "スキャン完了"))
                    elif isinstance(value, GSI.GSIImportResult):
                        self.summary_label.configure(
                            text=_ui_text(
                                f"ZIPs {value.zip_count}; products {value.product_counts}; dates {value.date_counts}; imported {value.imported}; duplicates {value.skipped_duplicates}; quarantine {value.quarantined}",
                                f"ZIP {value.zip_count}件、製品 {value.product_counts}、日付 {value.date_counts}、取り込み {value.imported}、重複 {value.skipped_duplicates}、隔離 {value.quarantined}",
                            )
                        )
                        self._refresh_mesh_codes()
                        self.status_var.set(
                            _ui_text(
                                "Import cancelled (partial results saved)" if value.cancelled else "Import completed",
                                "取り込みをキャンセルしました（部分結果を保存済み）" if value.cancelled else "取り込み完了",
                            )
                        )
                    elif isinstance(value, GSI.GSIBuildResult):
                        self.last_build_result = value
                        self.apply_button.configure(
                            state="normal" if value.recommended_custom_dem else "disabled"
                        )
                        self.status_var.set(
                            _ui_text(
                                f"Build cancelled: {len(value.outputs)} output(s) saved" if value.cancelled else f"Build completed: {len(value.outputs)} output(s), {len(value.failures)} failure(s)",
                                f"生成をキャンセルしました: 出力 {len(value.outputs)}件を保存済み" if value.cancelled else f"生成完了: 出力 {len(value.outputs)}件、失敗 {len(value.failures)}件",
                            )
                        )
                elif kind == "cancelled":
                    self._set_running(False)
                    self.status_var.set(_ui_text("Cancelled", "キャンセルしました"))
                elif kind == "error":
                    self._set_running(False)
                    self.status_var.set(_ui_text(f"Failed: {error}", f"失敗: {error}"))
        except queue.Empty:
            pass
        self.after(100, self._poll_queue)

    def close(self):
        if self.worker_thread is not None and self.worker_thread.is_alive():
            self.request_cancel()
            self.status_var.set(
                _ui_text(
                    "Waiting for the current GSI operation to stop...",
                    "GSI処理の停止を待っています...",
                )
            )
            self.after(100, self.close)
            return
        self.destroy()

################################################################################
class Ortho4XP_Custom_ZL(tk.Toplevel):

    dico_color = {
        15: "cyan",
        16: "green",
        17: "yellow",
        18: "orange",
        19: "red",
    }
    zl_list = ["10", "11", "12", "13"]
    points = []
    coords = []
    polygon_list = []
    polyobj_list = []

    def __init__(self, parent, lat, lon):
        self.parent = parent
        self.lat = lat
        self.lon = lon
        self.map_list = sorted(
            [
                provider_code
                for provider_code in set(IMG.providers_dict)
                if IMG.providers_dict[provider_code]["in_GUI"]
            ]
            + sorted(set(IMG.combined_providers_dict))
        )
        self.map_list = [
            provider_code
            for provider_code in self.map_list
            if provider_code != "SEA"
        ]
        self.reduced_map_list = [
            provider_code
            for provider_code in self.map_list
            if provider_code != "OSM"
        ]
        self.points = []
        self.coords = []
        self.polygon_list = []
        self.polyobj_list = []
        self._preview_jobs = {}
        self._tile_preview_poll_id = None

        tk.Toplevel.__init__(self)
        self.title("Preview / Custom zoomlevels")
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # Constants

        self.map_choice = tk.StringVar()
        self.map_choice.set("OSM")
        self.zl_choice = tk.StringVar()
        self.zl_choice.set("11")
        self.progress_preview = tk.IntVar()
        self.progress_preview.set(0)
        self.zmap_choice = tk.StringVar()
        self.zmap_choice.set(self.parent.default_website.get())

        self.zlpol = tk.IntVar()
        try:  # default_zl might still be empty
            self.zlpol.set(
                max(min(int(self.parent.default_zl.get()) + 1, 19), 15)
            )
        except:
            self.zlpol.set(17)
        self.gb = tk.StringVar()
        self.gb.set("0Gb")

        # Frames
        self.frame_left = tk.Frame(
            self, border=4, relief=RIDGE, bg=UI.BG_COLOR
        )
        self.frame_left.grid(row=0, column=0, sticky=N + S + W + E)

        self.frame_right = tk.Frame(
            self, border=4, relief=RIDGE, bg=UI.BG_COLOR
        )
        self.frame_right.grid(row=0, column=1, sticky=N + S + W + E)
        self.frame_right.rowconfigure(0, weight=1)
        self.frame_right.columnconfigure(0, weight=1)

        # Widgets
        row = 0
        tk.Label(
            self.frame_left,
            anchor=W,
            text="Preview params ",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=row, column=0, sticky=W + E)
        row += 1

        tk.Label(
            self.frame_left, anchor=W, text="Source : ", bg=UI.BG_COLOR, fg=UI.FG_COLOR
        ).grid(row=row, column=0, padx=5, pady=3, sticky=W)
        self.map_combo = ttk.Combobox(
            self.frame_left,
            textvariable=self.map_choice,
            values=self.map_list,
            width=10,
            state="readonly",
            style="O4.TCombobox",
        )
        self.map_combo.grid(row=row, column=0, padx=5, pady=3, sticky=E)
        row += 1

        tk.Label(
            self.frame_left, anchor=W, text="Zoomlevel : ", bg=UI.BG_COLOR, fg=UI.FG_COLOR
        ).grid(row=row, column=0, padx=5, pady=3, sticky=W)
        self.zl_combo = ttk.Combobox(
            self.frame_left,
            textvariable=self.zl_choice,
            values=self.zl_list,
            width=3,
            state="readonly",
            style="O4.TCombobox",
        )
        self.zl_combo.grid(row=2, column=0, padx=5, pady=3, sticky=E)
        row += 1

        ttk.Button(
            self.frame_left,
            text="Preview",
            command=lambda: self.preview_tile(lat, lon),
        ).grid(row=row, padx=5, column=0, sticky=N + S + E + W)
        row += 1
        tk.Label(
            self.frame_left,
            anchor=W,
            text="Zone params ",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=row, column=0, pady=10, sticky=W + E)
        row += 1

        tk.Label(
            self.frame_left, anchor=W, text="Source : ", bg=UI.BG_COLOR, fg=UI.FG_COLOR
        ).grid(row=row, column=0, sticky=W, padx=5, pady=10)
        self.zmap_combo = ttk.Combobox(
            self.frame_left,
            textvariable=self.zmap_choice,
            values=self.reduced_map_list,
            width=8,
            state="readonly",
            style="O4.TCombobox",
        )
        self.zmap_combo.grid(row=row, column=0, padx=5, pady=10, sticky=E)
        row += 1

        self.frame_zlbtn = tk.Frame(self.frame_left, border=0, bg=UI.BG_COLOR)
        for i in range(5):
            self.frame_zlbtn.columnconfigure(i, weight=1)
        self.frame_zlbtn.grid(
            row=row, column=0, columnspan=1, sticky=N + S + W + E
        )
        row += 1
        for zl in range(15, 20):
            col = zl - 15
            tk.Radiobutton(
                self.frame_zlbtn,
                bd=4,
                bg=self.dico_color[zl],
                activebackground=self.dico_color[zl],
                selectcolor=self.dico_color[zl],
                height=2,
                indicatoron=0,
                text="ZL" + str(zl),
                variable=self.zlpol,
                value=zl,
                command=self.redraw_poly,
            ).grid(row=0, column=col, padx=0, pady=0, sticky=N + S + E + W)

        tk.Label(
            self.frame_left,
            anchor=W,
            text="Approx. Add. Size : ",
            bg=UI.BG_COLOR,
            fg=UI.FG_COLOR,
        ).grid(row=row, column=0, padx=5, pady=10, sticky=W)
        tk.Entry(
            self.frame_left,
            width=7,
            justify=RIGHT,
            bg=UI.ENTRY_BG,
            fg=UI.ENTRY_FG,
            textvariable=self.gb,
            insertbackground=UI.FG_COLOR,
        ).grid(row=row, column=0, padx=5, pady=10, sticky=E)
        row += 1

        ttk.Button(
            self.frame_left, text="  Save zone  ", command=self.save_zone_cmd
        ).grid(row=row, column=0, padx=5, pady=3, sticky=N + S + E + W)
        row += 1
        ttk.Button(
            self.frame_left, text="Delete ZL zone", command=self.delete_zone_cmd
        ).grid(row=row, column=0, padx=5, pady=3, sticky=N + S + E + W)
        row += 1
        ttk.Button(
            self.frame_left,
            text="Make GeoTiffs",
            command=self.build_geotiffs_ifc,
        ).grid(row=row, column=0, padx=5, pady=3, sticky=N + S + E + W)
        row += 1
        ttk.Button(
            self.frame_left, text="Extract Mesh ", command=self.extract_mesh_ifc
        ).grid(row=row, column=0, padx=5, pady=3, sticky=N + S + E + W)
        row += 1
        shortcut_text = "Cmd+B1 : add texture\nShift+B1: add zone point\nCmd+B2 : delete zone" if OsX else \
                       "Ctrl+B1 : add texture\nShift+B1: add zone point\nCtrl+B2 : delete zone"
        tk.Label(
            self.frame_left,
            text=shortcut_text,
            bg=UI.BG_COLOR,
            fg=UI.FG_COLOR,
            justify=LEFT,
        ).grid(row=row, column=0, padx=5, pady=20, sticky=N + S + E + W)
        row += 1
        ttk.Button(
            self.frame_left, text="    Apply    ", command=self.save_zone_list
        ).grid(row=row, column=0, padx=5, pady=3, sticky=N + S + E + W)
        row += 1
        ttk.Button(
            self.frame_left, text="    Reset    ", command=self.delAll
        ).grid(row=row, column=0, padx=5, pady=3, sticky=N + S + E + W)
        row += 1
        ttk.Button(
            self.frame_left, text="    Exit     ", command=self.destroy
        ).grid(row=row, column=0, padx=5, pady=3, sticky=N + S + E + W)
        row += 1
        self.canvas = tk.Canvas(self.frame_right, bd=0, height=750, width=750)
        self.canvas.grid(row=0, column=0, sticky=N + S + E + W)

    def preview_tile(self, lat, lon):
        self._tile_preview_request_id = getattr(
            self, "_tile_preview_request_id", 0
        ) + 1
        request_id = self._tile_preview_request_id
        self._cancel_tile_preview_poll()
        zoomlevel = int(self.zl_combo.get())
        provider_code = self.map_combo.get()
        filepreview = FNAMES.preview(lat, lon, zoomlevel, provider_code)
        if filepreview not in self._preview_jobs and os.path.isfile(filepreview):
            self.show_tile_preview(request_id, filepreview, lat, lon, zoomlevel)
            return

        job = self._preview_jobs.get(filepreview)
        if job is None:
            job = self._preview_jobs[filepreview] = Future()

            def worker():
                try:
                    job.set_result(
                        IMG.create_tile_preview(lat, lon, zoomlevel, provider_code)
                    )
                except Exception as error:
                    job.set_exception(error)

            threading.Thread(target=worker, daemon=True).start()
        self._wait_for_tile_preview(request_id, filepreview, lat, lon, zoomlevel)

    def _cancel_tile_preview_poll(self):
        if self._tile_preview_poll_id is not None:
            self.after_cancel(self._tile_preview_poll_id)
            self._tile_preview_poll_id = None

    def destroy(self):
        self._cancel_tile_preview_poll()
        super().destroy()

    def _wait_for_tile_preview(self, request_id, filepreview, lat, lon, zoomlevel):
        self._tile_preview_poll_id = None
        if request_id != self._tile_preview_request_id or not self.winfo_exists():
            return
        job = self._preview_jobs[filepreview]
        if not job.done():
            self._tile_preview_poll_id = self.after(
                50,
                lambda: self._wait_for_tile_preview(request_id, filepreview, lat, lon, zoomlevel),
            )
            return
        try:
            success = job.result()
        except Exception as error:
            UI.vprint(
                0,
                UI.ui_text(
                    f"Preview generation failed: {error}",
                    f"プレビューを生成できませんでした: {error}",
                ),
            )
            success = False
        else:
            if not success:
                UI.vprint(0, UI.ui_text("Preview generation failed.", "プレビューを生成できませんでした。"))
        if not success:
            # Retry if the producer left no file. A partial file from a failed
            # job must not be mistaken for a valid cached preview in this window.
            if not os.path.isfile(filepreview):
                del self._preview_jobs[filepreview]
            return
        del self._preview_jobs[filepreview]
        self.show_tile_preview(request_id, filepreview, lat, lon, zoomlevel)

    def show_tile_preview(self, request_id, filepreview, lat, lon, zoomlevel=None):
        if request_id != getattr(self, "_tile_preview_request_id", 0):
            return
        try:
            with Image.open(filepreview) as image:
                photo = ImageTk.PhotoImage(image)
            new_img_map = self.canvas.create_image(0, 0, anchor=NW, image=photo)
        except (OSError, ValueError, tk.TclError) as error:
            UI.vprint(
                0,
                UI.ui_text(
                    f"Could not open the preview: {error}",
                    f"プレビューを開けませんでした: {error}",
                ),
            )
            return
        if zoomlevel is None:
            zoomlevel = self.zoomlevel
        self.zoomlevel = zoomlevel
        tile_x, tile_y = GEO.wgs84_to_gtile(lat + 1, lon, zoomlevel)
        self.latmax, self.lonmin = GEO.gtile_to_wgs84(tile_x, tile_y, zoomlevel)
        self.xmin, self.ymin = tile_x * 256, tile_y * 256
        tile_x, tile_y = GEO.wgs84_to_gtile(lat, lon + 1, zoomlevel)
        self.latmin, self.lonmax = GEO.gtile_to_wgs84(tile_x + 1, tile_y + 1, zoomlevel)
        self.xmax, self.ymax = (tile_x + 1) * 256, (tile_y + 1) * 256
        for item in self.polyobj_list:
            try:
                self.canvas.delete(item)
            except:
                pass
        try:
            self.canvas.delete(self.img_map)
        except:
            pass
        try:
            self.canvas.delete(self.boundary)
        except:
            pass
        self.photo = photo
        self.map_x_res = self.photo.width()
        self.map_y_res = self.photo.height()
        self.img_map = new_img_map
        self.canvas.config(scrollregion=self.canvas.bbox(ALL))
        if OsX:
            self.canvas.bind("<ButtonPress-1>", self.scroll_start)
            self.canvas.bind("<B1-Motion>", self.scroll_move)
            self.canvas.bind("<ButtonRelease-1>", self.scroll_stop)
            self.canvas.bind("<ButtonPress-2>", self.scroll_start)
            self.canvas.bind("<B2-Motion>", self.scroll_move)
            self.canvas.bind("<ButtonRelease-2>", self.scroll_stop)
            self.canvas.bind("<Command-ButtonPress-2>", self.delPol)
            # Mac Trackpad panning & zooming
            self.canvas.bind("<MouseWheel>", self._on_mousewheel)
            self.canvas.bind("<Shift-MouseWheel>", self._on_shift_mousewheel)
            self.canvas.bind("<Command-MouseWheel>", self._on_zoom_wheel)
        else:
            self.canvas.bind("<ButtonPress-3>", self.scroll_start)
            self.canvas.bind("<B3-Motion>", self.scroll_move)
            self.canvas.bind("<ButtonRelease-3>", self.scroll_stop)
            self.canvas.bind("<Control-ButtonPress-3>", self.delPol)
        self.canvas.bind(
            "<ButtonPress-1>", lambda event: self.canvas.focus_set()
        ) if not OsX else None
        self.canvas.bind("<Shift-ButtonPress-1>", self.newPoint)
        mod_shift_key = "<Shift-Command-ButtonPress-1>" if OsX else "<Control-Shift-ButtonPress-1>"
        self.canvas.bind(mod_shift_key, self.newPointGrid)
        mod_key = "<Command-ButtonPress-1>" if OsX else "<Control-ButtonPress-1>"
        self.canvas.bind(mod_key, self.newPol)
        self.canvas.focus_set()
        self.canvas.bind("p", self.newPoint)
        self.canvas.bind("d", self.delete_zone_cmd)
        self.canvas.bind("n", self.save_zone_cmd)
        self.canvas.bind("<BackSpace>", self.delLast)
        self.polygon_list = []
        self.polyobj_list = []
        self.poly_curr = []
        bdpoints = []
        for [latp, lonp] in [
            [lat, lon],
            [lat, lon + 1],
            [lat + 1, lon + 1],
            [lat + 1, lon],
        ]:
            [x, y] = self.latlon_to_xy(latp, lonp, self.zoomlevel)
            bdpoints += [int(x), int(y)]
        self.boundary = self.canvas.create_polygon(
            bdpoints, outline="black", fill="", width=2
        )
        for zone in CFG.zone_list:
            self.coords = zone[0][0:-2]
            self.zlpol.set(zone[1])
            self.zmap_combo.set(zone[2])
            self.points = []
            for idxll in range(0, len(self.coords) // 2):
                latp = self.coords[2 * idxll]
                lonp = self.coords[2 * idxll + 1]
                [x, y] = self.latlon_to_xy(latp, lonp, self.zoomlevel)
                self.points += [int(x), int(y)]
            self.redraw_poly()
            self.save_zone_cmd()
        return

    def scroll_start(self, event):
        self.canvas.config(cursor="closedhand")
        self.canvas.focus_set()
        self.canvas.scan_mark(event.x, event.y)
        return

    def scroll_move(self, event):
        self.canvas.scan_dragto(event.x, event.y, gain=1)
        return

    def scroll_stop(self, event):
        self.canvas.config(cursor="")
        return

    def _on_mousewheel(self, event):
        delta = -1 * event.delta
        # Mac scroll delta is small, needs a multiplier for natural speed
        self.canvas.yview_scroll(int(delta), "units")

    def _on_shift_mousewheel(self, event):
        delta = -1 * event.delta
        self.canvas.xview_scroll(int(delta), "units")

    def _on_zoom_wheel(self, event):
        current_zl = self.zoomlevel
        if event.delta > 0:
            new_zl = min(current_zl + 1, 13)
        else:
            new_zl = max(current_zl - 1, 10)
        if new_zl != current_zl:
            # Calculate current view center to maintain position after zoom
            x_center = self.canvas.canvasx(self.canvas.winfo_width() / 2)
            y_center = self.canvas.canvasy(self.canvas.winfo_height() / 2)
            lat_c, lon_c = GEO.pix_to_wgs84(x_center, y_center, current_zl)
            self.zl_choice.set(str(new_zl))
            self.preview_tile(lat_c, lon_c)

    def redraw_poly(self):
        try:
            self.canvas.delete(self.poly_curr)
        except:
            pass
        try:
            color = self.dico_color[self.zlpol.get()]
            if len(self.points) >= 4:
                self.poly_curr = self.canvas.create_polygon(
                    self.points, outline=color, fill="", width=2
                )
            else:
                self.poly_curr = self.canvas.create_polygon(
                    self.points, outline=color, fill="", width=5
                )
        except:
            pass
        return

    def newPoint(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        self.points += [x, y]
        [latp, lonp] = self.xy_to_latlon(x, y, self.zoomlevel)
        self.coords += [latp, lonp]
        self.redraw_poly()
        return

    def newPointGrid(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        [latp, lonp] = self.xy_to_latlon(x, y, self.zoomlevel)
        [a, b] = GEO.wgs84_to_orthogrid(latp, lonp, self.zlpol.get())
        [aa, bb] = GEO.wgs84_to_gtile(latp, lonp, self.zlpol.get())
        a = a + 16 if aa - a >= 8 else a
        b = b + 16 if bb - b >= 8 else b
        [latp, lonp] = GEO.gtile_to_wgs84(a, b, self.zlpol.get())
        self.coords += [latp, lonp]
        [x, y] = self.latlon_to_xy(latp, lonp, self.zoomlevel)
        self.points += [int(x), int(y)]
        self.redraw_poly()
        return

    def newPol(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        [latp, lonp] = self.xy_to_latlon(x, y, self.zoomlevel)
        [a, b] = GEO.wgs84_to_orthogrid(latp, lonp, self.zlpol.get())
        [latmax, lonmin] = GEO.gtile_to_wgs84(a, b, self.zlpol.get())
        [latmin, lonmax] = GEO.gtile_to_wgs84(a + 16, b + 16, self.zlpol.get())
        self.coords = [
            latmin,
            lonmin,
            latmin,
            lonmax,
            latmax,
            lonmax,
            latmax,
            lonmin,
        ]
        self.points = []
        for i in range(4):
            [x, y] = self.latlon_to_xy(
                self.coords[2 * i], self.coords[2 * i + 1], self.zoomlevel
            )
            self.points += [int(x), int(y)]
        self.redraw_poly()
        self.save_zone_cmd()
        return

    def delPol(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        copy = self.polygon_list[:]
        for poly in copy:
            if poly[2] != self.zlpol.get():
                continue
            if VECT.point_in_polygon([x, y], poly[0]):
                idx = self.polygon_list.index(poly)
                self.polygon_list.pop(idx)
                self.canvas.delete(self.polyobj_list[idx])
                self.polyobj_list.pop(idx)
        return

    def delAll(self):
        copy = self.polygon_list[:]
        for poly in copy:
            idx = self.polygon_list.index(poly)
            self.polygon_list.pop(idx)
            self.canvas.delete(self.polyobj_list[idx])
            self.polyobj_list.pop(idx)
        try:
            self.canvas.delete(self.poly_curr)
        except:
            pass
        self.compute_size()
        return

    def xy_to_latlon(self, x, y, zoomlevel):
        pix_x = x + self.xmin
        pix_y = y + self.ymin
        return GEO.pix_to_wgs84(pix_x, pix_y, zoomlevel)

    def latlon_to_xy(self, lat, lon, zoomlevel):
        [pix_x, pix_y] = GEO.wgs84_to_pix(lat, lon, zoomlevel)
        return [pix_x - self.xmin, pix_y - self.ymin]

    def delLast(self, event):
        self.points = self.points[0:-2]
        self.coords = self.coords[0:-2]
        self.redraw_poly()
        return

    def compute_size(self):
        total_size = 0
        for polygon in self.polygon_list:
            polyp = polygon[0] + polygon[0][0:2]
            area = 0
            x1 = polyp[0]
            y1 = polyp[1]
            for j in range(1, len(polyp) // 2):
                x2 = polyp[2 * j]
                y2 = polyp[2 * j + 1]
                area += (x2 - x1) * (y2 + y1)
                x1 = x2
                y1 = y2
            total_size += (
                abs(area)
                / 2
                * (
                    (
                        40000
                        * cos(pi / 180 * polygon[1][0])
                        / 2 ** (int(self.zl_combo.get()) + 8)
                    )
                    ** 2
                )
                * 2 ** (2 * (int(polygon[2]) - 17))
                / 1024
            )
        self.gb.set("{:.1f}".format(total_size) + "Gb")
        return

    def save_zone_cmd(self):
        if len(self.points) < 6:
            return
        self.polyobj_list.append(self.poly_curr)
        self.polygon_list.append(
            [self.points, self.coords, self.zlpol.get(), self.zmap_combo.get()]
        )
        self.compute_size()
        self.poly_curr = []
        self.points = []
        self.coords = []
        return

    def build_geotiffs_ifc(self):
        texture_attributes_list = []
        fake_zone_list = []
        for polygon in self.polygon_list:
            lat_bar = (polygon[1][0] + polygon[1][4]) / 2
            lon_bar = (polygon[1][1] + polygon[1][3]) / 2
            zoomlevel = int(polygon[2])
            provider_code = polygon[3]
            til_x_left, til_y_top = GEO.wgs84_to_orthogrid(
                lat_bar, lon_bar, zoomlevel
            )
            texture_attributes_list.append(
                (til_x_left, til_y_top, zoomlevel, provider_code)
            )
            fake_zone_list.append(("", "", provider_code))
        UI.vprint(1, "\nBuilding geotiffs.\n------------------\n")
        tile = CFG.Tile(self.lat, self.lon, "")
        tile.zone_list = fake_zone_list
        if not IMG.initialize_local_combined_providers_dict(tile):
            UI.exit_message_and_bottom_line(
                "ERROR: Could not initialize local imagery providers."
            )
            return 0
        return self.parent._start_background_stage(
            "GeoTIFFs", IMG.build_geotiffs, tile, texture_attributes_list
        )

    def extract_mesh_ifc(self):
        polygon = self.polygon_list[0]
        lat_bar = (polygon[1][0] + polygon[1][4]) / 2
        lon_bar = (polygon[1][1] + polygon[1][3]) / 2
        zoomlevel = int(polygon[2])
        provider_code = polygon[3]
        til_x_left, til_y_top = GEO.wgs84_to_orthogrid(
            lat_bar, lon_bar, zoomlevel
        )
        build_dir = FNAMES.build_dir(
            self.lat, self.lon, self.parent.custom_build_dir.get()
        )
        mesh_file = FNAMES.mesh_file(build_dir, self.lat, self.lon)
        UI.vprint(
            1,
            "Extracting part of ",
            mesh_file,
            "to",
            FNAMES.obj_file(til_x_left, til_y_top, zoomlevel, provider_code),
            "(Wavefront)",
        )
        fargs_extract_mesh = [
            mesh_file,
            til_x_left,
            til_y_top,
            zoomlevel,
            provider_code,
        ]
        return self.parent._start_background_stage(
            "OBJ mesh", MESH.extract_mesh_to_obj, *fargs_extract_mesh
        )

    def delete_zone_cmd(self):
        try:
            self.canvas.delete(self.poly_curr)
            self.poly_curr = self.polyobj_list[-1]
            self.points = self.polygon_list[-1][0]
            self.coords = self.polygon_list[-1][1]
            self.zlpol.set(self.polygon_list[-1][2])
            self.zmap_combo.set(self.polygon_list[-1][3])
            self.polygon_list.pop(-1)
            self.polyobj_list.pop(-1)
            self.compute_size()
        except:
            self.points = []
            self.coords = []
        return

    def save_zone_list(self):
        ordered_list = sorted(
            self.polygon_list, key=lambda item: item[2], reverse=True
        )
        zone_list = []
        for item in ordered_list:
            tmp = []
            for pt in item[1]:
                tmp.append(pt)
            for pt in item[1][
                0:2
            ]:  # repeat first point for point_in_polygon algo
                tmp.append(pt)
            zone_list.append([tmp, item[2], item[3]])
        CFG.zone_list = zone_list
        # self.destroy()
        return

################################################################################
class Ortho4XP_Imagery_Cache(tk.Toplevel):
    """Independent GUI for non-destructive Orthophotos cache migration."""

    def __init__(self, parent):
        super().__init__(parent)
        self.parent = parent
        self.title(
            _ui_text(
                "Orthophoto Cache Migration",
                "Orthophotoキャッシュ移行",
            )
        )
        self.columnconfigure(1, weight=1)
        self.rowconfigure(6, weight=1)
        self.result_queue = queue.Queue()
        self.running = False
        self.cancel_event = None
        self.worker_thread = None
        self.protocol("WM_DELETE_WINDOW", self._close)

        try:
            lat, lon = parent.get_lat_lon(check=False)
            default_tile = FNAMES.short_latlon(lat, lon)
        except Exception:
            default_tile = "+34+132"
        current_quality = getattr(IMG, "imagery_cache_quality", "")
        self.tile_var = tk.StringVar(value=default_tile)
        self.provider_var = tk.StringVar()
        self.zl_var = tk.StringVar()
        self.quality_var = tk.StringVar(value=str(current_quality or ""))
        self.workers_var = tk.StringVar(value="2")
        self.status_var = tk.StringVar(
            value=_ui_text("Idle", "待機中")
        )

        fields = (
            ("Tile", "タイル", self.tile_var),
            ("Provider filter", "Providerフィルタ", self.provider_var),
            ("ZL filter", "ZLフィルタ", self.zl_var),
            ("WebP quality", "WebP品質", self.quality_var),
            ("Workers", "ワーカー数", self.workers_var),
        )
        for row, (english, japanese, variable) in enumerate(fields):
            ttk.Label(
                self,
                text=_ui_text(english, japanese),
            ).grid(row=row, column=0, padx=6, pady=4, sticky=W)
            ttk.Entry(self, textvariable=variable, width=32).grid(
                row=row, column=1, padx=6, pady=4, sticky=E + W
            )

        button_frame = ttk.Frame(self)
        button_frame.grid(row=5, column=0, columnspan=2, padx=6, pady=6, sticky=E + W)
        self.convert_button = ttk.Button(
            button_frame,
            text=_ui_text("Convert", "変換"),
            command=self.start_convert,
        )
        self.convert_button.pack(side=LEFT, padx=3)
        self.cleanup_button = ttk.Button(
            button_frame,
            text=_ui_text("Dry-run cleanup", "削除確認（dry-run）"),
            command=self.start_cleanup_preview,
        )
        self.cleanup_button.pack(side=LEFT, padx=3)
        self.apply_button = ttk.Button(
            button_frame,
            text=_ui_text("Apply cleanup", "削除を実行"),
            command=self.start_cleanup_apply,
        )
        self.apply_button.pack(side=LEFT, padx=3)
        self.cancel_button = ttk.Button(
            button_frame,
            text=_ui_text("Cancel", "キャンセル"),
            command=self.request_cancel,
            state="disabled",
        )
        self.cancel_button.pack(side=LEFT, padx=3)
        self.close_button = ttk.Button(
            button_frame,
            text=_ui_text("Close", "閉じる"),
            command=self._close,
        )
        self.close_button.pack(side=RIGHT, padx=3)

        ttk.Label(self, textvariable=self.status_var).grid(
            row=6, column=0, columnspan=2, padx=6, pady=(0, 4), sticky=W
        )
        self.progress = ttk.Progressbar(self, mode="determinate", maximum=1)
        self.progress.grid(row=7, column=0, columnspan=2, padx=6, pady=4, sticky=E + W)
        self.output = tk.Text(self, width=100, height=12, state="disabled")
        self.output.grid(row=8, column=0, columnspan=2, padx=6, pady=6, sticky=N + S + E + W)

    def _scope(self):
        tiles = [item.strip() for item in self.tile_var.get().split(",") if item.strip()]
        providers = [
            item.strip() for item in self.provider_var.get().split(",") if item.strip()
        ]
        zoomlevels = [
            int(item.strip())
            for item in self.zl_var.get().split(",")
            if item.strip()
        ]
        if not tiles:
            raise ValueError("Tile is required.")
        workers = int(self.workers_var.get().strip())
        if workers < 1:
            raise ValueError("Workers must be at least 1.")
        return tiles, providers, zoomlevels, workers

    def _append_output(self, text):
        self.output.configure(state="normal")
        self.output.insert(END, text + "\n")
        self.output.see(END)
        self.output.configure(state="disabled")

    def _set_buttons(self, state):
        for button in (self.convert_button, self.cleanup_button, self.apply_button):
            button.configure(state=state)
        self.cancel_button.configure(
            state="normal" if state == "disabled" else "disabled"
        )

    def request_cancel(self):
        if not self.running:
            return
        already_requested = (
            self.cancel_event is not None and self.cancel_event.is_set()
        )
        if self.cancel_event is not None:
            self.cancel_event.set()
        if already_requested:
            return
        self.cancel_button.configure(state="disabled")
        self.status_var.set(
            _ui_text(
                "Stop requested; waiting for current file...",
                "停止を要求しました。現在のファイルの完了を待っています...",
            )
        )
        self._append_output(
            _ui_text(
                "Cancellation requested.",
                "キャンセルを要求しました。",
            )
        )

    def _close(self):
        if self.running:
            self.request_cancel()
            return
        self.destroy()

    def _start(self, mode, apply=False, confirmed=False):
        if self.running:
            return
        try:
            tiles, providers, zoomlevels, workers = self._scope()
            quality = self.quality_var.get().strip() or None
            if mode == "convert":
                _, quality = IMG.validate_imagery_cache_settings("webp", quality)
        except (TypeError, ValueError) as error:
            from tkinter import messagebox

            messagebox.showerror(
                _ui_text("Cache migration", "キャッシュ移行"),
                _imagery_cache_error_text(error),
                parent=self,
            )
            return

        self.running = True
        cancel_event = threading.Event()
        self.cancel_event = cancel_event
        self._set_buttons("disabled")
        self.progress.configure(value=0, maximum=1)
        if mode == "convert":
            label = self.convert_button.cget("text")
        elif apply:
            label = self.apply_button.cget("text")
        else:
            label = self.cleanup_button.cget("text")
        self.status_var.set(
            UI.ui_text(f"Running: {label}...", f"実行中: {label}...")
        )

        def progress_callback(done, total, result):
            self.result_queue.put(("progress", done, total, result))

        def worker():
            try:
                report = IMG.migrate_imagery_cache(
                    mode=mode,
                    tiles=tiles,
                    providers=providers,
                    zoomlevels=zoomlevels,
                    quality=quality,
                    workers=workers,
                    dry_run=(mode == "cleanup" and not apply),
                    apply=apply,
                    confirmed=confirmed,
                    progress=progress_callback,
                    cancel_event=cancel_event,
                )
                self.result_queue.put(("done", report))
            except Exception as error:
                self.result_queue.put(("error", _imagery_cache_error_text(error)))

        self.worker_thread = threading.Thread(target=worker, daemon=True)
        self.worker_thread.start()
        self.after(100, self._poll_results)

    def _poll_results(self):
        try:
            while True:
                event = self.result_queue.get_nowait()
                if event[0] == "progress":
                    _, done, total, result = event
                    self.progress.configure(value=done, maximum=max(1, total))
                    self.status_var.set(
                        _ui_text(
                            "{} / {}: {}".format(done, total, result["status"]),
                            "{} / {}: {}".format(done, total, result["status"]),
                        )
                    )
                    self._append_output(
                        "{}: {} ({})".format(
                            result["status"], result["jpeg"], result.get("reason", "")
                        )
                    )
                elif event[0] == "done":
                    report = event[1]
                    self.running = False
                    self._set_buttons("normal")
                    self.cancel_event = None
                    if report.get("cancelled"):
                        self.status_var.set(_ui_text("Cancelled", "キャンセルしました"))
                    else:
                        self.status_var.set(_ui_text("Completed", "完了"))
                    self._append_output("JSON report: {}".format(report["report_path"]))
                    return
                elif event[0] == "error":
                    self.running = False
                    self._set_buttons("normal")
                    self.cancel_event = None
                    self.status_var.set(_ui_text("Failed", "失敗"))
                    self._append_output("ERROR: " + event[1])
                    return
        except queue.Empty:
            pass
        if self.running:
            self.after(100, self._poll_results)

    def start_convert(self):
        self._start("convert")

    def start_cleanup_preview(self):
        self._start("cleanup")

    def start_cleanup_apply(self):
        from tkinter import messagebox

        if not messagebox.askyesno(
            _ui_text("Confirm cleanup", "削除の確認"),
            _ui_text(
                "Revalidate and delete eligible JPEG cache files?",
                "検証済みのJPEGキャッシュを再検証して削除しますか？",
            ),
            parent=self,
        ):
            return
        self._start("cleanup", apply=True, confirmed=True)


################################################################################
class Ortho4XP_Earth_Preview(tk.Toplevel):

    earthzl = 6
    resolution = 2 ** earthzl * 256

    list_del_ckbtn = [
        "OSM data",
        "Mask data",
        "Imagery cache",
        "Tile (whole)",
        "Tile (textures)",
    ]
    list_do_ckbtn = [
        "Assemble vector data",
        "Triangulate 3D mesh",
        "Draw water masks",
        "Build imagery/DSF",
        "Extract overlays",
        "Read per tile cfg",
    ]

    canvas_min_x = 900
    canvas_min_y = 700

    def __init__(self, parent, lat, lon):
        tk.Toplevel.__init__(self)
        self.title("Tiles collection and management")
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        # Parent derived data
        self.parent = parent
        self.set_working_dir()

        # Constants/Variable
        self.dico_tiles_todo = {}
        self.dico_tiles_done = {}
        self.v_ = {}
        for item in self.list_del_ckbtn + self.list_do_ckbtn:
            self.v_[item] = tk.IntVar()
        self.latlon = tk.StringVar()

        # Frames
        self.frame_left = tk.Frame(
            self, border=4, relief=RIDGE, bg=UI.BG_COLOR
        )
        self.frame_left.grid(row=0, column=0, sticky=N + S + W + E)
        self.frame_right = tk.Frame(
            self, border=4, relief=RIDGE, bg=UI.BG_COLOR
        )
        self.frame_right.grid(row=0, rowspan=60, column=1, sticky=N + S + W + E)
        self.frame_right.rowconfigure(0, weight=1, minsize=self.canvas_min_y)
        self.frame_right.columnconfigure(0, weight=1, minsize=self.canvas_min_x)

        # Widgets
        row = 0
        tk.Label(
            self.frame_left,
            anchor=W,
            text="Active tile",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=row, column=0, sticky=W + E)
        row += 1
        self.latlon_entry = tk.Entry(
            self.frame_left,
            width=8,
            bg=UI.ENTRY_BG,
            fg=UI.ENTRY_FG,
            textvariable=self.latlon,
            insertbackground=UI.FG_COLOR,
        )
        self.latlon_entry.grid(row=row, column=0, padx=5, pady=5, sticky=N + S)
        row += 1
        # Trash
        tk.Label(
            self.frame_left,
            anchor=W,
            text="Erase cached data",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=row, column=0, sticky=W + E)
        row += 1
        for item in self.list_del_ckbtn:
            tk.Checkbutton(
                self.frame_left,
                text=item,
                anchor=W,
                variable=self.v_[item],
                bg=UI.BG_COLOR,
                fg=UI.FG_COLOR,
                activebackground=UI.BG_COLOR,
                activeforeground=UI.FG_COLOR,
                selectcolor=UI.ENTRY_BG,
                highlightthickness=0,
            ).grid(row=row, column=0, padx=5, pady=5, sticky=N + S + E + W)
            row += 1
        ttk.Button(
            self.frame_left, text="  Delete    ", command=self.trash
        ).grid(row=row, column=0, padx=5, pady=5, sticky=N + S + E + W)
        row += 1
        # Batch build
        tk.Label(
            self.frame_left,
            anchor=W,
            text="Batch build tiles",
            fg=UI.BG_COLOR,
            bg=UI.ACCENT_BG,
            font="Helvetica 16 bold italic",
        ).grid(row=row, column=0, sticky=W + E)
        row += 1
        for item in self.list_do_ckbtn:
            tk.Checkbutton(
                self.frame_left,
                text=item,
                anchor=W,
                variable=self.v_[item],
                bg=UI.BG_COLOR,
                fg=UI.FG_COLOR,
                activebackground=UI.BG_COLOR,
                activeforeground=UI.FG_COLOR,
                selectcolor=UI.ENTRY_BG,
                highlightthickness=0,
            ).grid(row=row, column=0, padx=5, pady=5, sticky=N + S + E + W)
            row += 1
        ttk.Button(
            self.frame_left, text="  Batch Build   ", command=self.batch_build
        ).grid(row=row, column=0, padx=5, pady=5, sticky=N + S + E + W)
        row += 1
        # Refresh window
        ttk.Button(
            self.frame_left, text="    Refresh     ", command=self.refresh
        ).grid(row=row, column=0, padx=5, pady=5, sticky=N + S + E + W)
        row += 1
        # Exit
        ttk.Button(
            self.frame_left, text="      Exit      ", command=self.exit
        ).grid(row=row, column=0, padx=5, pady=5, sticky=N + S + E + W)
        row += 1
        shortcut_text = "Shortcuts :\n-----------------\nScroll/B2-hold=move map\n" + \
                        "B1-double-click=select active\n" + \
                        "Shift+B1=add to batch build\nCmd+B1=link in Custom Scenery" if OsX else \
                        "Shortcuts :\n-----------------\nB2-press+hold=move map\n" + \
                        "B1-double-click=select active\n" + \
                        "Shift+B1=add to batch build\nCtrl+B1=link in Custom Scenery"
        tk.Label(
            self.frame_left,
            text=shortcut_text,
            bg=UI.BG_COLOR,
            fg=UI.FG_COLOR,
        ).grid(row=row, column=0, padx=0, pady=5, sticky=N + S + E + W)
        row += 1

        self.canvas = tk.Canvas(self.frame_right, bd=0)
        self.canvas.grid(row=0, column=0, sticky=N + S + E + W)

        self.canvas.config(
            scrollregion=(
                1,
                1,
                2 ** self.earthzl * 256 - 1,
                2 ** self.earthzl * 256 - 1,
            )
        )  # self.canvas.bbox(ALL))
        (x0, y0) = GEO.wgs84_to_pix(lat + 0.5, lon + 0.5, self.earthzl)
        x0 = max(1, x0 - self.canvas_min_x / 2)
        y0 = max(1, y0 - self.canvas_min_y / 2)
        self.canvas.xview_moveto(x0 / self.resolution)
        self.canvas.yview_moveto(y0 / self.resolution)
        self.nx0 = int((8 * x0) // self.resolution)
        self.ny0 = int((8 * y0) // self.resolution)
        self._redraw_id = None
        self._redraw_poll_id = None
        self._preview_poll_id = None
        self._earth_images = []
        if OsX:
            self.canvas.bind("<ButtonPress-1>", self.scroll_start)
            self.canvas.bind("<B1-Motion>", self.scroll_move)
            self.canvas.bind("<ButtonRelease-1>", self.scroll_stop)
            self.canvas.bind("<ButtonPress-2>", self.scroll_start)
            self.canvas.bind("<B2-Motion>", self.scroll_move)
            self.canvas.bind("<ButtonRelease-2>", self.scroll_stop)
            # Mac Trackpad panning
            self.canvas.bind("<MouseWheel>", self._on_mousewheel)
            self.canvas.bind("<Shift-MouseWheel>", self._on_shift_mousewheel)
        else:
            self.canvas.bind("<ButtonPress-3>", self.scroll_start)
            self.canvas.bind("<B3-Motion>", self.scroll_move)
            self.canvas.bind("<ButtonRelease-3>", self.scroll_stop)
        self.canvas.bind("<Double-Button-1>", self.select_tile)
        self.canvas.bind("<Shift-ButtonPress-1>", self.add_tile)
        mod_key = "<Command-ButtonPress-1>" if OsX else "<Control-ButtonPress-1>"
        self.canvas.bind(mod_key, self.toggle_to_custom)
        self.canvas.focus_set()
        self.draw_canvas(self.nx0, self.ny0)
        self.active_lat = lat
        self.active_lon = lon
        self.latlon.set(FNAMES.short_latlon(self.active_lat, self.active_lon))
        [x0, y0] = GEO.wgs84_to_pix(
            self.active_lat + 1, self.active_lon, self.earthzl
        )
        [x1, y1] = GEO.wgs84_to_pix(
            self.active_lat, self.active_lon + 1, self.earthzl
        )
        self.active_tile = self.canvas.create_rectangle(
            x0, y0, x1, y1, fill="", outline="yellow", width=3
        )
        self.threaded_preview()
        return

    def set_working_dir(self):
        self.custom_build_dir = self.parent.custom_build_dir.get()
        self.grouped = (
            self.custom_build_dir and self.custom_build_dir[-1] != "/"
        )
        self.working_dir = (
            self.custom_build_dir if self.custom_build_dir else FNAMES.Tile_dir
        )

    def refresh(self):
        previous_dir = self.working_dir
        self.set_working_dir()
        if self.working_dir != previous_dir:
            self.apply_preview_existing_tiles({}, ())
        self.threaded_preview()
        return

    def threaded_preview(self):
        self._preview_request_id = getattr(self, "_preview_request_id", 0) + 1
        request_id = self._preview_request_id
        if self._preview_poll_id is not None:
            self.after_cancel(self._preview_poll_id)
        job = self._tile_scan_job = Future()
        tiles_todo = list(self.dico_tiles_todo.keys())
        working_dir = self.working_dir
        grouped = self.grouped

        def worker():
            try:
                job.set_result(
                    self.preview_existing_tiles(request_id, working_dir, grouped, tiles_todo)
                )
            except Exception as error:
                job.set_exception(error)

        threading.Thread(target=worker, daemon=True).start()
        self._preview_poll_id = self.after(
            50, lambda: self._poll_preview_existing_tiles(request_id)
        )

    def preview_existing_tiles(
        self, request_id, working_dir, grouped, tiles_todo
    ):
        dico_color = {
            11: "blue",
            12: "blue",
            13: "blue",
            14: "blue",
            15: "cyan",
            16: "green",
            17: "yellow",
            18: "orange",
            19: "red",
        }
        tiles_done = {}
        if not os.path.isdir(working_dir):
            return tiles_done, tiles_todo
        if not grouped:
            for dir_name in os.listdir(working_dir):
                if "XP_" in dir_name:
                    try:
                        lat = int(dir_name.split("XP_")[1][:3])
                        lon = int(dir_name.split("XP_")[1][3:7])
                    except:
                        continue
                    # With the enlarged accepetance rule for directory name 
                    # there might be more than one tile for the same (lat,lon),
                    # we skip all but the first encountered.
                    if (lat, lon) in tiles_done:
                        continue
                    if os.path.isfile(
                        os.path.join(
                            working_dir,
                            dir_name,
                            "Earth nav data",
                            FNAMES.long_latlon(lat, lon) + ".dsf",
                        )
                    ):
                        color = "blue"
                        content = ""
                        try:
                            tmpf = open(
                                os.path.join(
                                    working_dir,
                                    dir_name,
                                    "Ortho4XP_"
                                    + FNAMES.short_latlon(lat, lon)
                                    + ".cfg",
                                ),
                                "r",
                            )
                            found_config = True
                        except:
                            try:
                                tmpf = open(
                                    os.path.join(
                                        working_dir,
                                        dir_name,
                                        "Ortho4XP.cfg",
                                    ),
                                    "r",
                                )
                                found_config = True
                            except:
                                found_config = False
                        if found_config:
                            prov = zl = ""
                            for line in tmpf.readlines():
                                if line[:15] == "default_website":
                                    prov = line.strip().split("=")[1][:4]
                                elif line[:10] == "default_zl":
                                    value = line.partition("=")[2].strip()
                                    zl = int(value) if value.isdecimal() and len(value) <= 2 else ""
                                    break
                            tmpf.close()
                            if not prov:
                                prov = "?"
                            if zl:
                                color = dico_color.get(zl, "blue")
                            else:
                                zl = "?"
                            content = prov + "\n" + str(zl)
                        else:
                            content = "?"
                        link = os.path.join(
                            CFG.custom_scenery_dir,
                            "zOrtho4XP_" + FNAMES.short_latlon(lat, lon),
                        )
                        linked = self._scenery_link_matches(
                            link, os.path.join(working_dir, dir_name)
                        )
                        tiles_done[(lat, lon)] = (color, content, dir_name, linked)
        elif grouped and os.path.isdir(
            os.path.join(working_dir, "Earth nav data")
        ):
            for dir_name in os.listdir(os.path.join(working_dir, "Earth nav data")):
                for file_name in os.listdir(
                    os.path.join(working_dir, "Earth nav data", dir_name)
                ):
                    try:
                        lat = int(file_name[0:3])
                        lon = int(file_name[3:7])
                    except:
                        continue
                    if (lat, lon) in tiles_done:
                        continue
                    color = "blue"
                    content = ""
                    try:
                        tmpf = open(
                            os.path.join(
                                working_dir,
                                "Ortho4XP_"
                                + FNAMES.short_latlon(lat, lon)
                                + ".cfg",
                            ),
                            "r",
                        )
                        found_config = True
                    except:
                        found_config = False
                    if found_config:
                        prov = zl = ""
                        for line in tmpf.readlines():
                            if line[:15] == "default_website":
                                prov = line.strip().split("=")[1][:4]
                            elif line[:10] == "default_zl":
                                value = line.partition("=")[2].strip()
                                zl = int(value) if value.isdecimal() and len(value) <= 2 else ""
                                break
                        tmpf.close()
                        if not prov:
                            prov = "?"
                        if zl:
                            color = dico_color.get(zl, "blue")
                        else:
                            zl = "?"
                        content = prov + "\n" + str(zl)
                    else:
                        content = "?"
                    link = os.path.join(
                        CFG.custom_scenery_dir,
                        "zOrtho4XP_" + os.path.basename(working_dir),
                    )
                    linked = self._scenery_link_matches(link, working_dir)
                    tiles_done[(lat, lon)] = (color, content, dir_name, linked)
        return tiles_done, tiles_todo

    def _poll_preview_existing_tiles(self, request_id):
        self._preview_poll_id = None
        if request_id != self._preview_request_id or not self.winfo_exists():
            return
        if not self._tile_scan_job.done():
            self._preview_poll_id = self.after(
                50, lambda: self._poll_preview_existing_tiles(request_id)
            )
            return
        try:
            tiles_done, _ = self._tile_scan_job.result()
        except Exception as error:
            UI.vprint(
                0,
                UI.ui_text(f"Could not scan tiles: {error}", f"タイルを読み込めませんでした: {error}"),
            )
            return
        self.apply_preview_existing_tiles(tiles_done, list(self.dico_tiles_todo))

    def apply_preview_existing_tiles(self, tiles_done, tiles_todo):
        if self.dico_tiles_done:
            for tile in self.dico_tiles_done:
                for objid in self.dico_tiles_done[tile][:2]:
                    self.canvas.delete(objid)
        self.dico_tiles_done = {}
        for (lat, lon), item in tiles_done.items():
            color, content, dir_name, link = item
            [x0, y0] = GEO.wgs84_to_pix(lat + 1, lon, self.earthzl)
            [x1, y1] = GEO.wgs84_to_pix(lat, lon + 1, self.earthzl)
            rect = (
                self.canvas.create_rectangle(
                    x0, y0, x1, y1, fill=color, stipple="gray12"
                )
                if not OsX
                else self.canvas.create_rectangle(
                    x0, y0, x1, y1, outline="black"
                )
            )
            text = self.canvas.create_text(
                (x0 + x1) // 2,
                (y0 + y1) // 2,
                justify=CENTER,
                text=content,
                fill="black",
                font=("Helvetica", "12", "normal"),
            )
            self.dico_tiles_done[(lat, lon)] = (rect, text, dir_name)
            if link:
                if not OsX:
                    self.canvas.itemconfig(rect, stipple="gray50")
                else:
                    self.canvas.itemconfig(
                        text, font=("Helvetica", "12", "bold underline")
                    )
        for (lat, lon) in tiles_todo:
            [x0, y0] = GEO.wgs84_to_pix(lat + 1, lon, self.earthzl)
            [x1, y1] = GEO.wgs84_to_pix(lat, lon + 1, self.earthzl)
            objid = self.dico_tiles_todo.get((lat, lon))
            if objid:
                self.canvas.delete(objid)
            self.dico_tiles_todo[(lat, lon)] = (
                self.canvas.create_rectangle(
                    x0, y0, x1, y1, fill="red", stipple="gray12"
                )
                if not OsX
                else self.canvas.create_rectangle(
                    x0, y0, x1, y1, outline="red", width=2
                )
            )
        return

    def trash(self):
        match = re.fullmatch(r"([+-][0-9]{2})([+-][0-9]{3})", self.latlon.get().strip())
        if match:
            lat, lon = map(int, match.groups())
        if not match or not (-85 <= lat <= 84 and -180 <= lon <= 179):
            UI.vprint(
                0,
                UI.ui_text(
                    "Enter a valid active tile (e.g. +35+139).",
                    "有効なアクティブタイルを入力してください（例 +35+139）。",
                ),
            )
            return
        if (lat, lon) != (self.active_lat, self.active_lon):
            self._select_active_tile(lat, lon)

        for label, path_for_tile in (("OSM data", FNAMES.osm_dir), ("Mask data", FNAMES.mask_dir)):
            if self.v_[label].get():
                try:
                    shutil.rmtree(path_for_tile(lat, lon))
                except OSError as error:
                    UI.vprint(3, error)
        if self.v_["Imagery cache"].get():
            self._delete_imagery_cache(lat, lon)
        if self.grouped:
            return

        displayed_tile = self.dico_tiles_done.get((lat, lon))
        dir_name = displayed_tile[2] if displayed_tile else FNAMES.tile_dir(lat, lon)
        tile_dir = os.path.join(self.working_dir, dir_name)
        whole_tile = self.v_["Tile (whole)"].get()
        if not whole_tile and not self.v_["Tile (textures)"].get():
            return
        path = tile_dir if whole_tile else os.path.join(tile_dir, "textures")
        try:
            if os.path.islink(tile_dir):
                raise OSError(UI.ui_text("Tile folder is a symlink.", "タイルフォルダはシンボリックリンクです。"))
            shutil.rmtree(path)
        except OSError as error:
            UI.vprint(0, UI.ui_text(f"Could not delete {path}: {error}", f"{path} を削除できませんでした: {error}"))
            return
        if whole_tile:
            if displayed_tile:
                for objid in displayed_tile[:2]:
                    self.canvas.delete(objid)
                del self.dico_tiles_done[(lat, lon)]
            self.threaded_preview()

    def _delete_imagery_cache(self, lat, lon):
        import O4_RAMDisk_Utils

        try:
            roots = O4_RAMDisk_Utils.imagery_cache_roots()
            if roots:
                cache_files = [
                    path
                    for root in roots
                    for path in FNAMES.imagery_cache_files_for_tile(
                        lat, lon, IMG.providers_dict, root=root
                    )
                ]
                if not O4_RAMDisk_Utils.remove_imagery_cache_files(cache_files):
                    raise O4_RAMDisk_Utils.RamDiskConflict(
                        UI.ui_text(
                            "The RAM disk imagery cache became unavailable.",
                            "RAMディスクの画像キャッシュが利用できなくなりました。",
                        )
                    )
                return
            if os.path.islink(FNAMES.Imagery_dir):
                UI.vprint(
                    0,
                    UI.ui_text(
                        "Imagery cache deletion was refused because RAM disk ownership is unknown.",
                        "RAMディスクの所有状態を確認できないため、画像キャッシュの削除を拒否しました。",
                    ),
                )
                return
            for path in FNAMES.imagery_cache_files_for_tile(lat, lon, IMG.providers_dict):
                path.unlink(missing_ok=True)
        except (O4_RAMDisk_Utils.RamDiskError, OSError) as error:
            UI.vprint(
                0,
                UI.ui_text(
                    f"Could not delete the imagery cache for this tile: {error}",
                    f"このタイルの画像キャッシュを削除できませんでした: {error}",
                ),
            )

    def select_tile(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        lat, lon = (floor(value) for value in GEO.pix_to_wgs84(x, y, self.earthzl))
        self._select_active_tile(lat, lon)

    def _select_active_tile(self, lat, lon):
        self.active_lat = lat
        self.active_lon = lon
        self.latlon.set(FNAMES.short_latlon(lat, lon))
        self.canvas.delete(self.active_tile)
        x0, y0 = GEO.wgs84_to_pix(lat + 1, lon, self.earthzl)
        x1, y1 = GEO.wgs84_to_pix(lat, lon + 1, self.earthzl)
        self.active_tile = self.canvas.create_rectangle(
            x0, y0, x1, y1, fill="", outline="yellow", width=3
        )
        self.parent.lat.set(lat)
        self.parent.lon.set(lon)

    @staticmethod
    def _scenery_link_matches(link, target):
        try:
            return os.path.islink(link) and os.path.isdir(link) and os.path.samefile(link, target)
        except OSError:
            return False

    def toggle_to_custom(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        lat, lon = (floor(value) for value in GEO.pix_to_wgs84(x, y, self.earthzl))
        selected = self.dico_tiles_done.get((lat, lon))
        if selected is None:
            return
        if self.grouped:
            link_name = "zOrtho4XP_" + os.path.basename(self.working_dir)
            target = os.path.realpath(self.working_dir)
            affected = self.dico_tiles_done.values()
        else:
            link_name = FNAMES.tile_dir(lat, lon)
            target = os.path.realpath(os.path.join(self.working_dir, selected[2]))
            affected = (selected,)
        link = os.path.join(CFG.custom_scenery_dir, link_name)
        if not os.path.isdir(CFG.custom_scenery_dir):
            UI.vprint(0, UI.ui_text("Select a valid Custom Scenery folder.", "有効なCustom Sceneryフォルダを選択してください。"))
            return
        try:
            if os.path.islink(link):
                if self._scenery_link_matches(link, target):
                    os.unlink(link)
                else:
                    if not os.path.isdir(target):
                        raise FileNotFoundError(target)
                    os.unlink(link)
                    os.symlink(target, link, target_is_directory=True)
            elif os.path.lexists(link):
                UI.vprint(
                    0,
                    UI.ui_text(
                        f"Cannot replace existing file or folder: {link}",
                        f"既存のファイルまたはフォルダを置き換えられません: {link}",
                    ),
                )
            else:
                if not os.path.isdir(target):
                    raise FileNotFoundError(target)
                os.symlink(target, link, target_is_directory=True)
        except OSError as error:
            UI.vprint(
                0,
                UI.ui_text(
                    f"Could not update the Custom Scenery link: {error}",
                    f"Custom Sceneryのリンクを更新できませんでした: {error}",
                ),
            )
        linked = self._scenery_link_matches(link, target)
        for rectangle, label, _ in affected:
            if OsX:
                style = "bold underline" if linked else "normal"
                self.canvas.itemconfig(label, font=("Helvetica", "12", style))
            else:
                self.canvas.itemconfig(rectangle, stipple="gray50" if linked else "gray12")
        if self._preview_poll_id is not None:
            self.threaded_preview()

    def add_tile(self, event):
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        (lat, lon) = [floor(t) for t in GEO.pix_to_wgs84(x, y, self.earthzl)]
        if (lat, lon) not in self.dico_tiles_todo:
            [x0, y0] = GEO.wgs84_to_pix(lat + 1, lon, self.earthzl)
            [x1, y1] = GEO.wgs84_to_pix(lat, lon + 1, self.earthzl)
            if not OsX:
                self.dico_tiles_todo[(lat, lon)] = self.canvas.create_rectangle(
                    x0, y0, x1, y1, fill="red", stipple="gray12"
                )
            else:
                self.dico_tiles_todo[(lat, lon)] = self.canvas.create_rectangle(
                    x0 + 2, y0 + 2, x1 - 2, y1 - 2, outline="red", width=1
                )
        else:
            self.canvas.delete(self.dico_tiles_todo[(lat, lon)])
            self.dico_tiles_todo.pop((lat, lon), None)
        return

    def batch_build(self):
        list_lat_lon = sorted(self.dico_tiles_todo.keys())
        if not list_lat_lon:
            return
        (lat, lon) = list_lat_lon[0]
        try:
            tile = CFG.Tile(lat, lon, self.custom_build_dir)
        except:
            return 0
        args = [
            tile,
            list_lat_lon,
            self.v_["Assemble vector data"].get(),
            self.v_["Triangulate 3D mesh"].get(),
            self.v_["Draw water masks"].get(),
            self.v_["Build imagery/DSF"].get(),
            self.v_["Extract overlays"].get(),
            self.v_["Read per tile cfg"].get(),
        ]
        return self.parent._start_background_stage(
            "Batch build", TILE.build_tile_list, *args
        )

    def scroll_start(self, event):
        self.canvas.config(cursor="closedhand")
        self.canvas.focus_set()
        self.canvas.scan_mark(event.x, event.y)
        return

    def scroll_move(self, event):
        self.canvas.scan_dragto(event.x, event.y, gain=1)
        self.queue_redraw()
        return

    def scroll_stop(self, event):
        self.canvas.config(cursor="")
        return

    def queue_redraw(self):
        if self._redraw_id:
            self.after_cancel(self._redraw_id)
        self._redraw_id = self.after(100, self.redraw_canvas)

    def _on_mousewheel(self, event):
        delta = -1 * event.delta
        self.canvas.yview_scroll(int(delta), "units")
        self.queue_redraw()

    def _on_shift_mousewheel(self, event):
        delta = -1 * event.delta
        self.canvas.xview_scroll(int(delta), "units")
        self.queue_redraw()

    def redraw_canvas(self):
        self._redraw_id = None
        if not self.winfo_exists():
            return
        x0 = max(0, self.canvas.canvasx(0))
        y0 = max(0, self.canvas.canvasy(0))
        nx0 = int((8 * x0) // self.resolution)
        ny0 = int((8 * y0) // self.resolution)
        if (nx0, ny0) != (self.nx0, self.ny0):
            self.nx0, self.ny0 = nx0, ny0
            self.draw_canvas(nx0, ny0)

    def draw_canvas(self, nx0, ny0):
        if self._redraw_poll_id is not None:
            self.after_cancel(self._redraw_poll_id)
        job = Future()
        grid_size = 2 ** (self.earthzl - 3)
        fileprefix = os.path.join(FNAMES.Utils_dir, "Earth", f"Earth2_ZL{self.earthzl}_")

        def load_images():
            images = []
            try:
                for y in range(ny0, min(ny0 + 2, grid_size)):
                    for x in range(nx0, min(nx0 + 2, grid_size)):
                        filename = f"{fileprefix}{x}_{y}.jpg"
                        with Image.open(filename) as image:
                            images.append((x, y, image.copy()))
            except Exception as error:
                job.set_exception(error)
            else:
                job.set_result(images)

        threading.Thread(target=load_images, daemon=True).start()
        self._redraw_poll_id = self.after(20, lambda: self._apply_earth_images(job))

    def _apply_earth_images(self, job):
        self._redraw_poll_id = None
        if not self.winfo_exists():
            return
        if not job.done():
            self._redraw_poll_id = self.after(20, lambda: self._apply_earth_images(job))
            return
        try:
            photos = [(x, y, ImageTk.PhotoImage(image)) for x, y, image in job.result()]
        except Exception as error:
            UI.vprint(
                0,
                UI.ui_text(
                    f"Could not load the Earth preview: {error}",
                    f"世界地図のプレビューを読み込めませんでした: {error}",
                ),
            )
            return
        for item_id, _ in self._earth_images:
            self.canvas.delete(item_id)
        self._earth_images = []
        for x, y, photo in photos:
            item_id = self.canvas.create_image(
                x * self.resolution / 8,
                y * self.resolution / 8,
                anchor=NW,
                image=photo,
            )
            self.canvas.tag_lower(item_id)
            self._earth_images.append((item_id, photo))

    def destroy(self):
        for name in ("_redraw_id", "_redraw_poll_id", "_preview_poll_id"):
            callback = getattr(self, name, None)
            if callback is not None:
                self.after_cancel(callback)
                setattr(self, name, None)
        super().destroy()

    def exit(self):
        self.destroy()
