# Ortho4XP-Mac

A Python/Tkinter app whose entry point is `Ortho4XP.py`. `src/ASHelper.swift` is a macOS CLI and `Utils/src/Triangle4XP.c` is a C helper; there is no SwiftUI.

## Commands

Run from the repository root with the `.venv` Python. No linter, formatter, or type checker is configured.

```sh
.venv/bin/python -m py_compile <changed .py files>
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q tests/test_gsi_dem.py            # one file
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q tests/test_gsi_dem.py -k <name>  # one test
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q tests/                           # full suite (about 8 minutes)
.venv/bin/python Ortho4XP.py [<lat> <lon> [<imagery> <zl>]]  # no arguments: GUI; with arguments: builds a real tile
```

- Always give pytest a path under `tests/`. Without one it also collects `scratch/test_*.py` and `test_airport_array.py`. These are manual scripts, some of which write config files on import, so read them before running them.
- Run the full suite in the background.

## Conventions

- Before changing code, check its entry points, callers, dependencies, state, and side effects. Don't implement from guesses.
- New tests add `src/` to `sys.path`, import the target module directly, and `monkeypatch` the paths in `O4_File_Names` (`FNAMES`) to a temporary directory. There is no conftest.
- Write UI text in English and Japanese together with `ui_text(english, japanese)` (`O4_UI_Utils`; `_ui_text` inside the GUI). English is the base language. When changing UI text, also check the display, state, and error paths.

## Gotchas

- `O4_Config_Utils` rewrites module variables in other modules. Keep it as the last import in `Ortho4XP.py`.
- Write tile outputs to temporary files (`.dsf.tmp`, `.gpu.tmp.dds`, etc.), validate them, then publish with `os.replace`. Never write directly to the final path. Apply MUXP just before publishing, and don't publish the DSF if it fails.
- Treat these as contracts and don't break them: data flow, public functions, CLI arguments and exit codes (3 = OSM degraded), config keys and values (such as `upscale_backend`), log keys (such as `effective_backend`), and the arguments and output formats of external binaries.
- Keep the fallback order when MetalFX or TensorOps fails: Core Image Lanczos, then the existing CPU path.
- `Elevation_data/`, `OSM_data/`, `Orthophotos/`, `Masks/`, `Tiles/`, `tmp/`, and similar directories hold the user's caches and outputs. Don't bulk-delete or overwrite them for verification; use a temporary directory.

## Workflow

- Stay on the current branch and worktree. Touch branches, worktrees, history, commits, or pushes only when explicitly asked. The automatic commits, pushes, and worktree creation in the global settings do not apply to this repository.
- Before finishing, pass `py_compile` on the changed `.py` files and the related tests. If you changed code used by several modules, pass the full suite too.
- Automated tests don't cover the GUI, real tile builds, rendering in X-Plane, or real GPU dispatch. When a change affects these, report them as unverified.
- Report the diff and its impact, separating what was run, what was not run, and environment limits. Don't state unverified things as fact.

## Docs to read when needed

`docs/development.md` is long. Find the relevant section with `grep -n '^##' docs/development.md` and read only that.

- Execution paths, module responsibilities, Providers, MUXP, or GSI DEM contracts: read `docs/architecture.md`.
- Choosing verification for a change: read the opening bullets of 「検証の選び方」 in `docs/development.md`.
- Using the GSI DEM CLI (`make_gsi_dem.py`): read 「GSI DEM入力管理と生成」 in `docs/development.md`.
- Changing GSI DEM processing performance: read `docs/gsi_dem_performance_plan.md`.
- Changing SSD streaming or the shared-memory handoff: read `docs/performance_shared_memory_plan.md`.
- Working with FP8SR/TensorOps model packs: read `docs/fp8sr-pack.md`.
- Using building generation or other helpers in `tools/`: read `tools/README.md`.
