---
paths:
  - "src/ASHelper.swift"
  - "Utils/src/**"
  - "Utils/run/**"
  - "Utils/CMakeLists.txt"
---

# Native binaries

The Python code calls the deployed binaries in `Utils/{lin,mac,win}/`. When changing arguments or output formats, check the calling Python code too.

## ASHelper (Swift)

- After a change, run `./Utils/run/build_ashelper.sh`. On success it replaces `Utils/mac/ASHelper`, which is tracked in Git. CMake does not update it.
- It is a single-file CLI, so don't use `xcodebuild`, `swift build`, or a String Catalog.
- `src/ASHelper` and `src/ASHelper_test` are not used at runtime.
- On Apple Silicon, check the Metal path with `./Utils/run/verify_metal.sh --keep-artifacts`. A generated DDS alone does not prove GPU execution; check `effective_backend` and `dispatch` in the log.

## Triangle4XP (C)

- Build with `cmake -S Utils -B Utils/build && cmake --build Utils/build`.
- The output is `Utils/build/Triangle4XP`. The runtime binary, `Utils/mac/Triangle4XP`, is not updated. Ask the user before deploying it, and if it is not deployed, say so.
- Use `Utils/run/install.py` only when the release builds for `lin`, `mac`, and `win` all exist.
