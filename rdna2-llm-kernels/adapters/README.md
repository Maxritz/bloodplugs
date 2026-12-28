# Adapters (Phase 6+, examples not core dependencies)

- `generic_c/` — minimal generic C engine adapter/example (Phase 6).
- `ggml/` — optional ggml-style adapter/example (Phase 6, not a core dependency).
- `blood_reference/` — optional pure-Blood reference/extension package (present now): signed INT4 pair packing/unpacking, format catalogue, INT4 dispatch mirror; 3/3 Blood tests pass, check/lint clean, optional cdylib build. Blood 0.0.25 has no AMDGPU kernel backend, so RDNA2 device kernels remain ROCm HIP; the standalone CMake build does not depend on Blood.
