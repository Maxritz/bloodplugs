# Blood Setup, Skill Review and Feasibility Assessment for RDNA2 LLM Kernels

## 1. Setup verification

- **Source:** https://github.com/anomalyco/blood (checked repository README and skill).
- **Installed toolchain:** Blood `0.0.25 (#02fef4fd, store vintage #e480e909)` at `C:\Users\rr\AppData\Local\Programs\Blood\bin` on `PATH`; `blood --version` reports 0.0.25 and `blood update --check` reports "blood 0.0.25 is up to date".
- **Skill:** loaded via the OpenCode `blood` skill (`C:\Users\rr\.config\opencode\skills\blood`, `SKILL.md` + `references/{language,errors,traps}.md`). Key rules applied: `pub`/`priv`, `let`, `loop`, `fails`/`needs`, `@export`, `provide`, C ABI `ffi: Ffi { symbols: [...] }`, no `/* */` comments, one statement per line.
- **Smoke verification:** `blood new <temp> --lib` + `blood test` passed 1/1; optional project package `adapters/blood_reference` passed `blood test` (3/3), `blood check` (ok), `blood lint` (0 findings), and `blood build rdna2_llm_reference --emit cdylib` produced `rdna2_llm_blood_reference.dll` (65,024 B).

## 2. What Blood can and cannot do for this project (v0.0.25)

| Need | Blood capability | Assessment |
|---|---|---|
| Host C ABI (`@export`, structs `@repr(C)`, C header) | Supported: `@export`, `@repr(C)`, `--emit cdylib --emit-header`, `extern service` FFI, C link options | **Feasible** for host ABI wrappers, registry/planner, packers, reference implementations and adapters (existing BloodPlugs uses Blood for its host ABI/dispatch/planner + embedded HIP blobs). |
| Pure host reference/CPU logic, format packing, dispatch policy | Supported: pure functions, tests, bitwise ops, `std` packages (e.g., `pkg/gguf` for GGUF headers/tensors) | **Feasible**; demonstrated by `adapters/blood_reference` (signed INT4 pair packing/unpacking, format catalogue, INT4 dispatch mirror, C export build). |
| ROCm/HIP runtime interaction from host | Via `extern service` FFI / C bridge (as in existing `hip_bridge.c`); no built-in ROCm runtime wrapper | Feasible only with a C/HIP bridge or dynamic loading; BloodPlugs pattern is reference. |
| GPU kernel language for gfx1031 RDNA2 ISA / wave32 / VALU dot builtins / LDS fragments / HIP streams | **Not available in Blood 0.0.25.** Blood compiles native CPU code and WebAssembly; it has no AMDGPU kernel backend or intrinsics for `v_dot8_i32_i4`/`v_dot2_f32_f16`/LDS/wave32. `pkg/gpu` is a host-side GPU abstraction/WebGPU-style simulation layer, not an AMD kernel compiler. | **Not feasible for device kernels**; kernels must remain ROCm HIP C++ compiled by ROCm clang for `gfx1031` (as existing `kernels/*.hip` + embedded HSACO blobs demonstrate). |
| Standalone pack build without Blood | Blood 0.0.25 is pre-alpha and Windows support experimental; plan §1 requires standalone build without Blood compiler/runtime | **Primary pack must be C/C++/HIP via CMake**; Blood code stays optional adapter/tooling and must not be a build/runtime dependency. |

## 3. Recommended role of Blood

1. **Primary deliverable:** standalone CMake + C ABI + HIP kernel library in `rdna2-llm-kernels/` (no Blood dependency). Build/test proven without Blood compiler/runtime.
2. **Optional Blood extension/reference (`adapters/blood_reference`):** pure-Blood reference logic (packing/unpacking, format catalogue, dispatch mirror), tests and optional cdylib. It currently builds and tests with Blood 0.0.25 (3/3 tests pass, check/lint clean, cdylib built). It is excluded from the standalone CMake build and can be extended later with format reference unpackers/packers (e.g., Q8_0/Q4/Q5/K-quant and W4A16 G32 reference validation) and C ABI parity harnesses.
3. **What not to put in Blood:** gfx1031 device kernels, the production hot path/dispatch ABI required by unrelated engines, or anything that makes the standalone pack depend on Blood. Existing BloodPlugs remains the reference implementation and regression baseline; W4A16 research is frozen (tag `w4a16-research-frozen-v3`) and W4A16 quantisation quality work is not restarted.
4. **Future:** if Blood adds an AMDGPU/HIP kernel backend or intrinsics, the per-operator optimal-path table can be revisited; until then, device paths are pure RDNA2 ROCm HIP.

## 4. Evidence (commands run)

- `blood --version` → `blood 0.0.25 (#02fef4fd, store vintage #e480e909)`.
- `blood update --check` → `blood 0.0.25 is up to date`.
- `blood test` in `adapters/blood_reference` → `ok listed=0 picked=3 executed=3 passed=3 failed=0 skipped=0 refused=0`.
- `blood check` → `ok: check`; `blood lint` → `ok: 0 lint findings`.
- `blood build rdna2_llm_reference --emit cdylib -o build/rdna2_llm_blood_reference.dll` → built 65,024 B DLL.
