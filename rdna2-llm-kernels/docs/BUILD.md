# Build and Test — RDNA2 LLM Kernel Pack

## Requirements (Phase 0, Windows validated)

- CMake ≥ 3.24, Ninja, ROCm installation (validated with ROCm 7.18.26491-24f2d5fc1e at `C:\Rocm10`), AMD clang 24.0.0git (`C:\Rocm10\lib\llvm\bin\clang.exe` / `clang++.exe`), Windows SDK `rc.exe` (CMake resource compiler requirement on Windows).
- No Blood compiler/runtime is required for the standalone CMake build. Blood 0.0.25 is needed only for the optional `adapters/blood_reference` package.
- Linux: same CMake project with ROCm clang and `RDNA2_ROCM_ROOT`; not validated in Phase 0 (each OS must be validated separately).

## Configure and build

```powershell
$env:Path = "C:\Rocm10\lib\llvm\bin;C:\Rocm10\bin;$env:Path"
cmake -S rdna2-llm-kernels -B rdna2-llm-kernels\build -G Ninja `
  -DCMAKE_C_COMPILER="C:/Rocm10/lib/llvm/bin/clang.exe" `
  -DCMAKE_CXX_COMPILER="C:/Rocm10/lib/llvm/bin/clang++.exe" `
  -DCMAKE_RC_COMPILER="C:/Program Files (x86)/Windows Kits/10/bin/10.0.22621.0/x64/rc.exe" `
  -DCMAKE_BUILD_TYPE=Release -DRDNA2_ROCM_ROOT=C:/Rocm10 -DRDNA2_HIP_ARCH=gfx1031
cmake --build rdna2-llm-kernels\build
```

Targets:
- `rdna2_llm_kernels` (`rdna2_llm_kernels.dll` + import library): public C ABI library. Phase 0 implements version/device/capability/registry/format queries and error helpers; all operator entry points return `RDNA2_ERR_UNSUPPORTED`.
- `rdna2_llm_smoke` (`rdna2_llm_smoke.dll`): test-only gfx1031 vector-add kernel, launched on a caller-supplied HIP stream.
- `test_abi_c.exe`, `test_abi_cpp.exe`, `test_smoke.exe`: C99/C++17 consumer + device/stream smoke executables.
- `build/build_metadata.txt`: compiler, ROCm/HIP version, architecture, flags, git commit, generator.
- Install rules: `cmake --install rdna2-llm-kernels\build --prefix <prefix>` installs headers, DLL/import lib and `rdna2_llm_kernelsConfig.cmake` export set.

## Windows ROCm runtime handling

On this machine `System32` contains a different `amdhip64_7.dll` that does not see `gfx1031`. The standalone library therefore loads the ROCm HIP runtime explicitly by path on Windows (`RDNA2_HIP_DLL`, then `ROCM_PATH`/`HIP_PATH` `bin/amdhip64_7.dll`, then `C:\Rocm10\bin\amdhip64_7.dll`, then default names) using only device-query symbols; the built library DLL imports no `amdhip64` and no external runtime. For the test-only smoke library/driver (which link HIP directly), CMake copies `${RDNA2_ROCM_ROOT}/bin/amdhip64_7.dll` beside the test executables in the build directory so the Windows loader resolves it before System32. On non-Windows the library links the ROCm runtime normally.

## Recorded Phase 0 verification (see [`PHASE0_BUILD_TEST_OUTPUT.txt`](PHASE0_BUILD_TEST_OUTPUT.txt))

- Configure: CMake 4.2.3, Ninja, AMD clang 24.0.0git, ROCm 7.18.26491-24f2d5fc1e, gfx1031; build metadata recorded.
- Build: `rdna2_llm_kernels.dll` (22,528 B), `rdna2_llm_smoke.dll` (18,944 B), `test_abi_c.exe`, `test_abi_cpp.exe`, `test_smoke.exe`; clean build after warnings cleanup (`_CRT_SECURE_NO_WARNINGS` for getenv on MSVC CRT).
- `test_abi_c.exe`: version 0.1.0 ABI 1, compiler string, device AMD Radeon RX 6700 XT `gfx1031` wavefront 32, CUs 20, supported=1, registry 27 planned records, planned ops mask `0xfffe`, planned formats mask `0x21e`, unsupported op returns `RDNA2_ERR_UNSUPPORTED`; negative ABI/struct-size/format/index checks pass.
- `test_abi_cpp.exe`: C++17 compile/static-assert/consumer pass; all records planned; unsupported attention/sampling fail cleanly.
- `test_smoke.exe`: public device query reports `AMD Radeon RX 6700 XT gfx1031 wavefront=32 CUs=20 mem=12272 MB arch_supported=1`; standalone gfx1031 vector-add kernel on caller-created HIP stream n=4096 mismatches=0.
- `tests/test_standalone_dependency.py`: 15 core files scanned, 0 forbidden references; DLL imports `KERNEL32.dll`, `MSVCP140.dll`, `VCRUNTIME140*.dll`, `api-ms-win-crt-*.dll` only (no Blood/pytorch/llama DLLs).
- Optional Blood adapter (`adapters/blood_reference`): `blood test` 3/3 pass, `blood check` ok, `blood lint` 0 findings, `blood build --emit cdylib` produced `rdna2_llm_blood_reference.dll` (65,024 B). Blood 0.0.25 is installed/current and its skill was read.

## Protected-file guard

Before any commit that touches the parent repository, verify protected files against [`PROTECTED_FILES.md`](PROTECTED_FILES.md). Phase 0 changed no protected file; the parent repository's existing tests, production blobs and W4A16 freeze/D2 state remain intact.
