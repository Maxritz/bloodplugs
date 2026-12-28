# RDNA2 LLM Kernel Pack

Standalone, engine-independent ROCm/HIP kernel library for AMD RDNA2 (`gfx1031` first). The public C ABI lets an engine link/load one library, query device/capabilities, and call GEMM/GEMV, attention, normalisation, RoPE, KV-cache, activation, sampling and MoE operations with its own GPU allocations and HIP stream. It does not require the Blood compiler/runtime, llama.cpp, ggml, PyTorch, or a specific model loader.

**Phase 0 status (2026-12-28):** repository audit, protected-file freeze, standalone CMake build, versioned C ABI (v1), capability/format registry catalogue, minimal device-query library, C/C++ consumer smoke tests, and a tiny gfx1031 vector-add smoke kernel are complete. **No LLM operator kernels or format loaders are implemented yet**: all operator entry points return `RDNA2_ERR_UNSUPPORTED`; every registry record is `PLANNED, compiled=0, reachable=0`; every format reports `implemented=0, validated=0`. See [`docs/TASK_LEDGER.md`](docs/TASK_LEDGER.md) for the phase gates and next tasks.

## Layout

```text
rdna2-llm-kernels/
  CMakeLists.txt
  README.md
  include/rdna2_llm/{rdna2_llm.h,types.h,formats.h,registry.h}
  src/runtime/{hip_context.cpp,device_query.cpp,error.cpp}
  src/internal/error_internal.h
  src/host/{registry.cpp,dispatch.cpp}
  src/{matrix,ops,attention,sampling,moe,optional,reference}/   # Phase 1+ family dirs
  tests/{smoke_vector_add.hip,smoke_driver.cpp,test_abi_c.c,test_abi_cpp.cpp,test_standalone_dependency.py}
  benchmarks/  profiles/gfx1031/  adapters/{generic_c,ggml,blood_reference}/
  docs/{API.md,SOURCE_AUDIT_AND_REUSE_MAP.md,PROTECTED_FILES.md,KERNEL_CATALOGUE.md,
        FORMAT_SUPPORT.md,NUMERICS.md,BLOOD_ASSESSMENT.md,TASK_LEDGER.md,BUILD.md,
        PHASE0_BUILD_TEST_OUTPUT.txt}
```

The optional Blood reference/extension package lives in `adapters/blood_reference/` (pure-Blood int4 packing, format catalogue, dispatch mirror; 3/3 tests pass with Blood 0.0.25). It is **not** part of the standalone CMake build and device kernels remain pure HIP/ROCm (Blood 0.0.25 has no AMDGPU kernel backend; see [`docs/BLOOD_ASSESSMENT.md`](docs/BLOOD_ASSESSMENT.md)).

## Quick build (Windows, ROCm 7.x)

```powershell
$env:Path = "C:\Rocm10\lib\llvm\bin;C:\Rocm10\bin;$env:Path"
cmake -S rdna2-llm-kernels -B rdna2-llm-kernels\build -G Ninja `
  -DCMAKE_C_COMPILER="C:/Rocm10/lib/llvm/bin/clang.exe" `
  -DCMAKE_CXX_COMPILER="C:/Rocm10/lib/llvm/bin/clang++.exe" `
  -DCMAKE_RC_COMPILER="C:/Program Files (x86)/Windows Kits/10/bin/10.0.22621.0/x64/rc.exe" `
  -DCMAKE_BUILD_TYPE=Release -DRDNA2_ROCM_ROOT=C:/Rocm10 -DRDNA2_HIP_ARCH=gfx1031
cmake --build rdna2-llm-kernels\build
$env:Path = "C:\Users\rr\Desktop\sources\bloodplugs\rdna2-llm-kernels\build;C:\Rocm10\bin;$env:Path"
.\rdna2-llm-kernels\build\test_abi_c.exe
.\rdna2-llm-kernels\build\test_abi_cpp.exe
.\rdna2-llm-kernels\build\test_smoke.exe
python rdna2-llm-kernels\tests\test_standalone_dependency.py rdna2-llm-kernels\build
```

See [`docs/BUILD.md`](docs/BUILD.md) for details, Windows ROCm DLL shadowing handling, metadata and recorded Phase 0 output. **Protected repository files are untouched** (see [`docs/PROTECTED_FILES.md`](docs/PROTECTED_FILES.md)); W4A16 research is frozen at tag `w4a16-research-frozen-v3`, D2 remains sealed, and production INT4 c8 remains protected.

**License:** no license file is added in Phase 0; licensing is a release-gate decision for the project owner (the parent repository has no license file). Blood itself is MIT-licensed; only its optional reference adapter is written in Blood.
