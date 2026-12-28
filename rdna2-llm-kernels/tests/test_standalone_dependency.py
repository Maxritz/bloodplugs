"""Verify the standalone library core has no external language-runtime dependency.

Scans core headers/sources/CMake/tests (excluding optional adapters/blood_* and
docs) for forbidden references, inspects build metadata, and checks the built
DLL's COFF imports when llvm-readobj is available.

Run: python tests/test_standalone_dependency.py [build_dir]
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    build = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build"
    scanned = []
    for sub in ("include", "src"):
        for p in (ROOT / sub).rglob("*"):
            if p.is_file():
                scanned.append(p)
    for name in ("CMakeLists.txt",):
        p = ROOT / name
        if p.exists():
            scanned.append(p)
    for name in ("smoke_vector_add.hip", "smoke_driver.cpp", "test_abi_c.c", "test_abi_cpp.cpp"):
        p = ROOT / "tests" / name
        if p.exists():
            scanned.append(p)
    bad = []
    for p in scanned:
        if p.suffix.lower() == ".blood":
            bad.append(f"{p}: Blood source in core tree")
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if re.search(r"blood", text, re.IGNORECASE):
            bad.append(f"{p}: contains forbidden 'blood' reference")
    ok = len(bad) == 0
    print(f"core files scanned: {len(scanned)}, forbidden references: {len(bad)}")
    for b in bad:
        print("  FAIL", b)

    meta = build / "build_metadata.txt"
    if meta.exists():
        print("build metadata:")
        print(meta.read_text(encoding="utf-8").strip())
    else:
        print("WARN: build_metadata.txt not found in", build)

    dll = build / "rdna2_llm_kernels.dll"
    if dll.exists():
        readobj = Path(r"C:\Rocm10\lib\llvm\bin\llvm-readobj.exe")
        if not readobj.exists():
            readobj = Path(r"C:\Rocm10\lib\llvm\bin\llvm-objdump.exe")
        if readobj.exists() and readobj.name == "llvm-readobj.exe":
            r = subprocess.run([str(readobj), "--coff-imports", str(dll)], capture_output=True, text=True, timeout=30)
            imports = re.findall(r"Name:\s*(\S+)", r.stdout)
            print("DLL imports:", sorted(set(imports)))
            dep_bad = [x for x in imports if "blood" in x.lower()]
            if dep_bad:
                ok = False
                print("  FAIL forbidden imports:", dep_bad)
        else:
            print("llvm-readobj unavailable; skipped binary import check")
    else:
        print("WARN: built DLL not found at", dll)
    print("STANDALONE-DEPENDENCY:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())



