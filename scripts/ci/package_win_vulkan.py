#!/usr/bin/env python3
"""Smoke-test built Windows DLLs and package transcribe-native tarball."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path


def smoke_test(bin_dir: Path) -> None:
    bin_dir = bin_dir.resolve()
    dlls = sorted(p.name for p in bin_dir.glob("*.dll"))
    print("Built DLLs:", dlls)
    for req in ("transcribe.dll", "ggml.dll", "ggml-base.dll", "ggml-vulkan.dll"):
        if req not in dlls:
            raise SystemExit(f"Missing required DLL: {req}")

    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(bin_dir))
    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")

    lib = ctypes.CDLL(str(bin_dir / "transcribe.dll"))
    lib.transcribe_version.restype = ctypes.c_char_p
    print("transcribe_version:", lib.transcribe_version().decode("utf-8", "replace"))

    for sym in (
        "transcribe_init_backends",
        "transcribe_session_set_draft_bias",
        "transcribe_session_get_last_generated_tokens",
        "transcribe_session_get_draft_stats",
    ):
        if not hasattr(lib, sym):
            raise SystemExit(f"Missing exported symbol: {sym}")

    lib.transcribe_init_backends.argtypes = [ctypes.c_char_p]
    lib.transcribe_init_backends.restype = ctypes.c_int
    rc = lib.transcribe_init_backends(str(bin_dir).encode("utf-8"))
    if rc != 0:
        raise SystemExit(f"transcribe_init_backends failed with rc={rc}")

    lib.transcribe_session_get_draft_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    a, b, c, d = ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_int(-1)
    lib.transcribe_session_get_draft_stats(
        None, ctypes.byref(a), ctypes.byref(b), ctypes.byref(c), ctypes.byref(d)
    )
    if (a.value, b.value, c.value, d.value) != (0, 0, 0, 0):
        raise SystemExit(f"Unexpected null draft stats: {(a.value, b.value, c.value, d.value)}")
    print("Smoke test PASSED")


def package_bundle(bin_dir: Path, out_dir: Path, version: str, archive_name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tar = out_dir / archive_name
    bundle_root = "transcribe-native-windows-x86_64-cpu-vulkan"

    abihash = (
        Path("include/transcribe.abihash").read_text(encoding="utf-8").strip().splitlines()[0].strip()
    )
    contract = (
        json.dumps(
            {
                "version": version,
                "header_hash": abihash,
                "backends": ["vulkan", "cpu"],
                "lane": "cpu-vulkan",
            },
            indent=2,
        ).encode("utf-8")
        + b"\n"
    )

    members: dict[str, bytes] = {}
    for dll in sorted(bin_dir.glob("*.dll")):
        members[dll.name] = dll.read_bytes()
    members["contract.json"] = contract
    for lic in (
        "LICENSE",
        "ggml/LICENSE",
        "src/third_party/miniz/LICENSE",
        "src/third_party/silero_vad/LICENSE",
    ):
        p = Path(lic)
        if p.is_file():
            members["licenses/" + lic] = p.read_bytes()

    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in sorted(members):
            data = members[rel]
            info = tarfile.TarInfo(name=f"{bundle_root}/{rel}")
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o755 if rel.endswith(".dll") else 0o644
            tf.addfile(info, io.BytesIO(data))

    digest = hashlib.sha256(out_tar.read_bytes()).hexdigest()
    (out_dir / f"{out_tar.name}.sha256").write_text(
        f"{digest}  {out_tar.name}\n", encoding="utf-8"
    )
    print(f"Packaged {out_tar} ({out_tar.stat().st_size / 1e6:.2f} MB), sha256={digest}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--archive-name", required=True)
    args = ap.parse_args()
    bin_dir = Path(args.bin_dir)
    smoke_test(bin_dir)
    package_bundle(bin_dir, Path(args.out_dir), args.version, args.archive_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
