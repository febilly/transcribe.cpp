#!/usr/bin/env python3
"""Smoke-test built Linux shared libraries and package transcribe-native tarball."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


REQUIRED_LIBS = (
    "libtranscribe.so",
    "libggml.so",
    "libggml-base.so",
    "libggml-vulkan.so",
)

REQUIRED_SYMBOLS = (
    "transcribe_version",
    "transcribe_init_backends",
    "transcribe_device_count",
    "transcribe_session_set_draft_bias",
    "transcribe_session_get_last_generated_tokens",
    "transcribe_session_get_draft_stats",
)


def _is_runtime_so(name: str) -> bool:
    if ".so" not in name:
        return False
    return name.startswith("libtranscribe.so") or name.startswith("libggml")


def _collect_entries(build_dir: Path) -> tuple[dict[str, Path], dict[str, str]]:
    """Collect regular .so* files and symlinks from the CMake build tree."""
    search_dirs = [
        build_dir / "bin",
        build_dir / "src",
        build_dir / "ggml" / "src",
    ]
    # Also scan backend subdirs under ggml/src just in case a build places modules there.
    ggml_src = build_dir / "ggml" / "src"
    if ggml_src.is_dir():
        for child in sorted(ggml_src.iterdir()):
            if child.is_dir() and child.name != "CMakeFiles":
                search_dirs.append(child)

    regulars: dict[str, Path] = {}
    symlinks: dict[str, str] = {}

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for entry in sorted(directory.iterdir()):
            name = entry.name
            if not _is_runtime_so(name):
                continue
            if entry.is_symlink():
                target_name = os.path.basename(os.readlink(entry))
                if target_name and name not in regulars and name not in symlinks:
                    symlinks[name] = target_name
            elif entry.is_file():
                if name not in regulars:
                    regulars[name] = entry
                    symlinks.pop(name, None)

    return regulars, symlinks


def _stage_libraries(build_dir: Path, stage_dir: Path) -> tuple[list[str], dict[str, str]]:
    regulars, symlinks = _collect_entries(build_dir)
    if not regulars:
        raise SystemExit(f"No runtime .so files found under {build_dir}")

    stage_dir.mkdir(parents=True, exist_ok=True)
    staged_regulars: list[str] = []

    for name, src_path in sorted(regulars.items()):
        dst = stage_dir / name
        shutil.copy2(src_path, dst)
        os.chmod(dst, 0o755)
        subprocess.run(
            ["patchelf", "--set-rpath", "$ORIGIN", str(dst)],
            check=True,
        )
        staged_regulars.append(name)

    staged_symlinks: dict[str, str] = {}
    for name, target_name in sorted(symlinks.items()):
        dst = stage_dir / name
        dst.unlink(missing_ok=True)
        os.symlink(target_name, dst)
        staged_symlinks[name] = target_name

    # Verify every symlink resolves cleanly inside stage_dir
    for name, target_name in sorted(staged_symlinks.items()):
        resolved = (stage_dir / name).resolve()
        if not resolved.is_file() or resolved.parent != stage_dir.resolve():
            raise SystemExit(
                f"Broken or escaping symlink: {name} -> {target_name} (resolved={resolved})"
            )

    all_names = set(staged_regulars) | set(staged_symlinks)
    print("Staged regular .so files:", staged_regulars)
    print("Staged .so symlinks:", staged_symlinks)

    for req in REQUIRED_LIBS:
        if req not in all_names:
            raise SystemExit(f"Missing required shared library: {req}")
    if not any(n.startswith("libggml-cpu") for n in all_names):
        raise SystemExit("Missing required libggml-cpu*.so backend module(s)")

    for inspect_lib in ("libtranscribe.so", "libggml-vulkan.so"):
        p = stage_dir / inspect_lib
        if p.exists():
            out = subprocess.run(
                ["readelf", "-d", str(p.resolve())],
                check=False,
                capture_output=True,
                text=True,
            )
            print(f"--- readelf -d {inspect_lib} ---")
            for line in out.stdout.splitlines():
                if any(k in line for k in ("NEEDED", "SONAME", "RPATH", "RUNPATH")):
                    print(" ", line.strip())

    return staged_regulars, staged_symlinks


def smoke_test(lib_dir: Path) -> None:
    lib_dir = lib_dir.resolve()
    lib_path = lib_dir / "libtranscribe.so"
    if not lib_path.is_file():
        raise SystemExit(f"Missing libtranscribe.so in {lib_dir}")

    lib = ctypes.CDLL(str(lib_path))
    lib.transcribe_version.restype = ctypes.c_char_p
    version_str = (lib.transcribe_version() or b"").decode("utf-8", "replace")
    print("transcribe_version:", version_str)

    for sym in REQUIRED_SYMBOLS:
        if not hasattr(lib, sym):
            raise SystemExit(f"Missing exported symbol: {sym}")

    lib.transcribe_init_backends.argtypes = [ctypes.c_char_p]
    lib.transcribe_init_backends.restype = ctypes.c_int
    rc = lib.transcribe_init_backends(str(lib_dir).encode("utf-8"))
    if rc != 0:
        raise SystemExit(f"transcribe_init_backends failed with rc={rc}")

    lib.transcribe_device_count.argtypes = []
    lib.transcribe_device_count.restype = ctypes.c_int
    dev_count = int(lib.transcribe_device_count())
    print("transcribe_device_count:", dev_count)
    if dev_count < 1:
        raise SystemExit(f"Expected >= 1 backend device, got {dev_count}")

    lib.transcribe_session_get_last_generated_tokens.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.transcribe_session_get_last_generated_tokens.restype = ctypes.c_int
    n_tok = int(lib.transcribe_session_get_last_generated_tokens(None, None, 0))
    if n_tok != 0:
        raise SystemExit(f"Unexpected null last_generated_tokens count: {n_tok}")

    lib.transcribe_session_get_draft_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.transcribe_session_get_draft_stats.restype = None
    a, b, c, d = ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_int(-1), ctypes.c_int(-1)
    lib.transcribe_session_get_draft_stats(
        None, ctypes.byref(a), ctypes.byref(b), ctypes.byref(c), ctypes.byref(d)
    )
    if (a.value, b.value, c.value, d.value) != (0, 0, 0, 0):
        raise SystemExit(f"Unexpected null draft stats: {(a.value, b.value, c.value, d.value)}")

    print("Smoke test PASSED")


def package_bundle(
    stage_dir: Path,
    staged_regulars: list[str],
    staged_symlinks: dict[str, str],
    out_dir: Path,
    version: str,
    arch: str,
    archive_name: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_tar = out_dir / archive_name
    bundle_root = f"transcribe-native-linux-{arch}-cpu-vulkan"

    abihash = (
        Path("include/transcribe.abihash")
        .read_text(encoding="utf-8")
        .strip()
        .splitlines()[0]
        .strip()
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

    regular_members: dict[str, tuple[bytes, int]] = {}
    for name in staged_regulars:
        regular_members[name] = ((stage_dir / name).read_bytes(), 0o755)
    regular_members["contract.json"] = (contract, 0o644)

    for lic in (
        "LICENSE",
        "ggml/LICENSE",
        "src/third_party/miniz/LICENSE",
        "src/third_party/silero_vad/LICENSE",
    ):
        p = Path(lic)
        if p.is_file():
            regular_members["licenses/" + lic] = (p.read_bytes(), 0o644)

    all_keys = sorted(set(regular_members) | set(staged_symlinks))
    with tarfile.open(out_tar, "w:gz") as tf:
        for rel in all_keys:
            if rel in staged_symlinks:
                info = tarfile.TarInfo(name=f"{bundle_root}/{rel}")
                info.type = tarfile.SYMTYPE
                info.linkname = staged_symlinks[rel]
                info.mtime = 0
                info.mode = 0o777
                tf.addfile(info)
            else:
                data, mode = regular_members[rel]
                info = tarfile.TarInfo(name=f"{bundle_root}/{rel}")
                info.size = len(data)
                info.mtime = 0
                info.mode = mode
                tf.addfile(info, io.BytesIO(data))

    digest = hashlib.sha256(out_tar.read_bytes()).hexdigest()
    (out_dir / f"{out_tar.name}.sha256").write_text(
        f"{digest}  {out_tar.name}\n", encoding="utf-8"
    )
    print(f"Packaged {out_tar} ({out_tar.stat().st_size / 1e6:.2f} MB), sha256={digest}")


def smoke_tarball(tarball_path: Path) -> None:
    """Extract using the exact flat extraction semantics of model_manager.py and smoke-test."""
    with tempfile.TemporaryDirectory(prefix="transcribe-smoke-") as tmp:
        dest = Path(tmp)
        with tarfile.open(tarball_path, "r:gz") as archive:
            for member in archive.getmembers():
                name = os.path.basename(member.name)
                if not name or "/" in name or "\\" in name:
                    continue
                if not (".so" in name or name == "contract.json"):
                    continue
                target = dest / name
                if member.issym():
                    link_target = os.path.basename(member.linkname)
                    if not link_target or "/" in link_target or "\\" in link_target:
                        continue
                    target.unlink(missing_ok=True)
                    os.symlink(link_target, target)
                elif member.isreg():
                    source = archive.extractfile(member)
                    if source is None:
                        continue
                    with source, open(target, "wb") as out_handle:
                        shutil.copyfileobj(source, out_handle)
                    if ".so" in name:
                        os.chmod(target, 0o755)

        if not (dest / "contract.json").is_file():
            raise SystemExit("contract.json missing after flat extraction")
        contract = json.loads((dest / "contract.json").read_text(encoding="utf-8"))
        print("Extracted contract.json:", contract)
        smoke_test(dest)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--version")
    ap.add_argument("--arch")
    ap.add_argument("--archive-name")
    ap.add_argument("--smoke-tarball")
    args = ap.parse_args()

    if args.smoke_tarball:
        smoke_tarball(Path(args.smoke_tarball))
        return 0

    for req_arg in ("build_dir", "out_dir", "version", "arch", "archive_name"):
        if not getattr(args, req_arg):
            ap.error(f"--{req_arg.replace('_', '-')} is required unless --smoke-tarball is set")

    with tempfile.TemporaryDirectory(prefix="transcribe-stage-") as tmp:
        stage_dir = Path(tmp)
        staged_regulars, staged_symlinks = _stage_libraries(Path(args.build_dir), stage_dir)
        smoke_test(stage_dir)
        package_bundle(
            stage_dir,
            staged_regulars,
            staged_symlinks,
            Path(args.out_dir),
            args.version,
            args.arch,
            args.archive_name,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
