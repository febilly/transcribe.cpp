#!/usr/bin/env python3
"""End-to-end Linux verification of published fork runtime + real Cohere Transcribe 2.0 GGUF.

Exercises:
  1. Downloading and flat-extracting the exact published Hugging Face tarball
     (mirroring realtime_subtitle/local_inference/model_manager.py).
  2. Verifying ctypes ABI struct sizes/alignments matching cohere_asr_worker.py.
  3. Loading the real 1.66 GB Cohere Transcribe 2.0 Q5_K_M GGUF and running:
     - Pass 1 (prefix partial, no draft) -> verifies real transcript & generated tokens.
     - Pass 2 (extended clip with draft_bias + speculative prefill + repetition_guard)
       -> verifies real transcript & non-zero draft_stats (drafted/accepted/passes).
  4. Optional Vulkan backend test (e.g. Mesa lavapipe via GGML_VK_VISIBLE_DEVICES=0).
"""
from __future__ import annotations

import argparse
import array
import ctypes
import hashlib
import json
import os
import shutil
import tarfile
import time
import wave
from pathlib import Path

TRANSCRIBE_OK = 0
TRANSCRIBE_ERR_OUTPUT_TRUNCATED = 18
TRANSCRIBE_ERR_OUTPUT_REPETITION = 19

TRANSCRIBE_BACKEND_CPU = 1
TRANSCRIBE_BACKEND_VULKAN = 3

TRANSCRIBE_TASK_TRANSCRIBE = 0
TRANSCRIBE_TIMESTAMPS_NONE = 0
TRANSCRIBE_PNC_MODE_ON = 2
TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM = 1

_ABI_MODEL_LOAD_PARAMS = 0
_ABI_SESSION_PARAMS = 1
_ABI_RUN_PARAMS = 2
_ABI_TIMINGS = 5
_ABI_DEVICE_INFO = 13


class TranscribeDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("name", ctypes.c_char_p),
        ("description", ctypes.c_char_p),
        ("kind", ctypes.c_char_p),
        ("device_id", ctypes.c_char_p),
        ("memory_total", ctypes.c_uint64),
        ("memory_free", ctypes.c_uint64),
        ("device_type", ctypes.c_int),
        ("device_uuid", ctypes.c_char_p),
    ]


class TranscribeModelLoadParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("backend", ctypes.c_int),
        ("device", ctypes.c_void_p),
        ("no_mmap", ctypes.c_bool),
        ("metadata_only", ctypes.c_bool),
    ]


class TranscribeSessionParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("n_threads", ctypes.c_int),
        ("kv_type", ctypes.c_int),
        ("n_ctx", ctypes.c_int32),
    ]


class TranscribeRunParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("task", ctypes.c_int),
        ("timestamps", ctypes.c_int),
        ("pnc", ctypes.c_int),
        ("itn", ctypes.c_int),
        ("diarize", ctypes.c_int),
        ("language", ctypes.c_char_p),
        ("target_language", ctypes.c_char_p),
        ("keep_special_tags", ctypes.c_bool),
        ("family", ctypes.c_void_p),
        ("spec_k_drafts", ctypes.c_int32),
        ("vocabulary", ctypes.POINTER(ctypes.c_char_p)),
        ("n_vocabulary", ctypes.c_int32),
        ("prompt", ctypes.c_char_p),
        ("prefix", ctypes.c_char_p),
        ("transcript_style", ctypes.c_int),
    ]


class TranscribeTimings(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint64),
        ("load_ms", ctypes.c_float),
        ("mel_ms", ctypes.c_float),
        ("encode_ms", ctypes.c_float),
        ("decode_ms", ctypes.c_float),
    ]


_ABI_CHECKS = (
    ("transcribe_device_info", TranscribeDeviceInfo, _ABI_DEVICE_INFO),
    ("transcribe_model_load_params", TranscribeModelLoadParams, _ABI_MODEL_LOAD_PARAMS),
    ("transcribe_session_params", TranscribeSessionParams, _ABI_SESSION_PARAMS),
    ("transcribe_run_params", TranscribeRunParams, _ABI_RUN_PARAMS),
    ("transcribe_timings", TranscribeTimings, _ABI_TIMINGS),
)


def extract_like_model_manager(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as archive:
        for member in archive.getmembers():
            name = os.path.basename(member.name)
            if not name or "/" in name or "\\" in name:
                continue
            if not (".so" in name or name == "contract.json"):
                continue
            target = destination / name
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
                if target.is_symlink():
                    target.unlink(missing_ok=True)
                with source, open(target, "wb") as out_handle:
                    shutil.copyfileobj(source, out_handle)
                if ".so" in name:
                    os.chmod(target, 0o755)


def load_wav_f32(path: Path, max_seconds: float | None = None) -> tuple[ctypes.Array, int]:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1, f"Expected mono wav, got {w.getnchannels()}"
        assert w.getsampwidth() == 2, f"Expected 16-bit wav, got {w.getsampwidth()}"
        sr = w.getframerate()
        assert sr == 16000, f"Expected 16kHz wav, got {sr}"
        n_frames = w.getnframes()
        if max_seconds is not None:
            n_frames = min(n_frames, int(round(max_seconds * sr)))
        raw = w.readframes(n_frames)
    pcm16 = array.array("h")
    pcm16.frombytes(raw)
    buf = (ctypes.c_float * len(pcm16))(*(s / 32768.0 for s in pcm16))
    return buf, len(pcm16)


def bind_lib(lib_dir: Path) -> ctypes.CDLL:
    lib_path = lib_dir / "libtranscribe.so"
    lib = ctypes.CDLL(str(lib_path))
    vp = ctypes.c_void_p

    def bind(sym, args, res):
        fn = getattr(lib, sym)
        fn.argtypes = args
        fn.restype = res
        return fn

    bind("transcribe_version", [], ctypes.c_char_p)
    bind("transcribe_status_string", [ctypes.c_int], ctypes.c_char_p)
    bind("transcribe_abi_struct_size", [ctypes.c_int], ctypes.c_size_t)
    bind("transcribe_abi_struct_align", [ctypes.c_int], ctypes.c_size_t)
    bind("transcribe_init_backends", [ctypes.c_char_p], ctypes.c_int)
    bind("transcribe_device_count", [], ctypes.c_int)
    bind("transcribe_device_get", [ctypes.c_int], vp)
    bind("transcribe_device_info_init", [ctypes.POINTER(TranscribeDeviceInfo)], None)
    bind("transcribe_device_get_info", [vp, ctypes.POINTER(TranscribeDeviceInfo)], ctypes.c_int)
    bind("transcribe_model_load_params_init", [ctypes.POINTER(TranscribeModelLoadParams)], None)
    bind(
        "transcribe_model_load_file",
        [ctypes.c_char_p, ctypes.POINTER(TranscribeModelLoadParams), ctypes.POINTER(vp)],
        ctypes.c_int,
    )
    bind("transcribe_model_free", [vp], None)
    bind("transcribe_session_params_init", [ctypes.POINTER(TranscribeSessionParams)], None)
    bind(
        "transcribe_session_init",
        [vp, ctypes.POINTER(TranscribeSessionParams), ctypes.POINTER(vp)],
        ctypes.c_int,
    )
    bind("transcribe_session_free", [vp], None)
    bind("transcribe_run_params_init", [ctypes.POINTER(TranscribeRunParams)], None)
    bind(
        "transcribe_run",
        [vp, ctypes.POINTER(ctypes.c_float), ctypes.c_int, ctypes.POINTER(TranscribeRunParams)],
        ctypes.c_int,
    )
    bind("transcribe_full_text", [vp], ctypes.c_char_p)
    bind("transcribe_timings_init", [ctypes.POINTER(TranscribeTimings)], None)
    bind("transcribe_get_timings", [vp, ctypes.POINTER(TranscribeTimings)], ctypes.c_int)
    bind(
        "transcribe_session_set_draft_bias",
        [vp, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_int],
        ctypes.c_int,
    )
    bind(
        "transcribe_session_get_last_generated_tokens",
        [vp, ctypes.POINTER(ctypes.c_int32), ctypes.c_int],
        ctypes.c_int,
    )
    bind(
        "transcribe_session_get_draft_stats",
        [
            vp,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ],
        None,
    )

    for name, cls, abi_id in _ABI_CHECKS:
        nsz = int(lib.transcribe_abi_struct_size(abi_id))
        nal = int(lib.transcribe_abi_struct_align(abi_id))
        assert nsz == ctypes.sizeof(cls) and nal == ctypes.alignment(cls), (
            f"ABI mismatch for {name}: py=({ctypes.sizeof(cls)},{ctypes.alignment(cls)}) != native=({nsz},{nal})"
        )
    print(f"ABI checks PASSED (version={lib.transcribe_version().decode()})")

    rc = lib.transcribe_init_backends(os.fsencode(lib_dir))
    assert rc == TRANSCRIBE_OK, f"transcribe_init_backends failed: {rc}"
    return lib


def run_pass(lib, session, audio_buf, n_samples, *, lang: bytes, draft_tokens: list[int], draft_bias: float, bias_tail: int):
    if draft_tokens:
        arr = (ctypes.c_int32 * len(draft_tokens))(*draft_tokens)
        ptr = ctypes.cast(arr, ctypes.POINTER(ctypes.c_int32))
    else:
        arr = None
        ptr = None
    rc = lib.transcribe_session_set_draft_bias(
        session, ptr, len(draft_tokens), ctypes.c_float(draft_bias), bias_tail, 1
    )
    assert rc == TRANSCRIBE_OK, f"set_draft_bias failed: {rc}"

    params = TranscribeRunParams()
    lib.transcribe_run_params_init(ctypes.byref(params))
    params.task = TRANSCRIBE_TASK_TRANSCRIBE
    params.timestamps = TRANSCRIBE_TIMESTAMPS_NONE
    params.pnc = TRANSCRIBE_PNC_MODE_ON
    params.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_VERBATIM
    params.language = lang

    t0 = time.monotonic()
    rc = lib.transcribe_run(session, audio_buf, n_samples, ctypes.byref(params))
    wall_ms = (time.monotonic() - t0) * 1000.0
    assert rc == TRANSCRIBE_OK, f"transcribe_run failed: {rc} ({lib.transcribe_status_string(rc)})"

    text = (lib.transcribe_full_text(session) or b"").decode("utf-8", "replace").strip()
    n_gen = int(lib.transcribe_session_get_last_generated_tokens(session, None, 0))
    tokens: list[int] = []
    if n_gen > 0:
        tbuf = (ctypes.c_int32 * n_gen)()
        copied = int(lib.transcribe_session_get_last_generated_tokens(session, tbuf, n_gen))
        tokens = [int(tbuf[i]) for i in range(min(copied, n_gen))]

    c_d, c_a, c_b, c_p = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
    lib.transcribe_session_get_draft_stats(
        session, ctypes.byref(c_d), ctypes.byref(c_a), ctypes.byref(c_b), ctypes.byref(c_p)
    )
    timings = TranscribeTimings()
    lib.transcribe_timings_init(ctypes.byref(timings))
    lib.transcribe_get_timings(session, ctypes.byref(timings))
    stats = {"drafted": c_d.value, "accepted": c_a.value, "biased": c_b.value, "passes": c_p.value}
    return text, tokens, stats, timings, wall_ms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime-tar", required=True)
    ap.add_argument("--runtime-sha256", required=True)
    ap.add_argument("--runtime-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--backend", choices=("cpu", "vulkan"), required=True)
    ap.add_argument("--prefix-sec", type=float, default=4.5)
    ap.add_argument("--full-sec", type=float, default=None)
    args = ap.parse_args()

    tar_path = Path(args.runtime_tar)
    actual_sha = hashlib.sha256(tar_path.read_bytes()).hexdigest()
    assert actual_sha == args.runtime_sha256, f"Runtime SHA256 mismatch: {actual_sha} != {args.runtime_sha256}"

    rt_dir = Path(args.runtime_dir).resolve()
    extract_like_model_manager(tar_path, rt_dir)
    contract = json.loads((rt_dir / "contract.json").read_text(encoding="utf-8"))
    print("contract.json:", contract)

    lib = bind_lib(rt_dir)

    count = int(lib.transcribe_device_count())
    vulkan_handle = None
    print(f"Discovered {count} device(s):")
    for i in range(count):
        h = lib.transcribe_device_get(i)
        info = TranscribeDeviceInfo()
        lib.transcribe_device_info_init(ctypes.byref(info))
        if lib.transcribe_device_get_info(h, ctypes.byref(info)) == TRANSCRIBE_OK:
            kind = (info.kind or b"").decode("utf-8", "replace")
            name = (info.name or b"").decode("utf-8", "replace")
            desc = (info.description or b"").decode("utf-8", "replace")
            print(f"  [{i}] kind={kind} name={name} desc={desc} type={info.device_type}")
            if kind.lower() == "vulkan" and vulkan_handle is None:
                vulkan_handle = h

    load_params = TranscribeModelLoadParams()
    lib.transcribe_model_load_params_init(ctypes.byref(load_params))
    if args.backend == "vulkan":
        assert vulkan_handle is not None, "Expected a Vulkan device (lavapipe) but none discovered"
        load_params.backend = TRANSCRIBE_BACKEND_VULKAN
        load_params.device = vulkan_handle
    else:
        load_params.backend = TRANSCRIBE_BACKEND_CPU
        load_params.device = None

    model_ptr = ctypes.c_void_p(0)
    t_load = time.monotonic()
    rc = lib.transcribe_model_load_file(
        os.fsencode(Path(args.model).resolve()),
        ctypes.byref(load_params),
        ctypes.byref(model_ptr),
    )
    assert rc == TRANSCRIBE_OK and model_ptr.value, f"model load failed: {rc}"
    print(f"[{args.backend}] Loaded Cohere Transcribe 2.0 GGUF in {(time.monotonic() - t_load) * 1000:.0f} ms")

    sess_params = TranscribeSessionParams()
    lib.transcribe_session_params_init(ctypes.byref(sess_params))
    session_ptr = ctypes.c_void_p(0)
    rc = lib.transcribe_session_init(model_ptr, ctypes.byref(sess_params), ctypes.byref(session_ptr))
    assert rc == TRANSCRIBE_OK and session_ptr.value, f"session init failed: {rc}"

    try:
        audio_path = Path(args.audio)
        p1_buf, p1_n = load_wav_f32(audio_path, max_seconds=args.prefix_sec)
        p1_text, p1_toks, p1_stats, p1_timings, p1_wall = run_pass(
            lib, session_ptr, p1_buf, p1_n, lang=b"en", draft_tokens=[], draft_bias=0.0, bias_tail=0
        )
        print(
            f"[{args.backend}] Pass 1 ({args.prefix_sec:.1f}s): text={p1_text!r} "
            f"tokens={len(p1_toks)} stats={p1_stats} "
            f"enc={p1_timings.encode_ms:.0f}ms dec={p1_timings.decode_ms:.0f}ms wall={p1_wall:.0f}ms"
        )
        assert p1_text, "Pass 1 produced empty transcript"
        assert len(p1_toks) >= 3, f"Expected >= 3 generated tokens in Pass 1, got {len(p1_toks)}"

        p2_buf, p2_n = load_wav_f32(audio_path, max_seconds=args.full_sec)
        p2_text, p2_toks, p2_stats, p2_timings, p2_wall = run_pass(
            lib, session_ptr, p2_buf, p2_n, lang=b"en", draft_tokens=p1_toks, draft_bias=1.0, bias_tail=6
        )
        print(
            f"[{args.backend}] Pass 2 (draft-bias): text={p2_text!r} "
            f"tokens={len(p2_toks)} stats={p2_stats} "
            f"enc={p2_timings.encode_ms:.0f}ms dec={p2_timings.decode_ms:.0f}ms wall={p2_wall:.0f}ms"
        )
        lowered = p2_text.lower()
        assert "fellow americans" in lowered or "ask not" in lowered, (
            f"Unexpected transcript: {p2_text!r}"
        )
        if args.full_sec is None:
            assert "country" in lowered, f"Full clip missing 'country': {p2_text!r}"
        assert p2_stats["drafted"] > 0, f"Expected drafted > 0, got {p2_stats}"
        assert p2_stats["accepted"] > 0, f"Expected accepted > 0, got {p2_stats}"
        assert p2_stats["passes"] > 0, f"Expected passes > 0, got {p2_stats}"
        print(f"[{args.backend}] E2E Cohere Transcribe 2.0 + draft_bias PASSED!")
    finally:
        lib.transcribe_session_free(session_ptr)
        lib.transcribe_model_free(model_ptr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
