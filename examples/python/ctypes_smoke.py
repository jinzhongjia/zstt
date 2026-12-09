#!/usr/bin/env python3
"""zstt C ABI 的 Python ctypes 消费者示例（无需编译绑定）。

用法: python3 examples/python/ctypes_smoke.py [zig-out/lib 路径]
"""
import ctypes
import os
import sys

lib_dir = sys.argv[1] if len(sys.argv) > 1 else "zig-out/lib"
candidates = ["libzstt.dylib", "libzstt.so", "zstt.dll"]
path = None
for name in candidates:
    p = os.path.join(lib_dir, name)
    if os.path.exists(p):
        path = p
        break
if path is None:
    raise SystemExit(f"library not found in {lib_dir}; run `zig build` first")

lib = ctypes.CDLL(path)
lib.zstt_version.restype = ctypes.c_char_p
lib.zstt_engine_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
lib.zstt_engine_create.restype = ctypes.c_int32
lib.zstt_engine_create_from_memory.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_void_p),
]
lib.zstt_engine_create_from_memory.restype = ctypes.c_int32
lib.zstt_engine_destroy.argtypes = [ctypes.c_void_p]
lib.zstt_transcribe_pcm.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
    ctypes.c_uint32, ctypes.POINTER(ctypes.c_char_p),
]
lib.zstt_transcribe_pcm.restype = ctypes.c_int32
lib.zstt_free_text.argtypes = [ctypes.c_char_p]
lib.zstt_alloc.argtypes = [ctypes.c_size_t]
lib.zstt_alloc.restype = ctypes.c_void_p
lib.zstt_free.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

print("version:", lib.zstt_version().decode())
eng = ctypes.c_void_p()
rc = lib.zstt_engine_create(b"/nonexistent/model", ctypes.byref(eng))
print("create(bad path) rc =", rc)
assert rc != 0

rc = lib.zstt_engine_create_from_memory(b"{}", 2, b"garbage-garbage-garbage", 23, b"{}", 2, ctypes.byref(eng))
print("create_from_memory(garbage) rc =", rc)
assert rc != 0

p = lib.zstt_alloc(64)
assert p
lib.zstt_free(p, 64)
lib.zstt_engine_destroy(None)
lib.zstt_free_text(None)
print("python ctypes smoke OK")
