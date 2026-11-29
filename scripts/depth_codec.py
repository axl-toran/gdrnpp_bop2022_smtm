"""Decode one recorded D405 depth frame (cam0_depth/NNNNNN.zst). Same as ffw_stream/scripts/stream_recorder.decode_depth."""
import ctypes, ctypes.util, numpy as np
_zstd = ctypes.CDLL(ctypes.util.find_library("zstd") or "libzstd.so.1")
_zstd.ZSTD_decompress.restype = ctypes.c_size_t
_zstd.ZSTD_decompress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
_zstd.ZSTD_isError.restype = ctypes.c_uint
_zstd.ZSTD_isError.argtypes = [ctypes.c_size_t]

def decode_depth(payload: bytes, width: int, height: int, codec: int) -> np.ndarray:
    """payload -> uint16 (height, width) in sensor units (x depth_scale_m from cam0_depth.csv = metres).
    codec 0 raw, 1 zstd, 2 zstd of zigzag row-delta hi/lo planes."""
    n = width * height * 2
    if codec == 0:
        return np.frombuffer(payload, np.uint16, width * height).reshape(height, width).copy()
    out = ctypes.create_string_buffer(n)
    r = _zstd.ZSTD_decompress(out, n, payload, len(payload))
    if _zstd.ZSTD_isError(r) or r != n:
        raise ValueError("zstd decompress failed")
    buf = np.frombuffer(out.raw, np.uint8)
    if codec == 1:
        return buf.view(np.uint16).reshape(height, width).copy()
    hi = buf[:width * height].astype(np.uint16); lo = buf[width * height:].astype(np.uint16)
    zz = ((hi << 8) | lo).reshape(height, width)
    d = (zz >> 1) ^ (np.uint16(0) - (zz & 1)).astype(np.uint16)
    return np.cumsum(d, axis=1, dtype=np.uint16)
