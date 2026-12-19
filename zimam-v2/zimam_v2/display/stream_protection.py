"""Protect saved RTSP URLs with Windows DPAPI for the current logon."""
import base64
import ctypes as ct
import sys
from ctypes import wintypes as wt


class _Blob(ct.Structure):
    _fields_ = [("length", wt.DWORD), ("data", ct.c_void_p)]


def _dpapi(payload, *, decrypt):
    if sys.platform != "win32":
        raise OSError("Windows user protection unavailable")
    crypt = ct.WinDLL("crypt32", use_last_error=True)
    release = ct.WinDLL("kernel32").LocalFree
    release.argtypes, release.restype = [ct.c_void_p], ct.c_void_p
    call = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    call.argtypes = [ct.POINTER(_Blob), ct.c_void_p, ct.POINTER(_Blob), ct.c_void_p,
                     ct.c_void_p, wt.DWORD, ct.POINTER(_Blob)]
    call.restype = wt.BOOL
    buf = ct.create_string_buffer(payload)
    purpose = ct.create_string_buffer(b"ZIMAM fleet RTSP v1")
    src = _Blob(len(payload), ct.addressof(buf))
    entropy = _Blob(len(purpose), ct.addressof(purpose))
    dst = _Blob()
    try:
        # CRYPTPROTECT_UI_FORBIDDEN. Never use CRYPTPROTECT_LOCAL_MACHINE.
        if not call(ct.byref(src), None, ct.byref(entropy), None, None, 1, ct.byref(dst)):
            raise OSError("Could not access protected fleet settings")
        return ct.string_at(dst.data, dst.length)
    finally:
        ct.memset(buf, 0, len(buf))
        if dst.data:
            ct.memset(dst.data, 0, dst.length)
            release(dst.data)


def seal(url):
    return base64.b64encode(_dpapi(url.encode("utf-8"), decrypt=False)).decode("ascii")


def unseal(data):
    if not isinstance(data, str) or not 1 <= len(data) <= 16384:
        raise ValueError("Invalid protected stream")
    try:
        return _dpapi(base64.b64decode(data, validate=True), decrypt=True).decode("utf-8")
    except (ValueError, UnicodeError, OSError):
        raise ValueError("Invalid protected stream") from None
