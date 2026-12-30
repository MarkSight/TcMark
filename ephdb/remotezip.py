"""Read-only access to a remote zip: the central directory and single members are read with HTTP Range requests, without downloading the whole archive.

Purpose: a Materials Cloud `.aiida` archive is a zip file (db.sqlite3 plus files under repo/ named by hash), and the λ and α²F of the
Bercx dataset are found only inside it; the archive is 8-15 GB while the result files needed amount to a few tens of MB.
`fetch(start, end)` (both ends inclusive) is the only interface coupled to the network; tests can replace it with an in-memory one.
Pre-signed URLs expire: a failed read resolves the URL again and retries.
"""

from __future__ import annotations

import io
import struct
import threading
import time
import urllib.request
import zipfile
import zlib
from collections.abc import Callable

Fetch = Callable[[int, int], bytes]  # closed interval [start, end], returns bytes


class HttpRange:
    """HTTP Range reader; url may be a download link that answers 302 to a pre-signed address."""

    def __init__(self, url: str, *, retries: int = 6, timeout: float = 120.0, user_agent: str = "ephdb/0.1"):
        self.url0 = url
        self.retries = retries
        self.timeout = timeout
        self.ua = user_agent
        self._lock = threading.Lock()
        self.url, self.size = self._resolve()

    def _req(self, url: str, start: int, end: int) -> urllib.request.Request:
        return urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}", "User-Agent": self.ua})

    def _resolve(self) -> tuple[str, int]:
        r = urllib.request.urlopen(self._req(self.url0, 0, 0), timeout=self.timeout)
        cr = r.headers.get("Content-Range")
        if not cr:
            raise RuntimeError("server does not support Range: " + self.url0)
        return r.geturl(), int(cr.split("/")[1])

    def __call__(self, start: int, end: int) -> bytes:
        end = min(end, self.size - 1)
        last: Exception | None = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(self._req(self.url, start, end), timeout=self.timeout) as r:
                    data = r.read()
                if len(data) != end - start + 1:
                    raise OSError(f"read {len(data)} bytes, expected {end - start + 1}")
                return data
            except Exception as e:  # noqa: BLE001 - retry uniformly at the network layer
                last = e
                time.sleep(min(30.0, 1.5 * (attempt + 1)))
                with self._lock:
                    try:
                        self.url, _ = self._resolve()
                    except Exception as e2:  # noqa: BLE001
                        last = e2
        raise RuntimeError(f"Range read failed {start}-{end}: {last}")


class _RangeFile(io.RawIOBase):
    """Read-only file object that lets zipfile read the central directory."""

    def __init__(self, fetch: Fetch, size: int):
        self._fetch, self.size, self.pos = fetch, size, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        out = bytearray()
        while n > 0:
            c = min(n, 64 << 20)
            d = self._fetch(self.pos, self.pos + c - 1)
            out += d
            self.pos += len(d)
            n -= len(d)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


class RemoteZip:
    """Remote zip: only the central directory is read on construction; `read(name)` fetches one member with one Range request."""

    def __init__(self, fetch: Fetch, size: int):
        self._fetch = fetch
        self.size = size
        zf = zipfile.ZipFile(_RangeFile(fetch, size))
        self.index: dict[str, zipfile.ZipInfo] = {i.filename: i for i in zf.infolist()}

    def names(self):
        return self.index.keys()

    def read(self, name: str) -> bytes:
        info = self.index[name]
        slack = 30 + len(info.filename.encode()) + 2048
        start = info.header_offset
        blob = self._fetch(start, start + info.compress_size + slack - 1)
        sig, _, _, _, _, _, _, _, _, n_len, x_len = struct.unpack("<IHHHHHIIIHH", blob[:30])
        if sig != 0x04034B50:
            raise ValueError(f"bad local header signature: {name}")
        off = 30 + n_len + x_len
        if off + info.compress_size > len(blob):  # extra field larger than the reserved slack
            blob = self._fetch(start, start + off + info.compress_size - 1)
        raw = blob[off : off + info.compress_size]
        if info.compress_type == zipfile.ZIP_STORED:
            return raw
        if info.compress_type == zipfile.ZIP_DEFLATED:
            return zlib.decompress(raw, -15)
        raise NotImplementedError(f"compression method {info.compress_type}: {name}")


def open_http(url: str) -> RemoteZip:
    h = HttpRange(url)
    return RemoteZip(h, h.size)
