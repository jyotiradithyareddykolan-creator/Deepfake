"""Read individual members of a remote zip archive through HTTP range requests (no full download)."""

from __future__ import annotations

import io
import time
import urllib.request

BLOCK = 1 << 20


class RangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP ``Range`` requests, with a small LRU block cache and retries."""

    def __init__(self, url: str, retries: int = 6) -> None:
        self.url = url
        self.retries = retries
        data, headers = self._get(0, 0)
        self.size = int(headers["content-range"].split("/")[1])
        self.pos = 0
        self.cache: dict[int, bytes] = {}

    def _get(self, start: int, end: int) -> tuple[bytes, dict[str, str]]:
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.read(), {k.lower(): v for k, v in r.headers.items()}
            except OSError:
                if attempt == self.retries - 1:
                    raise
                time.sleep(2 * (attempt + 1))
        raise RuntimeError("unreachable")

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            start = i * BLOCK
            self.cache[i] = self._get(start, min(start + BLOCK, self.size) - 1)[0]
            if len(self.cache) > 32:
                self.cache.pop(next(iter(self.cache)))
        return self.cache[i]

    def read(self, n: int | None = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        out = bytearray()
        while n > 0:
            block = self._block(self.pos // BLOCK)
            off = self.pos % BLOCK
            chunk = block[off: off + n]
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, buf) -> int:  # type: ignore[no-untyped-def]
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)
