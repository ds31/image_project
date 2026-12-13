from collections.abc import AsyncIterator

from fastapi import HTTPException, Request
from python_multipart.multipart import MultipartParser, parse_options_header


class MultipartFile:
    """Streams the `file` part of a multipart/form-data request body.

    Nothing is buffered beyond the current network chunk, so the caller can
    enforce a size cap while the body is being received.
    """

    def __init__(self, request: Request):
        ctype, opts = parse_options_header(request.headers.get("content-type", ""))
        boundary = opts.get(b"boundary")
        if ctype != b"multipart/form-data" or not boundary:
            raise HTTPException(400, "multipart/form-data expected")
        self._stream = request.stream()
        self._chunks: list[bytes] = []
        self._headers: dict[bytes, bytes] = {}
        self._hname = b""
        self._hvalue = b""
        self._in_file = False
        self._done = False
        self.content_type = "application/octet-stream"
        self._parser = MultipartParser(
            boundary,
            {
                "on_part_begin": self._part_begin,
                "on_header_field": lambda d, s, e: self._hfield(d[s:e]),
                "on_header_value": lambda d, s, e: self._hval(d[s:e]),
                "on_header_end": self._header_end,
                "on_headers_finished": self._headers_finished,
                "on_part_data": self._part_data,
                "on_part_end": self._part_end,
            },
        )

    def _part_begin(self):
        self._headers = {}
        self._hname = self._hvalue = b""

    def _hfield(self, b):
        self._hname += b

    def _hval(self, b):
        self._hvalue += b

    def _header_end(self):
        self._headers[self._hname.lower()] = self._hvalue
        self._hname = self._hvalue = b""

    def _headers_finished(self):
        _, opts = parse_options_header(self._headers.get(b"content-disposition", b""))
        if opts.get(b"name") == b"file" and not self._done:
            self._in_file = True
            ct = self._headers.get(b"content-type")
            if ct:
                self.content_type = ct.decode("latin-1")

    def _part_data(self, data, start, end):
        if self._in_file:
            self._chunks.append(bytes(data[start:end]))

    def _part_end(self):
        if self._in_file:
            self._in_file = False
            self._done = True

    async def _feed(self) -> bool:
        """Read one network chunk into the parser; False when the body ended."""
        try:
            chunk = await self._stream.__anext__()
        except StopAsyncIteration:
            self._parser.finalize()
            return False
        except Exception:  # noqa: BLE001  (client disconnect etc.)
            raise HTTPException(400, "bad request body")
        try:
            self._parser.write(chunk)
        except Exception:  # noqa: BLE001
            raise HTTPException(400, "malformed multipart body")
        return True

    async def start(self) -> None:
        """Read until the file part's headers are parsed (sets content_type)."""
        while not self._in_file and not self._done:
            if not await self._feed():
                raise HTTPException(400, "no file part")

    async def data(self) -> AsyncIterator[bytes]:
        while True:
            while self._chunks:
                yield self._chunks.pop(0)
            if self._done or not await self._feed():
                break
        while self._chunks:
            yield self._chunks.pop(0)
