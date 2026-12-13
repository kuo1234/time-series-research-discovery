"""Extract only the DAYPSCI v1 event CSV files using HTTP Ranges and CRC checks."""

import concurrent.futures as cf
import io
import struct
import urllib.request
import zipfile
import zlib
from pathlib import Path

URL = "https://ss3.scayle.es/riubu-1/GICAP/2026_Martin_DAYPSCI_v1.zip"
BACK = (
    "https://riubu.ubu.es/server/api/core/bitstreams/6b9a0f7a-d84d-4f4e-99ab-31f630dbb23a/content"
)


def get(b):
    for url in [URL, BACK] * 2:
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"Range": "bytes=" + b}), timeout=45
            ) as response:
                assert response.status == 206 and response.headers["Content-Range"].startswith(
                    "bytes "
                )
                start = int(response.headers["Content-Range"].split()[1].split("-")[0])
                if b[0] != "-":
                    assert start == int(b.split("-")[0])
                return start, response.read()
        except (OSError, ValueError, AssertionError) as e:
            last = e
    raise last


def main():
    dest = Path("raw/day")
    dest.mkdir(exist_ok=True, parents=True)
    offset, tail = get("-130000")
    z = zipfile.ZipFile(io.BytesIO(tail))
    items = [m for m in z.infolist() if m.filename.endswith(".csv")]
    assert len(items) == 11

    def extract(m):
        path = dest / Path(m.filename).name
        if path.exists() and zlib.crc32(path.read_bytes()) == m.CRC:
            return
        start = offset + m.header_offset
        _, block = get(f"{start}-{start + m.compress_size + 511}")
        assert block[:4] == b"PK\x03\x04" and m.compress_type == 0
        n, a = struct.unpack_from("<HH", block, 26)
        assert block[30 : 30 + n].decode() == m.filename
        raw = block[30 + n + a : 30 + n + a + m.file_size]
        assert zlib.crc32(raw) == m.CRC
        path.write_bytes(raw)
        print(path, flush=True)

    with cf.ThreadPoolExecutor(4) as pool:
        list(pool.map(extract, items))


if __name__ == "__main__":
    main()
