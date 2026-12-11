import io
import struct
import zipfile
from pathlib import Path

import httpx
import pytest

from agentnet import (
    fetch_entry,
    inflate_entry,
    parse_central_directory,
    png_size,
    segment_url,
)


def build_archive(files: dict[str, bytes]) -> bytes:
    """Build an in-memory zip archive from named byte contents.

    Args:
        files: Mapping of archive member names to their content.

    Returns:
        Bytes of the zip archive.
    """
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def central_directory(archive: bytes) -> bytes:
    """Extract the central directory bytes from a zip archive.

    Args:
        archive: Bytes of a zip archive.

    Returns:
        Bytes of the central directory.
    """
    end = archive.rfind(b"PK\x05\x06")
    size, offset = struct.unpack("<II", archive[end + 12 : end + 20])
    return archive[offset : offset + size]


FILES = {"a.png": b"alpha" * 500, "b.png": bytes(range(256)) * 20}


def test_parse_central_directory_matches_zipfile() -> None:
    """Check that the parsed index agrees with the zipfile module."""
    archive = build_archive(FILES)
    index = parse_central_directory(central_directory(archive))
    with zipfile.ZipFile(io.BytesIO(archive)) as reference:
        infos = {info.filename: info for info in reference.infolist()}
    assert index.height == len(FILES)
    for row in index.iter_rows(named=True):
        info = infos[row["name"]]
        assert row["crc32"] == info.CRC
        assert row["compressed_bytes"] == info.compress_size
        assert row["uncompressed_bytes"] == info.file_size
        assert row["offset"] == info.header_offset


def test_inflate_entry_roundtrip_and_crc_check() -> None:
    """Check that entries inflate to their original content and reject a wrong CRC32."""
    archive = build_archive(FILES)
    index = parse_central_directory(central_directory(archive))
    for row in index.iter_rows(named=True):
        chunk = archive[row["offset"] :]
        assert inflate_entry(chunk, row["compressed_bytes"], row["crc32"]) == FILES[row["name"]]
        with pytest.raises(ValueError):
            inflate_entry(chunk, row["compressed_bytes"], row["crc32"] ^ 1)


def segment_client(segments: dict[str, bytes]) -> httpx.Client:
    """Build a client that serves byte ranges of in-memory segments by URL path."""

    def serve_range(request: httpx.Request) -> httpx.Response:
        first, last = request.headers["Range"].removeprefix("bytes=").split("-")
        return httpx.Response(206, content=segments[request.url.path][int(first) : int(last) + 1])

    return httpx.Client(transport=httpx.MockTransport(serve_range))


@pytest.mark.parametrize("bytes_in_first_segment", [10, 28, 40, 60])
def test_fetch_entry_continues_in_the_next_segment(bytes_in_first_segment: int) -> None:
    """Check entries split inside the local header, the name or the payload."""
    archive = build_archive(FILES)
    for row in parse_central_directory(central_directory(archive)).iter_rows(named=True):
        boundary = row["offset"] + bytes_in_first_segment
        client = segment_client({"/z01": archive[:boundary], "/zip": archive[boundary:]})
        data = fetch_entry(
            client,
            "http://host/z01",
            "http://host/zip",
            row["offset"],
            row["compressed_bytes"],
            row["crc32"],
        )
        assert data == FILES[row["name"]]


def test_fetch_entry_reads_the_final_segment_without_a_successor() -> None:
    """Check that an entry near the end of the final segment needs no next segment."""
    archive = build_archive(FILES)
    client = segment_client({"/zip": archive})
    for row in parse_central_directory(central_directory(archive)).iter_rows(named=True):
        arguments = (row["offset"], row["compressed_bytes"], row["crc32"])
        data = fetch_entry(client, "http://host/zip", None, *arguments)
        assert data == FILES[row["name"]]


def test_segment_url_uses_zip_for_last_disk() -> None:
    """Check that segment URLs use the .zNN names and the final .zip name."""
    assert segment_url("abc", 0, 13).endswith("/ubuntu_images/images.z01")
    assert segment_url("abc", 12, 13).endswith("/ubuntu_images/images.z13")
    assert segment_url("abc", 13, 13).endswith("/ubuntu_images/images.zip")


def test_png_size_reads_ihdr(tmp_path: Path) -> None:
    """Check that the dimensions are read from the IHDR chunk."""
    ihdr = struct.pack(">II", 1920, 1080) + b"\x08\x02\x00\x00\x00"
    png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + ihdr
    path = tmp_path / "shot.png"
    path.write_bytes(png)
    assert png_size(path) == (1920, 1080)
