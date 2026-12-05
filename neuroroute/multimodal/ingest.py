"""Safe ingestion of user uploads.

Everything an upload can do to the machine is bounded BEFORE any model sees it:

* the type of a file comes from its CONTENT (magic bytes), never from its extension;
* archives (zip, tar, gzip, tar.gz) are extracted by streaming with a running byte counter, so a header that lies
  about the size changes nothing. The total is capped absolutely and relative to the upload (compression ratio);
* member names are never used as filesystem paths (files are written as ``f<N>_<sanitised name>``), and members that
  are symlinks, devices, encrypted or have absolute / ``..`` paths are refused;
* archives nested more than ``max_depth`` deep, or with too many members, are refused (the "42.zip" shape);
* Office files (docx/xlsx/pptx are zips) are bomb-checked by streaming but never extracted;
* images are rejected from their header dimensions alone, without decoding (decompression-bomb PNG/JPEG/WebP);
* audio/video duration is probed with a timeout before anything decodes the stream.

A hostile item is rejected with a reason; it never raises out of ``ingest`` and never leaves partial files behind.
"""

from __future__ import annotations

import codecs
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import stat
import struct
import subprocess
import tarfile
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any, Callable

MB = 1 << 20
_CHUNK = 64 * 1024


@dataclass(frozen=True)
class Limits:
    max_files: int = 20                 # files accepted per request, after extraction
    max_file_bytes: int = 200 * MB      # any single file, uploaded or extracted
    max_upload_bytes: int = 500 * MB    # all uploaded items together, as sent
    max_expanded_bytes: int = 1024 * MB  # everything written by extraction, per uploaded item
    max_ratio: float = 100.0            # expanded bytes / uploaded archive bytes (floor: 1 MB)
    max_depth: int = 3                  # archive layers that may be opened (tar.gz is two)
    max_members: int = 200              # entries per archive
    max_pixels: int = 50_000_000
    max_media_seconds: float = 1800.0
    probe_timeout: float = 10.0


class Reject(Exception):
    """This one item is refused; the rest of the request carries on."""


class Bomb(Exception):
    """A resource limit was hit while extracting; the whole upload item is discarded."""


@dataclass
class IngestedFile:
    id: str
    name: str                   # sanitised display name
    path: Path
    kind: str                   # image | audio | video | document | text
    mime: str
    size: int
    sha256: str
    source: str                 # the upload it came from, e.g. "photos.zip!cat.png"
    meta: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


@dataclass
class Rejection:
    name: str
    reason: str


@dataclass
class IngestResult:
    files: list[IngestedFile] = field(default_factory=list)
    rejected: list[Rejection] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def by_kind(self, kind: str) -> list[IngestedFile]:
        return [f for f in self.files if f.kind == kind]

    def to_attachments(self) -> list[dict[str, Any]]:
        """In the shape the router's gate already understands (it reads the 'mime' key)."""
        return [{"mime": f.mime, "name": f.name, "path": str(f.path), "kind": f.kind, "id": f.id} for f in self.files]

    def summary(self) -> str:
        kinds = {}
        for f in self.files:
            kinds[f.kind] = kinds.get(f.kind, 0) + 1
        got = ", ".join(f"{n} {k}" for k, n in sorted(kinds.items())) or "no files"
        return f"accepted {got}; rejected {len(self.rejected)}"


# ---- content sniffing ---------------------------------------------------------------------------------------------

_MIME = {"png": "image/png", "jpeg": "image/jpeg", "gif": "image/gif", "webp": "image/webp", "bmp": "image/bmp",
         "wav": "audio/wav", "mp3": "audio/mpeg", "ogg": "audio/ogg", "flac": "audio/flac", "m4a": "audio/mp4",
         "mp4": "video/mp4", "mkv": "video/x-matroska", "avi": "video/x-msvideo", "pdf": "application/pdf",
         "text": "text/plain"}
_EXT_KIND = {"png": "image", "jpg": "image", "jpeg": "image", "gif": "image", "webp": "image", "bmp": "image",
             "wav": "audio", "mp3": "audio", "ogg": "audio", "flac": "audio", "m4a": "audio",
             "mp4": "video", "mov": "video", "mkv": "video", "webm": "video", "avi": "video",
             "pdf": "document", "docx": "document", "xlsx": "document", "pptx": "document", "odt": "document",
             "txt": "text", "md": "text", "csv": "text", "json": "text", "py": "text", "html": "text"}
_OOXML = {"word/": ("docx", "application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
          "xl/": ("xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
          "ppt/": ("pptx", "application/vnd.openxmlformats-officedocument.presentationml.presentation")}


def sniff(head: bytes) -> tuple[str | None, str]:
    """(kind, mime) from the first bytes; kind is None when the type is not supported."""
    h = head
    if h.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image", _MIME["png"]
    if h.startswith(b"\xff\xd8\xff"):
        return "image", _MIME["jpeg"]
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return "image", _MIME["gif"]
    if h[:4] == b"RIFF" and h[8:12] == b"WEBP":
        return "image", _MIME["webp"]
    if h[:2] == b"BM" and len(h) >= 18 and struct.unpack("<I", h[14:18])[0] in (12, 40, 52, 56, 108, 124):
        return "image", _MIME["bmp"]
    if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
        return "audio", _MIME["wav"]
    if h[:4] == b"RIFF" and h[8:12] == b"AVI ":
        return "video", _MIME["avi"]
    if h[:3] == b"ID3" or (len(h) > 1 and h[0] == 0xFF and h[1] in (0xFB, 0xF3, 0xF2)):
        return "audio", _MIME["mp3"]
    if h[:4] == b"OggS":
        return "audio", _MIME["ogg"]
    if h[:4] == b"fLaC":
        return "audio", _MIME["flac"]
    if h[4:8] == b"ftyp":
        return ("audio", _MIME["m4a"]) if h[8:12] in (b"M4A ", b"M4B ") else ("video", _MIME["mp4"])
    if h[:4] == b"\x1aE\xdf\xa3":
        return "video", _MIME["mkv"]
    if h[:5] == b"%PDF-":
        return "document", _MIME["pdf"]
    if h[:4] in (b"PK\x03\x04", b"PK\x05\x06") or h[:2] == b"\x1f\x8b" or h[257:262] == b"ustar":
        return "archive", "application/octet-stream"
    if h and b"\x00" not in h:
        try:
            codecs.getincrementaldecoder("utf-8")().decode(h, final=False)
            return "text", _MIME["text"]
        except UnicodeDecodeError:
            pass
    return None, ""


def safe_name(name: str, limit: int = 80) -> str:
    """A filename that is safe to create: no directories, no odd characters, never empty, never hidden."""
    base = unicodedata.normalize("NFKC", str(name)).replace("\\", "/").split("/")[-1]
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".") or "file"
    if len(base) > limit:
        stem, dot, ext = base.rpartition(".")
        ext = ext[:10]
        base = (stem[: limit - len(ext) - 1] + "." + ext) if dot and stem else base[:limit]
    return base


def unsafe_member_name(name: str) -> bool:
    n = name.replace("\\", "/")
    return (not n or "\x00" in n or n.startswith("/") or re.match(r"^[A-Za-z]:", n) is not None
            or ".." in PurePosixPath(n).parts)


# ---- image dimensions without decoding ------------------------------------------------------------------------------

_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def image_size(path: Path) -> tuple[int, int] | None:
    """Width and height read from the header only. None when it cannot be read."""
    try:
        with open(path, "rb") as f:
            h = f.read(64)
            if h.startswith(b"\x89PNG\r\n\x1a\n") and h[12:16] == b"IHDR":
                return struct.unpack(">II", h[16:24])
            if h[:6] in (b"GIF87a", b"GIF89a"):
                return struct.unpack("<HH", h[6:10])
            if h[:2] == b"BM":
                w, ht = struct.unpack("<ii", h[18:26])
                return abs(w), abs(ht)
            if h[:4] == b"RIFF" and h[8:12] == b"WEBP":
                kind = h[12:16]
                if kind == b"VP8X":
                    return 1 + int.from_bytes(h[24:27], "little"), 1 + int.from_bytes(h[27:30], "little")
                if kind == b"VP8L":
                    b0, b1, b2, b3 = h[21:25]
                    return 1 + (b0 | ((b1 & 0x3F) << 8)), 1 + ((b1 >> 6) | (b2 << 2) | ((b3 & 0xF) << 10))
                if kind == b"VP8 ":
                    w, ht = struct.unpack("<HH", h[26:30])
                    return w & 0x3FFF, ht & 0x3FFF
                return None
            if h[:3] == b"\xff\xd8\xff":
                f.seek(2)
                scanned = 0
                while scanned < MB:
                    b = f.read(1)
                    if not b:
                        return None
                    if b != b"\xff":
                        scanned += 1
                        continue
                    m = f.read(1)
                    while m == b"\xff":
                        m = f.read(1)
                    if not m:
                        return None
                    mk = m[0]
                    if mk in (0x00, 0x01) or 0xD0 <= mk <= 0xD9:
                        continue
                    seg = f.read(2)
                    if len(seg) < 2:
                        return None
                    ln = struct.unpack(">H", seg)[0]
                    if mk in _SOF:
                        d = f.read(5)
                        if len(d) < 5:
                            return None
                        ht, w = struct.unpack(">HH", d[1:5])
                        return w, ht
                    f.seek(ln - 2, os.SEEK_CUR)
                    scanned += ln
                return None
    except (OSError, struct.error):
        return None
    return None


# ---- media probe ------------------------------------------------------------------------------------------------------

@dataclass
class MediaInfo:
    duration: float
    has_video: bool
    has_audio: bool


def probe_media(path: Path, timeout: float = 10.0) -> MediaInfo | None:
    """ffprobe, with a timeout. None = unreadable or hostile. FileNotFoundError = ffprobe is not installed."""
    try:
        p = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                            "-of", "json", str(path)], capture_output=True, timeout=timeout, text=True)
    except subprocess.TimeoutExpired:
        return None
    if p.returncode != 0:
        return None
    try:
        data = json.loads(p.stdout or "{}")
        types = [s.get("codec_type") for s in data.get("streams", [])]
        return MediaInfo(float(data.get("format", {}).get("duration") or 0.0), "video" in types, "audio" in types)
    except (ValueError, TypeError):
        return None


# ---- the ingestor -------------------------------------------------------------------------------------------------------

class _Ingestor:
    def __init__(self, workdir: Path, limits: Limits, prober: Callable[..., MediaInfo | None]):
        self.work, self.lim, self.prober = Path(workdir), limits, prober
        self.tmpdir = self.work / ".tmp"
        self.res = IngestResult()
        self.files: list[IngestedFile] = self.res.files
        self.upload_total = 0
        self.expanded = 0
        self.cap = 0
        self.n_tmp = 0
        self._warned_probe = False

    # -- bookkeeping --
    def _tmp(self) -> Path:
        self.n_tmp += 1
        return self.tmpdir / f"t{self.n_tmp}"

    def _reject(self, name: str, reason: str) -> None:
        self.res.rejected.append(Rejection(name, reason))

    def _write_stream(self, reader, dest: Path, exc: type[Exception], what: str) -> int:
        """Copy with a running counter. The only trusted size is the number of bytes actually read."""
        n = 0
        with open(dest, "wb") as out:
            while True:
                chunk = reader.read(_CHUNK)
                if not chunk:
                    break
                n += len(chunk)
                if exc is Bomb:
                    self.expanded += len(chunk)
                    if self.expanded > self.cap:
                        raise Bomb("archive expands past the size/ratio limit")
                if n > self.lim.max_file_bytes:
                    raise exc(f"{what} larger than the {self.lim.max_file_bytes // MB} MB per-file limit")
                out.write(chunk)
        return n

    def _count_stream(self, reader) -> None:
        """Read a stream only to count it against the budget (Office zips are checked, not extracted)."""
        used = 0
        while True:
            chunk = reader.read(_CHUNK)
            if not chunk:
                break
            used += len(chunk)
            if self.expanded + used > self.cap:
                raise Bomb("document expands past the size/ratio limit")

    def _register(self, label: str, tmp: Path, kind: str, mime: str, parent: str, meta: dict, warns: list[str]) -> None:
        if len(self.files) >= self.lim.max_files:
            raise Reject(f"too many files (limit {self.lim.max_files})")
        fid = f"f{len(self.files) + 1}"
        base = label.split("!")[-1]
        final = self.work / f"{fid}_{safe_name(base)}"
        os.replace(tmp, final)
        h = hashlib.sha256()
        with open(final, "rb") as f:
            for chunk in iter(lambda: f.read(_CHUNK), b""):
                h.update(chunk)
        ext = base.rsplit(".", 1)[-1].lower() if "." in base else ""
        if ext in _EXT_KIND and _EXT_KIND[ext] != kind:
            warns.append(f"extension .{ext} does not match the content ({kind}); treated as {kind}")
        self.files.append(IngestedFile(fid, safe_name(base), final, kind, mime, final.stat().st_size, h.hexdigest(),
                                       label, meta, warns))

    # -- one candidate file (already on disk at `path`) --
    def _accept(self, label: str, path: Path, depth: int, parent: str) -> None:
        with open(path, "rb") as f:
            head = f.read(4096)
        kind, mime = sniff(head)
        if kind is None:
            raise Reject("unsupported or unrecognised file type")
        if kind == "archive":
            return self._archive(label, path, head, depth, parent)
        meta: dict[str, Any] = {}
        warns: list[str] = []
        if kind == "image":
            dims = image_size(path)
            if dims is None:
                raise Reject("unreadable image header")
            w, h = dims
            if w <= 0 or h <= 0 or w * h > self.lim.max_pixels:
                raise Reject(f"image dimensions {w}x{h} exceed the {self.lim.max_pixels:,}-pixel limit")
            meta = {"width": w, "height": h}
        elif kind in ("audio", "video"):
            try:
                info = self.prober(path, self.lim.probe_timeout)
            except FileNotFoundError:
                info = MediaInfo(0.0, kind == "video", kind == "audio")
                if not self._warned_probe:
                    self.res.warnings.append("ffprobe not found: media duration was not checked")
                    self._warned_probe = True
            if info is None:
                raise Reject("unreadable or unprobeable media")
            if info.duration > self.lim.max_media_seconds:
                raise Reject(f"media is {info.duration:.0f} s long (limit {self.lim.max_media_seconds:.0f} s)")
            if kind == "video" and not info.has_video:
                kind = "audio"
                mime = "audio/mp4" if mime.startswith("video/mp4") else mime.replace("video/", "audio/")
            meta = {"duration": info.duration, "has_video": info.has_video, "has_audio": info.has_audio}
        self._register(label, path, kind, mime, parent, meta, warns)

    def _member(self, label: str, tmp: Path, depth: int, parent: str) -> None:
        try:
            self._accept(label, tmp, depth, parent)
        except Reject as e:
            self._reject(label, str(e))

    # -- archives --
    def _archive(self, label: str, path: Path, head: bytes, depth: int, parent: str) -> None:
        if depth >= self.lim.max_depth:
            raise Reject(f"archives nested more than {self.lim.max_depth} deep")
        if head[:2] == b"\x1f\x8b":
            return self._gzip(label, path, depth, parent)
        if head[:2] == b"PK":
            return self._zip(label, path, depth, parent)
        return self._tar(label, path, depth, parent)

    def _gzip(self, label: str, path: Path, depth: int, parent: str) -> None:
        tmp = self._tmp()
        try:
            with gzip.open(path, "rb") as g:
                self._write_stream(g, tmp, Bomb, "decompressed data")
        except (OSError, EOFError, zlib.error) as e:
            raise Reject(f"corrupt gzip ({e.__class__.__name__})") from None
        inner = label[:-3] if label.lower().endswith(".gz") else label
        self._accept(inner, tmp, depth + 1, parent or label)

    def _zip(self, label: str, path: Path, depth: int, parent: str) -> None:
        try:
            z = zipfile.ZipFile(path)
        except (zipfile.BadZipFile, OSError):
            raise Reject("corrupt zip") from None
        with z:
            infos = z.infolist()
            names = [i.filename for i in infos]
            if len(infos) > self.lim.max_members:
                raise Bomb(f"archive has {len(infos)} members (limit {self.lim.max_members})")
            office = next((v for k, v in _OOXML.items() if any(n.startswith(k) for n in names)), None)
            if "[Content_Types].xml" in names and office:
                try:
                    for i in infos:
                        if not i.is_dir():
                            if i.flag_bits & 0x1:
                                raise Reject("encrypted document")
                            with z.open(i) as r:
                                self._count_stream(r)
                except (zipfile.BadZipFile, zlib.error, EOFError):
                    raise Reject("corrupt document") from None
                tmp = self._tmp()
                shutil.copyfile(path, tmp)
                self._register(label, tmp, "document", office[1], parent, {"format": office[0]}, [])
                return
            for i in infos:
                if i.is_dir():
                    continue
                lab = f"{label}!{i.filename}"
                if unsafe_member_name(i.filename):
                    self._reject(lab, "unsafe path in archive")
                    continue
                if i.flag_bits & 0x1:
                    self._reject(lab, "encrypted member")
                    continue
                if stat.S_ISLNK(i.external_attr >> 16):
                    self._reject(lab, "symbolic link in archive")
                    continue
                tmp = self._tmp()
                try:
                    with z.open(i) as r:
                        self._write_stream(r, tmp, Bomb, "archive member")
                except (zipfile.BadZipFile, RuntimeError, NotImplementedError, zlib.error, EOFError):
                    self._reject(lab, "corrupt or unsupported member")
                    continue
                self._member(lab, tmp, depth + 1, parent or label)

    def _tar(self, label: str, path: Path, depth: int, parent: str) -> None:
        try:
            t = tarfile.open(path, "r:")
        except (tarfile.TarError, OSError):
            raise Reject("corrupt tar") from None
        with t:
            count = 0
            try:
                for m in t:
                    count += 1
                    if count > self.lim.max_members:
                        raise Bomb(f"archive has more than {self.lim.max_members} members")
                    lab = f"{label}!{m.name}"
                    if m.isdir():
                        continue
                    if not m.isreg():
                        self._reject(lab, "link or special file in archive")
                        continue
                    if unsafe_member_name(m.name):
                        self._reject(lab, "unsafe path in archive")
                        continue
                    tmp = self._tmp()
                    f = t.extractfile(m)
                    if f is None:
                        continue
                    self._write_stream(f, tmp, Bomb, "archive member")
                    self._member(lab, tmp, depth + 1, parent or label)
            except tarfile.TarError:
                raise Reject("corrupt tar") from None

    # -- the request --
    def run(self, items: list[tuple[str, bytes | str | Path]]) -> IngestResult:
        self.work.mkdir(parents=True, exist_ok=True)
        self.tmpdir.mkdir(exist_ok=True)
        try:
            for name, src in items:
                start = len(self.files)
                rejected_before = len(self.res.rejected)
                self.expanded = 0
                try:
                    tmp = self._tmp()
                    reader = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else open(src, "rb")
                    try:
                        self.upload_total += self._write_stream(reader, tmp, Reject, "upload")
                    finally:
                        reader.close()
                    if self.upload_total > self.lim.max_upload_bytes:
                        raise Reject("total upload size limit exceeded")
                    size = tmp.stat().st_size
                    self.cap = min(self.lim.max_expanded_bytes, max(self.lim.max_ratio * size, MB))
                    self._accept(name, tmp, 0, name)
                except Reject as e:
                    self._reject(name, str(e))
                except Bomb as e:
                    for f in self.files[start:]:
                        f.path.unlink(missing_ok=True)
                    del self.files[start:]
                    del self.res.rejected[rejected_before:]
                    self._reject(name, f"rejected as a possible decompression bomb: {e}")
                except OSError as e:
                    self._reject(name, f"could not read upload ({e.__class__.__name__})")
        finally:
            shutil.rmtree(self.tmpdir, ignore_errors=True)
        return self.res


def ingest(items: list[tuple[str, bytes | str | Path]], workdir: str | Path, limits: Limits | None = None,
           prober: Callable[..., MediaInfo | None] = probe_media) -> IngestResult:
    """items: (original name, bytes | path) pairs, e.g. Streamlit's ``[(f.name, f.getvalue()) for f in uploads]``.
    Accepted files are written under ``workdir``; nothing outside it is ever touched."""
    return _Ingestor(Path(workdir), limits or Limits(), prober).run(items)