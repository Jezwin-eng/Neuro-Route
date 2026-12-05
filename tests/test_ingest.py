"""Safe ingest (neuroroute/multimodal/ingest.py): hostile archives, spoofed types, oversized images, media limits."""
import gzip
import io
import struct
import tarfile
import zipfile
import zlib
from pathlib import Path

import pytest

from neuroroute.multimodal.ingest import (Limits, MB, MediaInfo, image_size, ingest, safe_name, sniff,
                                          unsafe_member_name)


# ---- builders ---------------------------------------------------------------------------------------------------
def png(w=2, h=2) -> bytes:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00" * 8)) + chunk(b"IEND", b""))


def jpeg(w, h) -> bytes:
    app0 = b"\xff\xe0" + struct.pack(">H", 16) + b"JFIF\x00" + b"\x00" * 9
    sof = b"\xff\xc0" + struct.pack(">H", 17) + b"\x08" + struct.pack(">HH", h, w) + b"\x03" + b"\x00" * 9
    return b"\xff\xd8" + app0 + sof + b"\xff\xd9"


def zip_bytes(members: dict, deflate=True) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED if deflate else zipfile.ZIP_STORED) as z:
        for n, d in members.items():
            z.writestr(n, d)
    return buf.getvalue()


def tar_bytes(members: dict, extra=None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for n, d in members.items():
            ti = tarfile.TarInfo(n)
            ti.size = len(d)
            t.addfile(ti, io.BytesIO(d))
        for ti in extra or []:
            t.addfile(ti)
    return buf.getvalue()


MP4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2" + b"\x00" * 64
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 64
OK_PROBE = lambda p, t: MediaInfo(12.0, True, True)  # noqa: E731
SMALL = Limits(max_expanded_bytes=1 * MB, max_file_bytes=5 * MB)


def leftover(work: Path) -> list[Path]:
    return [p for p in work.rglob("*") if p.is_file()]


# ---- plain files -----------------------------------------------------------------------------------------------
def test_text_png_pdf_accepted_with_hash_and_attachments(tmp_path):
    r = ingest([("notes.txt", b"hello world"), ("a.png", png()), ("d.pdf", b"%PDF-1.4\n1 0 obj")], tmp_path)
    assert [f.kind for f in r.files] == ["text", "image", "document"] and not r.rejected
    assert r.files[0].sha256 == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    assert r.files[1].meta == {"width": 2, "height": 2}
    att = r.to_attachments()
    assert att[1]["mime"] == "image/png" and Path(att[1]["path"]).exists()
    assert r.summary() == "accepted 1 document, 1 image, 1 text; rejected 0"


def test_path_input_works_like_bytes(tmp_path):
    src = tmp_path / "in.txt"
    src.write_bytes(b"from disk")
    r = ingest([("in.txt", src)], tmp_path / "w")
    assert r.files[0].path.read_bytes() == b"from disk"


def test_type_comes_from_content_not_extension(tmp_path):
    r = ingest([("photo.txt", png()), ("run.exe", b"hello")], tmp_path)
    assert r.files[0].kind == "image" and any("does not match" in w for w in r.files[0].warnings)
    assert r.files[1].kind == "text"                      # an .exe that is plain text is just text


def test_unknown_binary_rejected_and_nothing_left_behind(tmp_path):
    r = ingest([("x.bin", b"\x00\x01\x02\x03" * 100)], tmp_path)
    assert not r.files and r.rejected[0].reason.startswith("unsupported")
    assert leftover(tmp_path) == []


def test_oversized_file_and_total_upload_limits(tmp_path):
    lim = Limits(max_file_bytes=1000, max_upload_bytes=1500)
    r = ingest([("big.txt", b"a" * 2000), ("a.txt", b"a" * 900), ("b.txt", b"b" * 900)], tmp_path, lim)
    assert [f.name for f in r.files] == ["a.txt"]
    assert "per-file" in r.rejected[0].reason and "total upload" in r.rejected[1].reason


def test_too_many_files(tmp_path):
    r = ingest([(f"{i}.txt", b"x") for i in range(5)], tmp_path, Limits(max_files=3))
    assert len(r.files) == 3 and len(r.rejected) == 2 and "too many files" in r.rejected[0].reason


# ---- images --------------------------------------------------------------------------------------------------------
def test_image_bomb_rejected_from_header_alone(tmp_path):
    r = ingest([("huge.png", png(60000, 60000)), ("huge.jpg", jpeg(40000, 40000)), ("ok.jpg", jpeg(640, 480))], tmp_path)
    assert [f.name for f in r.files] == ["ok.jpg"] and r.files[0].meta["width"] == 640
    assert len(r.rejected) == 2 and all("pixel limit" in x.reason for x in r.rejected)


def test_image_size_other_formats(tmp_path):
    cases = {"g": b"GIF89a" + struct.pack("<HH", 30, 20) + b"\x00" * 20,
             "b": b"BM" + b"\x00" * 16 + struct.pack("<ii", 100, -50) + b"\x00" * 30,
             "w": b"RIFF\x00\x00\x00\x00WEBPVP8X\x0a\x00\x00\x00" + b"\x00" * 4 + (299).to_bytes(3, "little") + (199).to_bytes(3, "little")}
    want = {"g": (30, 20), "b": (100, 50), "w": (300, 200)}
    for k, data in cases.items():
        p = tmp_path / k
        p.write_bytes(data)
        assert image_size(p) == want[k], k
    bad = tmp_path / "bad"
    bad.write_bytes(b"\xff\xd8\xff\xe0\x00")
    assert image_size(bad) is None


# ---- zip -------------------------------------------------------------------------------------------------------------
def test_zip_extracts_members_and_records_source(tmp_path):
    z = zip_bytes({"a.txt": b"one", "sub/b.png": png()})
    r = ingest([("pack.zip", z)], tmp_path)
    assert sorted(f.name for f in r.files) == ["a.txt", "b.png"]
    assert {f.source for f in r.files} == {"pack.zip!a.txt", "pack.zip!sub/b.png"}
    assert all(f.path.parent == tmp_path for f in r.files)


def test_zip_bomb_absolute_limit_discards_everything(tmp_path):
    z = zip_bytes({"ok.txt": b"fine", "bomb.txt": b"\x00" * (5 * MB)})
    assert len(z) < 20_000                                     # tiny on the wire
    r = ingest([("evil.zip", z), ("safe.txt", b"still here")], tmp_path, SMALL)
    assert [f.name for f in r.files] == ["safe.txt"]          # the other upload is unaffected
    assert len(r.rejected) == 1 and "decompression bomb" in r.rejected[0].reason
    assert [p.name for p in leftover(tmp_path)] == ["f1_safe.txt"]   # no partial extraction survives


def test_zip_ratio_limit_applies_even_under_the_absolute_cap(tmp_path):
    z = zip_bytes({"bomb.txt": b"\x00" * (3 * MB)})
    r = ingest([("ratio.zip", z)], tmp_path, Limits(max_expanded_bytes=500 * MB, max_ratio=100))
    assert not r.files and "bomb" in r.rejected[0].reason


def test_nested_zip_depth_limit(tmp_path):
    inner = zip_bytes({"deep.txt": b"x"})
    mid = zip_bytes({"inner.zip": inner, "mid.txt": b"m"})
    outer = zip_bytes({"mid.zip": mid, "top.txt": b"t"})
    r = ingest([("outer.zip", outer)], tmp_path, Limits(max_depth=2))
    assert sorted(f.name for f in r.files) == ["mid.txt", "top.txt"]
    assert any("nested" in x.reason for x in r.rejected)
    r2 = ingest([("outer.zip", outer)], tmp_path / "w2", Limits(max_depth=3))
    assert sorted(f.name for f in r2.files) == ["deep.txt", "mid.txt", "top.txt"]


def test_too_many_members_is_a_bomb(tmp_path):
    z = zip_bytes({f"{i}.txt": b"x" for i in range(30)})
    r = ingest([("many.zip", z)], tmp_path, Limits(max_members=10))
    assert not r.files and "members" in r.rejected[0].reason and leftover(tmp_path) == []


def test_path_traversal_and_absolute_members_are_refused_and_nothing_escapes(tmp_path):
    work = tmp_path / "work"
    z = zip_bytes({"../../evil.txt": b"pwn", "/abs/evil2.txt": b"pwn", "C:\\evil3.txt": b"pwn", "good.txt": b"ok"})
    r = ingest([("t.zip", z)], work)
    assert [f.name for f in r.files] == ["good.txt"]
    assert sum("unsafe path" in x.reason for x in r.rejected) == 3
    assert not (tmp_path / "evil.txt").exists() and not Path("/abs").exists()
    assert all(str(p).startswith(str(work)) for p in tmp_path.rglob("*") if p.is_file())


def test_encrypted_member_refused(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("secret.txt", b"x")
        z.writestr("open.txt", b"y")
        z.infolist()[0].flag_bits |= 0x1
    r = ingest([("e.zip", buf.getvalue())], tmp_path)
    assert [f.name for f in r.files] == ["open.txt"] and "encrypted" in r.rejected[0].reason


def test_corrupt_zip_rejected_not_raised(tmp_path):
    r = ingest([("c.zip", b"PK\x03\x04" + b"garbage" * 50)], tmp_path)
    assert not r.files and "corrupt" in r.rejected[0].reason


def test_office_document_is_checked_but_not_extracted(tmp_path):
    docx = zip_bytes({"[Content_Types].xml": b"<Types/>", "word/document.xml": b"<w/>"})
    r = ingest([("report.docx", docx)], tmp_path)
    assert len(r.files) == 1 and r.files[0].kind == "document" and r.files[0].meta["format"] == "docx"
    bomb = zip_bytes({"[Content_Types].xml": b"<Types/>", "word/document.xml": b"\x00" * (5 * MB)})
    r2 = ingest([("bomb.docx", bomb)], tmp_path / "w2", SMALL)
    assert not r2.files and "bomb" in r2.rejected[0].reason


# ---- tar / gzip ---------------------------------------------------------------------------------------------------------
def test_tar_and_targz_extract(tmp_path):
    t = tar_bytes({"a.txt": b"one", "b.png": png()})
    r = ingest([("p.tar", t), ("p.tar.gz", gzip.compress(t))], tmp_path)
    assert len(r.files) == 4 and not r.rejected


def test_tar_links_and_unsafe_names_refused(tmp_path):
    link = tarfile.TarInfo("link.txt")
    link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
    t = tar_bytes({"ok.txt": b"fine", "../escape.txt": b"x"}, extra=[link])
    r = ingest([("l.tar", t)], tmp_path / "w")
    assert [f.name for f in r.files] == ["ok.txt"]
    assert {x.reason for x in r.rejected} == {"unsafe path in archive", "link or special file in archive"}
    assert not (tmp_path / "escape.txt").exists()


def test_gzip_bomb_and_targz_bomb(tmp_path):
    r = ingest([("z.gz", gzip.compress(b"\x00" * (5 * MB))),
                ("z.tar.gz", gzip.compress(tar_bytes({"big.txt": b"\x00" * (5 * MB)})))], tmp_path, SMALL)
    assert not r.files and len(r.rejected) == 2 and all("bomb" in x.reason for x in r.rejected)
    assert leftover(tmp_path) == []


def test_plain_gzip_of_text_is_accepted(tmp_path):
    r = ingest([("log.txt.gz", gzip.compress(b"hello log"))], tmp_path)
    assert r.files[0].kind == "text" and r.files[0].path.read_bytes() == b"hello log"


# ---- media --------------------------------------------------------------------------------------------------------------
def test_media_duration_limit_and_probe_failures(tmp_path):
    long_probe = lambda p, t: MediaInfo(99999.0, True, True)  # noqa: E731
    r = ingest([("v.mp4", MP4)], tmp_path, prober=long_probe)
    assert not r.files and "limit" in r.rejected[0].reason
    r = ingest([("v.mp4", MP4)], tmp_path, prober=lambda p, t: None)
    assert "unreadable" in r.rejected[0].reason
    ok = ingest([("v.mp4", MP4), ("a.wav", WAV)], tmp_path, prober=OK_PROBE)
    assert [f.kind for f in ok.files] == ["video", "audio"] and ok.files[0].meta["duration"] == 12.0


def test_missing_ffprobe_warns_but_accepts(tmp_path):
    def gone(p, t):
        raise FileNotFoundError
    r = ingest([("a.wav", WAV), ("b.wav", WAV)], tmp_path, prober=gone)
    assert len(r.files) == 2 and len(r.warnings) == 1 and "ffprobe" in r.warnings[0]


def test_video_without_a_video_stream_is_reclassified_as_audio(tmp_path):
    r = ingest([("song.mp4", MP4)], tmp_path, prober=lambda p, t: MediaInfo(30.0, False, True))
    assert r.files[0].kind == "audio" and r.files[0].mime == "audio/mp4"


# ---- helpers --------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("raw,want", [("a/b/c.txt", "c.txt"), ("..\\..\\x.png", "x.png"), (".hidden", "hidden"),
                                      ("my photo (1).JPG", "my_photo_1_.JPG"), ("", "file"), ("\x00\x00", "_"),
                                      ("é.txt", "e_.txt")])
def test_safe_name(raw, want):
    got = safe_name(raw)
    assert "/" not in got and not got.startswith(".") and got
    if raw != "é.txt":
        assert got == want


def test_safe_name_truncates_keeping_extension():
    got = safe_name("a" * 300 + ".png")
    assert len(got) <= 80 and got.endswith(".png")


@pytest.mark.parametrize("name,bad", [("a/b.txt", False), ("../x", True), ("a/../../x", True), ("/etc/passwd", True),
                                      ("C:\\x", True), ("a\\..\\x", True), ("ok..name.txt", False)])
def test_unsafe_member_name(name, bad):
    assert unsafe_member_name(name) is bad


def test_sniff_basics():
    assert sniff(png())[0] == "image" and sniff(WAV)[0] == "audio" and sniff(b"%PDF-1.7")[0] == "document"
    assert sniff(b"plain text")[0] == "text" and sniff(b"\x00\x01")[0] is None and sniff(b"")[0] is None