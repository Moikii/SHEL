import io
import tarfile

from shel import downloads


def test_download_file(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"x" * 3_000_000)  # more than one chunk
    target = downloads.download_file(source.as_uri(), tmp_path / "out" / "copy.bin")
    assert target.read_bytes() == source.read_bytes()
    assert list(target.parent.iterdir()) == [target]  # no .part file left behind


def test_backgrounds_are_downloaded_once(monkeypatch, tmp_path):
    archive = tmp_path / "dtd.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        info = tarfile.TarInfo("dtd/images/banded/banded_0001.jpg")
        info.size = 4
        tar.addfile(info, io.BytesIO(b"data"))
    monkeypatch.setattr(downloads, "DTD_URL", archive.as_uri())
    monkeypatch.setenv("SHEL_CACHE_DIR", str(tmp_path / "cache"))

    images = downloads.get_backgrounds_dir()
    assert (images / "banded" / "banded_0001.jpg").read_bytes() == b"data"
    archive.unlink()  # a second call must use the extracted files
    assert downloads.get_backgrounds_dir() == images
