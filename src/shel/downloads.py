"""
Download and cache the background images (Describing Textures Dataset).

Everything is cached in ``SHEL_CACHE_DIR`` (default ``~/.cache/shel``).
"""

import logging
import os
import shutil
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger(__name__)

# Describing Textures Dataset (Cimpoi et al., 2014), https://www.robots.ox.ac.uk/~vgg/data/dtd/
DTD_URL = "https://thor.robots.ox.ac.uk/dtd/dtd-r1.0.1.tar.gz"
DTD_DIRNAME = "dtd"

DOWNLOAD_ATTEMPTS = 5


def cache_dir() -> Path:
    return Path(os.environ.get("SHEL_CACHE_DIR", Path.home() / ".cache" / "shel"))


def download_file(url: str, destination: Path, attempts: int = DOWNLOAD_ATTEMPTS) -> Path:
    """
    Download ``url`` to ``destination`` with a progress bar.

    The data goes to ``<destination>.part`` first. If the connection stalls or drops, the download
    is resumed from there (the DTD server tends to stall on its 625 MB archive).
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    logger.info("Downloading %s", url)
    for attempt in range(1, attempts + 1):
        try:
            _resume_download(url, partial)
            break
        except urllib.error.HTTPError:  # e.g. 404: retrying won't help
            raise
        except OSError as error:  # timeouts and dropped connections
            if attempt == attempts:
                raise
            logger.warning("Download interrupted (%s), resuming", error)
            time.sleep(5)
    partial.replace(destination)
    return destination


def _resume_download(url: str, partial: Path) -> None:
    start = partial.stat().st_size if partial.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
    with urllib.request.urlopen(request, timeout=30) as response:  # noqa: S310 (fixed URLs)
        if response.status != 206:  # the server sends the whole file
            start = 0
        total = start + int(response.headers.get("Content-Length", 0))
        with (
            partial.open("ab" if start else "wb") as file,
            tqdm(total=total, initial=start, unit="B", unit_scale=True, desc=partial.stem) as bar,
        ):
            while chunk := response.read(1 << 20):
                file.write(chunk)
                bar.update(len(chunk))
    # a connection closed by the server just ends the stream, it does not raise
    if partial.stat().st_size < total:
        raise OSError(f"connection dropped after {partial.stat().st_size} of {total} bytes")


def get_backgrounds_dir() -> Path:
    """Return the folder with the DTD texture images, downloading the dataset (625 MB) if needed."""
    images = cache_dir() / DTD_DIRNAME / "images"
    if images.is_dir():
        return images
    archive = download_file(DTD_URL, cache_dir() / "dtd.tar.gz")
    logger.info("Extracting %s", archive)
    # extract next to the final location first, so a failed extraction can simply be retried
    with tempfile.TemporaryDirectory(dir=cache_dir()) as tmp:
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
        shutil.rmtree(cache_dir() / DTD_DIRNAME, ignore_errors=True)  # leftovers of an old attempt
        shutil.move(Path(tmp) / DTD_DIRNAME, cache_dir() / DTD_DIRNAME)
    archive.unlink()
    return images
