"""Retrieve and verify the three public source assets used by this project.

    python fetch_sources.py
    python fetch_sources.py --verify-only

The Figure 2 JPEG is the PMC author-manuscript image. The supplementary
materials and Movie S2 are from EMBL-EBI BioStudies accession S-EPMC11412271
(Zhang et al., Science, 2023, DOI 10.1126/science.adh3916).
"""

import argparse
import hashlib
import os
import sys
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen


EBI = "ftp.ebi.ac.uk/pub/databases/biostudies/S-EPMC/271/S-EPMC11412271/Files/"


def ebi_urls(name):
    # The EBI FTP archive also serves public files over HTTP. The pinned hash
    # is checked before installing a file from either endpoint.
    return ("https://" + EBI + name, "http://" + EBI + name)


ASSETS = (
    ("figure2c/published_fig2.jpg", 2391248,
     "5d2dc9229f778e00dc56dc3f43b12861ca37bc5167228aa3749742efaf790bee",
     ("https://cdn.ncbi.nlm.nih.gov/pmc/blobs/0c1a/11412271/83ac180343fc/nihms-2020426-f0002.jpg",)),
    ("reference/Science_2023_adh3916_SM.pdf", 72642632,
     "24a6062b56b3707d8c15d6e098313f445b9f2e28a0ea91b01b2ba88dea43081c",
     ebi_urls("NIHMS2020426-supplement-Supplementary.pdf")),
    ("reference/Science_2023_adh3916_Movie_S2.mp4", 4820941,
     "93dff14e246d68dc6c5be2d6c05a539c60f5b721c80ffe2508624b62a6d166da",
     ebi_urls("NIHMS2020426-supplement-Video2.mp4")),
)
BLOCK = 256 * 1024


def verify(path, size, expected):
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"{path}: expected a regular file of {size} bytes")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(BLOCK), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"{path}: SHA-256 mismatch")


def download(url, tmp, size, digest, timeout):
    req = Request(url, headers={"User-Agent": "neural-probe-source-reproduction/1.0"})
    written = 0
    with urlopen(req, timeout=timeout) as src, tmp.open("wb") as dst:
        for chunk in iter(lambda: src.read(BLOCK), b""):
            written += len(chunk)
            if written > size:
                raise ValueError(f"response exceeds expected {size} bytes")
            dst.write(chunk)
    verify(tmp, size, digest)


def obtain(root, asset, verify_only, timeout):
    name, size, digest, urls = asset
    target = root / name
    if target.exists() or target.is_symlink() or verify_only:
        verify(target, size, digest)
        print(f"Verified  {name}", flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix="."+target.name+".",
                                     suffix=".part", delete=False) as temp:
        tmp = Path(temp.name)
    try:
        errors = []
        for url in urls:
            try:
                print(f"Fetching  {url}", flush=True)
                download(url, tmp, size, digest, timeout)
                break
            except (OSError, HTTPException, ValueError) as exc:
                errors.append(f"{url}: {exc}")
        else:
            raise OSError("No verified copy downloaded. " + " | ".join(errors))
        try:
            # Both publish a complete file atomically without replacing a file
            # that another process created after our initial check.
            if os.name == "nt":
                tmp.rename(target)
            else:
                os.link(tmp, target)
        except FileExistsError:
            verify(target, size, digest)
        print(f"Verified  {name}", flush=True)
    finally:
        if tmp.exists():
            tmp.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent,
                        help="Project root for the source assets (default: directory containing this script)")
    parser.add_argument("--verify-only", action="store_true", help="Verify local assets without accessing the network")
    parser.add_argument("--timeout", type=float, default=20, help="Timeout per socket operation in seconds")
    args = parser.parse_args()
    if not 0 < args.timeout < float("inf"):
        parser.error("--timeout must be positive and finite")
    failed = False
    for asset in ASSETS:
        try:
            obtain(args.root, asset, args.verify_only, args.timeout)
        except (OSError, ValueError) as exc:
            print(f"Failed    {asset[0]}: {exc}", file=sys.stderr, flush=True)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
