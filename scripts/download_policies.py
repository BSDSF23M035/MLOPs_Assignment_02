#!/usr/bin/env python3
"""Download the five UBL Insurers policy wordings used by this project.

The source page is https://ublinsurers.com/media/policy-wordings. Files are
stored under ``data/policies`` with stable names so the ingestion pipeline and
the evaluation dataset can refer to them.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = "https://ublinsurers.com/media/policy-wordings"
POLICIES = {
    "Domestic-Air-Travel-Policy-Wording.pdf": f"{BASE}/Domestic-Air-Travel-Policy-Wording.pdf",
    "Home-Insurance-Policy-Wording.pdf": f"{BASE}/Home-Insurance-Policy-Wording.pdf",
    "Motor-Insurance-Policy-Wording.pdf": f"{BASE}/Motor-Insurance-Policy-Wording.pdf",
    "Personal-Accident-Insurance-Policy-Wording.pdf": (
        f"{BASE}/Personal-Accident-Insurance-Policy-Wording.pdf"
    ),
    # The site files the international wording under a schedule/countries name.
    "International-Air-Travel-Policy-Wording.pdf": (
        f"{BASE}/Policy-Wording-ScheduleEx.-Countries.pdf"
    ),
}
USER_AGENT = "ragops-assignment/1.0 (educational use)"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, destination: Path, retries: int = 3) -> None:
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=120) as response, destination.open("wb") as handle:
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    handle.write(chunk)
            return
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
            destination.unlink(missing_ok=True)
            print(f"  attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            time.sleep(2 * attempt)
    raise SystemExit(f"could not download {url}: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/policies"))
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    for name, url in POLICIES.items():
        destination = args.output / name
        if destination.exists() and not args.force:
            print(f"skip {name} ({destination.stat().st_size / 1e6:.2f} MB, sha256 {sha256(destination)[:12]})")
            continue
        print(f"download {name} <- {url}")
        download(url, destination)
        header = destination.read_bytes()[:5]
        if header != b"%PDF-":
            raise SystemExit(f"{destination} is not a PDF (header={header!r})")
        print(f"  saved {destination.stat().st_size / 1e6:.2f} MB, sha256 {sha256(destination)[:12]}")


if __name__ == "__main__":
    main()
