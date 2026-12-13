"""Download the CC0 Poly Haven textures used by the calibration scenes.

Run where there is internet (on the cluster: the interactive shell, not a job):
    python scripts/fetch_polyhaven.py
Caches 1k diffuse JPGs in data/assets/textures/ and writes data/assets/manifest.json with each
asset's license and URL. Files already present with the right checksum are not fetched again.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
API = "https://api.polyhaven.com"
# Poly Haven's terms ask API clients to identify themselves.
USER_AGENT = "python-texture-fetcher/1.0"
RESOLUTION = "1k"
# A fixed list, so a scene is reproduced by its seed alone. Changing it changes the scenes.
TEXTURES = (
    "bark_brown_02",
    "brick_wall_001",
    "cobblestone_floor_08",
    "denim_fabric",
    "forrest_ground_01",
    "rock_wall_08",
    "rusty_metal_02",
    "wood_table_001",
)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def download_texture(slug: str, asset_dir: Path) -> dict:
    """Download one texture's diffuse map (unless cached) and return its manifest record."""
    files = json.loads(fetch(f"{API}/files/{slug}"))
    try:
        entry = files["Diffuse"][RESOLUTION]["jpg"]
    except KeyError as missing:
        raise RuntimeError(f"{slug}: no {RESOLUTION} JPG diffuse map (missing {missing})")

    relative = Path("textures") / f"{slug}_diffuse_{RESOLUTION}.jpg"
    path = asset_dir / relative
    if path.is_file() and md5(path.read_bytes()) == entry["md5"]:
        print(f"{slug}: cached")
    else:
        data = fetch(entry["url"])
        if md5(data) != entry["md5"]:
            raise RuntimeError(f"{slug}: checksum mismatch for {entry['url']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        print(f"{slug}: downloaded {len(data) / 1e6:.1f} MB")

    return {
        "slug": slug,
        "file": relative.as_posix(),
        "md5": entry["md5"],
        "license": "CC0",
        "url": entry["url"],
        "asset_page": f"https://polyhaven.com/a/{slug}",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "assets")
    args = parser.parse_args()

    records = [download_texture(slug, args.out) for slug in TEXTURES]
    manifest = args.out / "manifest.json"
    manifest.write_text(json.dumps({"textures": records}, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {manifest} ({len(records)} textures)")


if __name__ == "__main__":
    main()
