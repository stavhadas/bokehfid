"""Download the CC0 Poly Haven assets used by the calibration, test and training scenes.

Run where there is internet (on the cluster: the interactive shell, not a job):
    python scripts/fetch_polyhaven.py
Caches into data/assets/ (textures/ 1k diffuse JPGs, models/ 1k .blend files with their
textures, hdris/ 8k EXRs) and writes data/assets/manifest.json with each asset's license and
URL. Files already present with the right checksum are not fetched again.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "blender"), str(REPO_ROOT / "src")]

import recipes  # noqa: E402
import train_recipes  # noqa: E402

API = "https://api.polyhaven.com"
# Poly Haven's terms ask API clients to identify themselves.
USER_AGENT = "python-texture-fetcher/1.0"
RESOLUTION = "1k"
# A background 40 degrees wide gets about 900 texels of an 8k HDRI, about one per image pixel.
HDRI_RESOLUTION = "8k"
# The calibration textures. A fixed list, so a scene is reproduced by its seed alone: changing it
# changes the calibration scenes. The test scenes' assets come from blender/recipes.py,
# the training scenes' from blender/asset_pools.json.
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
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def file_listing(slug: str) -> dict:
    return json.loads(fetch(f"{API}/files/{slug}"))


def pick(files: dict, slug: str, *keys: str) -> dict:
    """``files[keys[0]][keys[1]]...``, with a readable error."""
    entry = files
    for key in keys:
        if key not in entry:
            raise RuntimeError(f"{slug}: no {' / '.join(keys)} file (missing {key!r})")
        entry = entry[key]
    return entry


def download(entry: dict, path: Path) -> None:
    """Save ``entry["url"]`` to ``path`` unless a file with the right checksum is there."""
    if path.is_file() and md5(path.read_bytes()) == entry["md5"]:
        return
    data = fetch(entry["url"])
    if md5(data) != entry["md5"]:
        raise RuntimeError(f"checksum mismatch for {entry['url']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    print(f"  downloaded {path.name} ({len(data) / 1e6:.1f} MB)")


def record(slug: str, relative: Path, entry: dict) -> dict:
    return {
        "slug": slug,
        "file": relative.as_posix(),
        "md5": entry["md5"],
        "license": "CC0",
        "url": entry["url"],
        "asset_page": f"https://polyhaven.com/a/{slug}",
    }


def download_texture(slug: str, asset_dir: Path) -> dict:
    """Download one texture's diffuse map and return its manifest record."""
    entry = pick(file_listing(slug), slug, "Diffuse", RESOLUTION, "jpg")
    relative = Path("textures") / f"{slug}_diffuse_{RESOLUTION}.jpg"
    download(entry, asset_dir / relative)
    return record(slug, relative, entry)


def download_model(slug: str, asset_dir: Path) -> dict:
    """Download one model's .blend file and the textures it refers to."""
    entry = pick(file_listing(slug), slug, "blend", RESOLUTION, "blend")
    folder = Path("models") / slug
    relative = folder / f"{slug}_{RESOLUTION}.blend"
    download(entry, asset_dir / relative)
    for name, included in entry.get("include", {}).items():
        # The names come from the server: keep them inside the model's folder.
        if ".." in Path(name).parts or Path(name).is_absolute():
            raise RuntimeError(f"{slug}: unsafe file name {name!r}")
        download(included, asset_dir / folder / name)
    return record(slug, relative, entry)


def download_hdri(slug: str, asset_dir: Path) -> dict:
    """Download one HDRI as EXR."""
    entry = pick(file_listing(slug), slug, "hdri", HDRI_RESOLUTION, "exr")
    relative = Path("hdris") / f"{slug}_{HDRI_RESOLUTION}.exr"
    download(entry, asset_dir / relative)
    return record(slug, relative, entry)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "data" / "assets")
    args = parser.parse_args()

    wanted = recipes.assets()
    groups = (
        # manifest key, slugs, download function. "textures" is what make_calib_scene.py reads.
        ("textures", TEXTURES, download_texture),
        ("test_textures", wanted["textures"], download_texture),
        ("models", wanted["models"], download_model),
        ("hdris", wanted["hdris"], download_hdri),
        # Phase 4: "train_textures", "val_textures", and so on.
        *((f"{split}_{kind}", sorted(pool[kind]), function)
          for split, pool in train_recipes.load_pools().items()
          for kind, function in (("textures", download_texture), ("models", download_model),
                                 ("hdris", download_hdri))),
    )
    manifest, failed = {}, []
    for key, slugs, function in groups:
        manifest[key] = []
        for number, slug in enumerate(slugs, 1):
            print(f"{key} {number}/{len(slugs)}: {slug}", flush=True)
            # One bad asset should not hide what is wrong with the others.
            try:
                manifest[key].append(function(slug, args.out))
            except (OSError, RuntimeError) as error:
                print(f"  FAILED: {error}")
                failed.append(slug)

    if failed:
        sys.exit(f"failed, no manifest written: {', '.join(failed)}")
    path = args.out / "manifest.json"
    args.out.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {path} ({sum(map(len, manifest.values()))} assets)")


if __name__ == "__main__":
    main()
