"""Write data/scenes/train/split.json: which rendered training scenes are for validation.

Run (no GPU):  python scripts/write_split.py
The side of a scene follows from its number (train_recipes.split_of), so running this again after
rendering more scenes only adds to the lists.
"""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO_ROOT / "blender"), str(REPO_ROOT / "src")]

import train_recipes  # noqa: E402


def write_split(root: Path) -> dict:
    """List the finished scenes (those with meta.json) under ``root`` by side, and save that."""
    root = Path(root)
    split = {name: [] for name in train_recipes.SPLITS}
    for meta in sorted(root.glob("train_*/meta.json")):
        split[train_recipes.split_of(meta.parent.name)].append(meta.parent.name)
    # Replaced in one step, because two render jobs can finish at the same time.
    temporary = root / f"split.json.{os.getpid()}"
    temporary.write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
    temporary.replace(root / "split.json")
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "scenes" / "train")
    root = parser.parse_args().root
    if not root.is_dir():
        sys.exit(f"{root} does not exist: render the training scenes first")
    split = write_split(root)
    print(f"wrote {root / 'split.json'}: {len(split['train'])} train, {len(split['val'])} val")


if __name__ == "__main__":
    main()
