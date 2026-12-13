"""Save one image per scene showing its AIF, depth and ground-truth renders.

Run (no GPU needed):
    python scripts/browse_scenes.py                  # the calibration scenes
    python scripts/browse_scenes.py --unlock-test --root data/scenes/test
                                                     # once, to check the test renders
Writes runs/phase1/browse/<scene>.png.
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from bokehfid.browse import list_scenes, save_sheet  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "data" / "scenes" / "calib")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "runs" / "phase1" / "browse")
    parser.add_argument("--unlock-test", action="store_true",
                        help="allow data/scenes/test, locked until Phase 5")
    args = parser.parse_args()

    try:
        scenes = list_scenes(args.root, args.unlock_test)
    except ValueError as error:
        sys.exit(str(error))
    if not scenes:
        sys.exit(f"no rendered scenes in {args.root}")
    for scene in scenes:
        print(f"wrote {save_sheet(scene, args.out / f'{scene.name}.png', args.unlock_test)}")


if __name__ == "__main__":
    main()
