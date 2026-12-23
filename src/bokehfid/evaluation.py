"""Phase 5: the final evaluation, without the model (so it can be tested on a CPU).

What is run (``make_plan``), how each method builds its defocus map (``build_map``), what is
measured on an output (``evaluate_output``, ``evaluate_gt``) and how the test lock is opened
(``ensure_unlocked``). scripts/evaluate.py renders and writes the results; scripts/evaluate_once.py
draws one scene.
"""

import os
import subprocess
from pathlib import Path

import numpy as np

from bokehfid import metrics
from bokehfid.correction import (TileModel, correct_A, correct_A_anchor, correct_A_tile_aware,
                                 correct_none)
from bokehfid.io import linear_to_srgb, srgb_to_linear
from bokehfid.maps import physical_r_star
from bokehfid.response import ResponseCurve
from bokehfid.validation import LOCKED_TEST_DIR

REPO_ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = REPO_ROOT / "reports" / "checkpoints" / "phase5.md"

# Protocol (reports/checkpoints/phase5.md, section 1-2).
CONFIGS = ("f1.5_N1.8", "f1.5_N2.8", "f4.0_N1.8", "f4.0_N2.8")
SEEDS = (0, 1)
ANCHOR_PX = 16
METHODS = {"untiled": ("none", "A_card", "A_scene", "B"),
           "tiled": ("none", "A_card", "A_anchor", "A_tileaware", "B")}
RESPONSE = REPO_ROOT / "reports" / "response"
CURVES = {("untiled", "A_card"): RESPONSE / "response_texture_untiled_c.json",
          ("untiled", "A_scene"): RESPONSE / "response_texture_untiled_train_c.json",
          ("tiled", "A_card"): RESPONSE / "response_texture_c.json",
          ("tiled", "A_anchor"): RESPONSE / "response_texture_c.json",
          ("tiled", "A_tileaware"): RESPONSE / "response_texture_c.json"}
TILE_MODEL = RESPONSE / "tile_model.json"
# Untiled B (first form, a negative result) needs a trained checkpoint, and rests on the scene curve.
# Tiled B is the forward model on the tile model (Phase 4, jobs/phase4_tiled_pipeline.sh); it joins the plan only
# when asked for (evaluate.py --tiled-b or TILED_B=1), after the students decide that it enters the final test.
B_CHECKPOINTS = {"untiled": REPO_ROOT / "runs" / "phase4" / "train" / "tv0_s0" / "best.pt",
                 "tiled": REPO_ROOT / "runs" / "phase4" / "train" / "fwd_tiled_s0" / "best.pt"}


# --- the lock ----------------------------------------------------------------------------------

def is_test_path(path) -> bool:
    path = Path(path).resolve()
    return path == LOCKED_TEST_DIR or LOCKED_TEST_DIR in path.parents


def ensure_unlocked(scene_root, protocol: Path = PROTOCOL, env=None) -> bool:
    """True if ``scene_root`` may be opened for evaluation (``unlock_test`` for load_scene).

    Scenes outside the test folder need nothing. The test folder needs ``UNLOCK_TEST=True`` in the
    environment *and* the protocol committed and unchanged: a tracked file with no changes in git.

    Raises:
        PermissionError: the folder is locked, with the reason.
    """
    if not is_test_path(scene_root):
        return False
    env = os.environ if env is None else env
    if env.get("UNLOCK_TEST") != "True":
        raise PermissionError(f"{scene_root}: the test scenes are locked until Phase 5. "
                              "Set UNLOCK_TEST=True after the protocol is committed.")
    root = protocol.parent
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", protocol.name], cwd=root,
                             capture_output=True, text=True)
    changed = subprocess.run(["git", "status", "--porcelain", "--", protocol.name], cwd=root,
                             capture_output=True, text=True)
    if tracked.returncode != 0 or changed.stdout.strip():
        raise PermissionError(f"{protocol} must be committed, without changes, before the test "
                              "scenes are opened (protocol first, then results)")
    return True


# --- the plan ----------------------------------------------------------------------------------

def make_plan(scene_names, modes=("untiled", "tiled"), seeds=SEEDS, configs=CONFIGS,
              b_available: dict | None = None) -> list[dict]:
    """Every run: scene x config x mode x method x seed, in an order that keeps a scene together.

    ``b_available``: mode -> whether its B can run (default: neither). A mode's B is left out of the
    plan when it cannot, so the other methods can run now and B is added later by running again.
    """
    b_available = b_available or {}
    plan = []
    for scene in scene_names:
        for mode in modes:
            for method in METHODS[mode]:
                if method == "B" and not b_available.get(mode):
                    continue
                for config in configs:
                    for seed in seeds:
                        plan.append({"run_id": f"{scene}_{config}_{mode}_{method}_s{seed}",
                                     "scene": scene, "config": config, "mode": mode,
                                     "method": method, "seed": seed, "tiled": mode == "tiled"})
    return plan


# --- the maps ----------------------------------------------------------------------------------

def load_resources(plan_runs) -> dict:
    """The curves, tile model and B networks the planned runs need (loaded once)."""
    res = {"curves": {}, "tile_model": None, "b": {}}
    for run in plan_runs:
        key = (run["mode"], run["method"])
        if key in CURVES and key not in res["curves"]:
            curve = ResponseCurve.from_json(CURVES[key])
            if curve.option != "c" or curve.meta.get("tiled") is not run["tiled"]:
                raise ValueError(f"{CURVES[key]}: not an option c curve measured "
                                 f"{'with' if run['tiled'] else 'without'} tiles")
            res["curves"][key] = curve
        if run["method"] == "A_tileaware" and res["tile_model"] is None:
            res["tile_model"] = TileModel.from_json(TILE_MODEL)
        if run["method"] == "B" and run["mode"] not in res["b"]:
            if run["mode"] == "untiled":
                from bokehfid.correction_net import load_checkpoint

                model, saved = load_checkpoint(B_CHECKPOINTS["untiled"])
                if saved["curve"] != vars(ResponseCurve.from_json(CURVES[("untiled", "A_scene")])):
                    raise ValueError("untiled B must rest on the scene curve (A_scene)")
                res["curves"].setdefault(("untiled", "A_scene"),
                                         ResponseCurve.from_json(CURVES[("untiled", "A_scene")]))
            else:
                from bokehfid.forward_net import load_checkpoint

                model, saved = load_checkpoint(B_CHECKPOINTS["tiled"])
                tile_model = res["tile_model"] or TileModel.from_json(TILE_MODEL)
                card = res["curves"].setdefault(("tiled", "A_card"),
                                                ResponseCurve.from_json(CURVES[("tiled", "A_card")]))
                if not saved["tiled"]:
                    raise ValueError("the tiled B checkpoint is an untiled forward model")
                if saved["tile_model"] != tile_model.to_dict() or saved["curve"] != vars(card):
                    raise ValueError("tiled B must rest on the tile model and the tiled card curve "
                                     "that A_tileaware uses (the same g)")
                res["tile_model"] = tile_model
            res["b"][run["mode"]] = (model, saved)
    return res


def build_map(mode: str, method: str, r_star, aif, res: dict):
    """(D, info) of one method. ``info`` holds what the run should record (anchor spots, ...)."""
    if method == "none":
        return correct_none(r_star), {}
    if method in ("A_card", "A_scene"):
        return correct_A(r_star, res["curves"][(mode, method)]), {}
    if method == "A_anchor":
        D, info = correct_A_anchor(r_star, res["curves"][(mode, method)], ANCHOR_PX)
        return D, {"anchor_px": ANCHOR_PX, "spots": info["spots"], "mask": info["mask"]}
    if method == "A_tileaware":
        D, info = correct_A_tile_aware(r_star, res["tile_model"], res["curves"][(mode, method)])
        return D, {key: value for key, value in info.items() if np.ndim(value) == 0}
    if method == "B" and mode == "untiled":
        from bokehfid.correction import correct_B

        model, saved = res["b"][mode]
        return correct_B(model, r_star, aif, res["curves"][("untiled", "A_scene")],
                         saved["r_max"]), {"b_epoch": saved["epoch"]}
    if method == "B":  # tiled: the forward model, inverted; it starts from the tile-aware A
        from bokehfid.correction import correct_B_forward

        model, saved = res["b"][mode]
        D, inversion = correct_B_forward(model, r_star, aif, res["curves"][("tiled", "A_card")],
                                         saved["r_max"])
        return D, {"b_epoch": saved["epoch"], "rounds": inversion["rounds"],
                   "settled": bool(inversion["settled"]), "at_cap": float(inversion["at_cap"]),
                   "A_settled": bool(inversion["A_info"]["settled"])}
    raise ValueError(f"unknown method {method!r} for mode {mode!r}")


# --- the measurements --------------------------------------------------------------------------

def config_of(scene: dict, name: str) -> dict:
    return next(c for c in scene["meta"]["configs"] if c["name"] == name)


def target(scene: dict, config: dict) -> np.ndarray:
    """r*: the thin-lens blur diameter (px) for this scene and lens."""
    return physical_r_star(scene["depth_planar"], config["focus_m"], config["N"], scene["cam"])


def lights_row(out_lin, scene: dict, config: dict) -> dict:
    """lights_total / lights_should_blur / lights_blurred / lights_share_blurred (empty if no lights)."""
    if not metrics.lights_of(scene["meta"]):
        return {}
    lights = metrics.highlight_disc_errors(out_lin, scene["meta"], config)
    return {"lights_total": len(lights), "lights_should_blur": sum(l["should_blur"] for l in lights),
            "lights_blurred": sum(l["blurred"] for l in lights),
            "lights_share_blurred": metrics.share_blurred(lights)}


def _blur_and_lights(out_lin, scene, config, r_star) -> tuple[dict, dict]:
    result = metrics.blur_size_error(out_lin, scene["aif_lin"], r_star, scene["depth_planar"],
                                     config["focus_m"])
    return {**metrics.flatten(result), **lights_row(out_lin, scene, config)}, result


def evaluate_output(out_srgb, scene: dict, config: dict, image_fn=None) -> tuple[dict, dict]:
    """(flat metrics row, blur_size_error result) of one output against r* and Blender's GT.

    ``image_fn(out, gt, mask)`` defaults to ``metrics.image_metrics`` (needs torch and lpips).
    Image similarity is given twice: ``*_masked`` over pixels with an object, ``*_full`` over the
    whole image (the test scenes have an HDRI photo as background).
    """
    image_fn = image_fn or metrics.image_metrics
    config_r = target(scene, config)
    row, result = _blur_and_lights(srgb_to_linear(out_srgb), scene, config, config_r)
    gt_srgb = np.clip(linear_to_srgb(scene["gt"](config["name"])), 0, 1)
    mask = np.isfinite(scene["depth_planar"])
    for suffix, keep in (("masked", mask), ("full", None)):
        scores = image_fn(out_srgb, gt_srgb, keep)
        row.update({f"{name}_{suffix}": value for name, value in scores.items()})
    row["background_share"] = float(1 - mask.mean())
    return row, result


def evaluate_gt(scene: dict, config: dict) -> tuple[dict, dict]:
    """The reference row: the same blur-size measurement on Blender's GT (the ruler's floor)."""
    config_r = target(scene, config)
    return _blur_and_lights(scene["gt"](config["name"]), scene, config, config_r)
