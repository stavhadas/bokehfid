"""Filled in Phase 0. Wraps the frozen BokehNet so that we can feed it our own defocus map:
load_pipeline(), run_bokeh() and depth_to_defocus(), mirroring upstream
Inference_bokehNet.py without editing third_party/Genfocus.
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

GENFOCUS_DIR = Path(__file__).resolve().parents[2] / "third_party" / "Genfocus"
if str(GENFOCUS_DIR) not in sys.path:
    sys.path.insert(0, str(GENFOCUS_DIR))

# diffusers and Genfocus are imported inside the functions that need them, so that the map
# conversions can be used and tested without the model's dependencies.

# The next four values are copied from third_party/Genfocus/Inference_bokehNet.py.
MODEL_ID = "black-forest-labs/FLUX.1-dev"
BOKEH_WEIGHT_NAME = "bokehNet.safetensors"
MAX_COC = 100.0
PROMPT = "an excellent photo with a large aperture"


def load_pipeline(device="cuda"):
    """Load FLUX.1-dev with the frozen BokehNet LoRA, as upstream does. Slow: call it once."""
    from diffusers import FluxPipeline

    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    pipe = FluxPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
    pipe.to(device)
    pipe.load_lora_weights(str(GENFOCUS_DIR), weight_name=BOKEH_WEIGHT_NAME, adapter_name="bokeh")
    pipe.set_adapters(["bokeh"])
    return pipe


def depth_to_defocus(depth, K, focus_xy):
    """Upstream's thin-lens style map in Genfocus units, before the division by MAX_COC.

    depth: HxW depth in metres. Values <= 0 count as infinitely far.
    K: blur strength.
    focus_xy: (x, y) pixel of this depth array that is in focus, clamped to the image.
    Returns float32 HxW, |K * (disparity - focus disparity)|. Values are not clipped here.
    """
    depth = np.asarray(depth, dtype=np.float32)
    h, w = depth.shape
    disp = 1.0 / np.where(depth > 0.0, depth, np.finfo(np.float32).max)
    x = min(max(int(focus_xy[0]), 0), w - 1)
    y = min(max(int(focus_xy[1]), 0), h - 1)
    disp_focus = float(disp[y, x])
    return np.abs(float(K) * (disp - np.float32(disp_focus)))


def defocus_to_condition(defocus_map):
    """Convert a defocus map to the tensor that BokehNet is conditioned on.

    defocus_map: HxW array in Genfocus units (normally 0..100), converted to float32.
    Returns a torch.float32 tensor of shape (1, 3, H, W) in [0, 1] with three equal channels,
    identical to upstream's cond_map for the same values. Requests above MAX_COC are clipped
    silently, as upstream does.
    """
    defocus = torch.from_numpy(np.array(defocus_map, dtype=np.float32))
    if defocus.ndim != 2:
        raise ValueError(f"defocus_map must be HxW, got shape {tuple(defocus.shape)}")
    return (defocus.unsqueeze(0) / MAX_COC).clamp(0, 1).repeat(3, 1, 1).unsqueeze(0)


def run_bokeh(
    pipe,
    aif,
    defocus_map,
    seed=0,
    steps=28,
    tiled=True,
    global_seed=None,
    return_info=False,
):
    """Render bokeh on an all-in-focus image with our own defocus map.

    aif: float HxWx3 sRGB image in [0, 1]; H and W multiples of 16.
    defocus_map: HxW in Genfocus units, the value before dividing by MAX_COC.
    seed: seeds the starting noise. global_seed: seeds PyTorch's global generator (used when
    the conditions are VAE-encoded); defaults to seed. Upstream uses seed=1234, global_seed=42.
    tiled: tiled denoising. Always off when the short side is under 512 px, as upstream.
    Returns float32 HxWx3 in [0, 1], or (image, info) with return_info=True, where info has
    "seconds" and "peak_memory_bytes".
    """
    from Genfocus.pipeline.flux import Condition, generate, seed_everything

    aif = np.asarray(aif)
    assert aif.ndim == 3 and aif.shape[2] == 3, f"aif must be HxWx3, got {aif.shape}"
    h, w = aif.shape[:2]
    assert h % 16 == 0 and w % 16 == 0, f"H and W must be multiples of 16, got {h}x{w}"
    assert np.shape(defocus_map) == (h, w), f"map {np.shape(defocus_map)} != image {(h, w)}"

    aif_pil = Image.fromarray(np.round(np.clip(aif, 0.0, 1.0) * 255.0).astype(np.uint8))
    conditions = [
        Condition(aif_pil, "bokeh"),
        Condition(defocus_to_condition(defocus_map), "bokeh", [0, 0], 1.0, No_preprocess=True),
    ]

    on_gpu = torch.cuda.is_available()
    if on_gpu:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()

    seed_everything(seed if global_seed is None else global_seed)
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.no_grad():
        result = generate(
            pipe,
            height=h,
            width=w,
            prompt=PROMPT,
            num_inference_steps=steps,
            conditions=conditions,
            guidance_scale=1.0,
            kv_cache=False,
            generator=generator,
            NO_TILED_DENOISE=not tiled or min(h, w) < 512,
        ).images[0]

    if on_gpu:
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    out = np.asarray(result, dtype=np.float32) / 255.0

    if not return_info:
        return out
    peak = torch.cuda.max_memory_allocated() if on_gpu else 0
    return out, {"seconds": seconds, "peak_memory_bytes": peak}
