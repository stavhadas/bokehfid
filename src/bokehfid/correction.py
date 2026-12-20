"""Corrections that turn a desired blur map into the defocus map BokehNet gets.

Every method takes r_star (desired blur diameter, px) and returns D (float32, 0-100), so they can
be swapped in the closed loop. Correction B (Phase 4) also looks at the image.
"""

import numpy as np

from bokehfid.maps import naive_defocus
from bokehfid.response import ResponseCurve, invert_response


def correct_none(r_star) -> np.ndarray:
    """No correction: trust the map's units (the baseline)."""
    return naive_defocus(r_star)


def correct_A(r_star, curve: ResponseCurve) -> np.ndarray:
    """Correction A: ask for the D whose measured response is r_star.

    ``curve`` is option c of the texture curve (Phase 3 Step 1), measured with the same tiling as
    the run it corrects: response_texture_untiled_c.json for untiled runs.
    """
    return invert_response(curve, r_star).astype(np.float32)
