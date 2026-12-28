"""Private synthetic constructs. Generate in isolation, export pictures without keys."""
import numpy as np


def variants(background, gap, amplitude):
    """Same three local crops, switch only the intervening bridges in mirror pairs."""
    x = np.asarray(background, dtype=float)
    if x.shape != (241,) or not np.isfinite(x).all() or gap not in (1, 3, 12, 48):
        raise ValueError("background or gap")
    if not np.isfinite(amplitude) or amplitude == 0:
        raise ValueError("amplitude")
    radius = 6
    center = 120
    distance = gap + 2*radius + 1
    left, right = center-distance, center+distance
    lower = slice(left+radius+1, center-radius)
    upper = slice(center+radius+1, right-radius)
    for kind in ("left_new", "right_new", "both_same", "both_new", "background", "repair"):
        effect = np.zeros_like(x)
        if kind != "background":
            for p in (left, center, right):
                if kind == "repair" and p != left:
                    continue
                effect[p-radius:p+radius+1] = .55
                effect[p] = 1.
            if kind in ("right_new", "both_same"):
                effect[lower] = .55
            if kind in ("left_new", "both_same"):
                effect[upper] = .55
        yield kind, x + amplitude*effect, effect != 0, (left, center, right)
