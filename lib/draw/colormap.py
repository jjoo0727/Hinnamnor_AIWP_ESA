


'''
cmap_builder.py — tiny helpers to build Matplotlib colormaps
------------------------------------------------------------
Features
- Accepts colors in any Matplotlib format (hex, names, (r,g,b), (r,g,b,a)).
- Optional "positions" in [0,1] aligned to each color.
- Interpolate in 'rgb' (default) or 'hsv' space.
- Returns LinearSegmentedColormap (continuous) or ListedColormap (discrete).

Usage
-----
'''


from __future__ import annotations

# ==================== Packages ====================
# Standard library
import colorsys
from typing import Iterable, Optional, Sequence

# Third-party
import matplotlib.collections as mcoll
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, to_rgba
# ==================================================

# Truncate colormap function
def truncate_colormap(cmap, minval=0.0, maxval=1.0, n=100):
    cmap = plt.get_cmap(cmap)
    new_cmap = LinearSegmentedColormap.from_list(
        'truncated_' + cmap.name, cmap(np.linspace(minval, maxval, n)))
    return new_cmap

def _parse_colors(colors: Iterable) -> np.ndarray:
    """Return (n,4) RGBA array in [0,1]."""
    rgba = [to_rgba(c) for c in colors]
    return np.asarray(rgba, dtype=float)

def _prep_positions(n: int, positions: Optional[Sequence[float]]) -> np.ndarray:
    """Validate/prepare positions as a strictly increasing array in [0,1] of length n."""
    if positions is None:
        pos = np.linspace(0.0, 1.0, n)
    else:
        pos = np.asarray(positions, dtype=float)
        if pos.shape[0] != n:
            raise ValueError(f"positions length {pos.shape[0]} must match number of colors {n}")
        # Normalize to [0,1] if out of bounds or not starting/ending exactly
        lo, hi = float(pos.min()), float(pos.max())
        if hi == lo:
            raise ValueError("positions must span at least two distinct values")
        # sort by positions (keep color order in caller via reindex later)
        order = np.argsort(pos)
        if not np.all(order == np.arange(n)):
            # Caller gave unsorted positions; warn by reordering colors at the call site
            pass
        pos = (pos - lo) / (hi - lo)
        # Make strictly increasing (avoid duplicates)
        if np.any(np.diff(np.sort(pos)) <= 0):
            raise ValueError("positions must be strictly increasing (no duplicates).")
    return pos

def _resample_positions_colors(pos: np.ndarray, rgba: np.ndarray, N: int, space: str) -> np.ndarray:
    """Return (N,4) list of colors sampled at uniform t in [0,1] using given interpolation space."""
    t = np.linspace(0.0, 1.0, N)
    if space.lower() == 'rgb':
        # Use vectorized piecewise-linear interpolation in RGB
        out = np.empty((N, 4), dtype=float)
        for ch in range(4):
            out[:, ch] = np.interp(t, pos, rgba[:, ch])
        return out
    elif space.lower() == 'hsv':
        # Convert anchors to HSV, unwrap hue, interpolate, convert back to RGB
        rgb = rgba[:, :3]
        a = rgba[:, 3]
        hsv = np.array([colorsys.rgb_to_hsv(*rgb[i]) for i in range(len(rgb))], dtype=float)
        # unwrap hue to follow shortest path segment-by-segment
        h = hsv[:, 0].copy()
        for i in range(1, len(h)):
            delta = h[i] - h[i-1]
            if delta > 0.5:
                h[i:] -= 1.0
            elif delta < -0.5:
                h[i:] += 1.0
        # Interpolate each channel
        H = np.interp(t, pos, h)
        S = np.interp(t, pos, hsv[:,1])
        V = np.interp(t, pos, hsv[:,2])
        A = np.interp(t, pos, a)
        # wrap hue back to [0,1]
        H = np.mod(H, 1.0)
        rgb_interp = np.array([colorsys.hsv_to_rgb(H[i], S[i], V[i]) for i in range(N)], dtype=float)
        out = np.concatenate([rgb_interp, A[:, None]], axis=1)
        return out
    else:
        raise ValueError("space must be 'rgb' or 'hsv'")

def make_cmap(colors: Sequence, positions: Optional[Sequence[float]] = None, *, 
                name: str = 'custom', N: int = 256, space: str = 'rgb',
                as_listed: bool = False):
    """
    Build a Matplotlib colormap from colors and optional positions.
    
    Returns: LinearSegmentedColormap or ListedColormap
    """
    rgba = _parse_colors(colors)
    pos  = _prep_positions(len(rgba), positions)
    # Reorder colors if positions weren't sorted
    order = np.argsort(pos)
    if not np.all(order == np.arange(len(pos))):
        pos  = pos[order]
        rgba = rgba[order]
    # If user wants a discrete map with exactly the anchors
    if as_listed:
        return ListedColormap(rgba[:, :3], name=name)
    # For rgb we can directly use from_list with (pos, color) tuples (keeps exact anchors)
    if space.lower() == 'rgb':
        anchors = [(float(p), tuple(rgba[i])) for i, p in enumerate(pos)]
        return LinearSegmentedColormap.from_list(name, anchors, N=N)
    # For hsv we synthesize N samples then build a continuous cmap
    sampled = _resample_positions_colors(pos, rgba, N=N, space='hsv')
    return LinearSegmentedColormap.from_list(name, sampled, N=N)

def make_listed_cmap(colors: Sequence, *, name: str = 'listed'):
    """Return a discrete ListedColormap from the provided colors (no interpolation)."""
    rgba = _parse_colors(colors)
    return ListedColormap(rgba[:, :3], name=name)


def colorline(ax, x, y, z=None, cmap=plt.get_cmap('jet_r'), norm=mcolors.Normalize(vmin=950, vmax=1020),
              linewidth=2, alpha=1.0, zorder=5):
    """Draw a line (x, y) whose segments are colored by z (e.g., TC intensity along a track)."""
    if z is None:
        z = np.linspace(0.0, 1.0, len(x))
    z = np.asarray(z)

    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)

    lc = mcoll.LineCollection(segments, array=z, cmap=cmap, norm=norm, linewidth=linewidth, alpha=alpha, zorder=zorder)
    ax.add_collection(lc)
    return lc
