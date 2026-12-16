"""Colour-vision review of the fixed atlas and HALO display keys (palettes: ``visualization.style``)."""

from matplotlib.colors import to_rgb
import numpy as np
from skimage.color import rgb2lab

from visualization.style import ATLAS_COLORS, ATLAS_REVIEW_LABELS, HALO_COLORS, HALO_STYLES  # noqa: F401

# Full-severity protan/deutan display simulations in linear sRGB.
SIMULATIONS = {
    "protan": np.array([[.152286, 1.052583, -.204868], [.114503, .786281, .099216],
                        [-.003882, -.048116, 1.051998]]),
    "deutan": np.array([[.367322, .860646, -.227968], [.280085, .672501, .047413],
                        [-.011820, .042940, .968881]]),
}


def simulate(rgb, matrix):
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    color = np.clip(linear @ matrix.T, 0, 1)
    return np.where(color <= .0031308, color * 12.92, 1.055 * color ** (1 / 2.4) - .055)


def palette_review():
    groups = {"hippocampus": {c: ATLAS_COLORS[c] for c in (60, 62, 63)},
              "entorhinal": {c: ATLAS_COLORS[c] for c in (749, 750, 751, 752, 753, 755, 756, 757, 758)},
              "halo": HALO_COLORS}
    summary = {}
    for group, colors in groups.items():
        keys = list(colors)
        rgb = np.array([to_rgb(color) for color in colors.values()])
        summary[group] = {}
        for name, matrix in SIMULATIONS.items():
            lab = rgb2lab(simulate(rgb, matrix))
            a, b = np.triu_indices(len(rgb), 1)
            distances = np.linalg.norm(lab[a] - lab[b], axis=1)
            summary[group][name] = [(str(keys[a[k]]), str(keys[b[k]]), float(distances[k]))
                                    for k in np.argsort(distances)[:3]]
    return summary
