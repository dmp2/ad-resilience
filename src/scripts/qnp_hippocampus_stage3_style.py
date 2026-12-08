"""Fixed atlas and HALO display keys for hippocampal Stage 3."""

from matplotlib.colors import to_rgb
import numpy as np
from skimage.color import rgb2lab

ATLAS_COLORS = {
    60: "#56b4e9", 62: "#0072b2", 63: "#10294d",
    749: "#ffdb85", 750: "#e69f00", 751: "#bf7400", 752: "#824a00",
    753: "#f2c7ed", 755: "#b875a6", 756: "#8d4275", 757: "#541f52", 758: "#c8a3db",
    637: "#ded5bd", 638: "#ab8956", 639: "#81858f", 640: "#b6bdc5", 641: "#5d6975",
    643: "#cfccbb", 644: "#b3aeb8", 645: "#95938c", 763: "#d4b98d",
    220: "#e2e0dc", 1829: "#568f79", 231: "#8cbb9d",
}
HALO_COLORS = {
    "CA1": "#0087b5", "CA2": "#a7c6ed", "CA3": "#59378c", "CA4": "#007b78",
    "DG": "#244ba3", "SB": "#9675c5", "EC": "#b55691", "TEC": "#9a7045",
}
HALO_STYLES = dict(zip(HALO_COLORS, ("-", "--", "-.", ":", "-", "-.", "--", ":")))

ATLAS_REVIEW_LABELS = {
    60: "Head", 62: "Body", 63: "Tail",
    749: "EC olfactory", 750: "EC rostral", 751: "EC laterorostral", 752: "EC intermediate",
    753: "EC medial intermediate / BA34", 755: "EC medial caudal", 756: "EC caudal",
    757: "EC caudal limit", 758: "EC laterocaudal",
    637: "BA35 rostral", 638: "BA35 caudal", 639: "BA36 parent", 640: "BA36 rostral", 641: "BA36 caudal",
    643: "PHC TH", 644: "PHC TL", 645: "PHC TF", 763: "Parasubiculum",
    220: "White matter", 1829: "Alveus", 231: "Fimbria",
}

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
