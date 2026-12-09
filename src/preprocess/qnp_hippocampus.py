"""Slide-local HALO anatomy and mass-preserving hippocampal particle features."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

from preprocess.qnp_particles import downsample_factor_for, pixel_affine
from dense_image_utils import _aggregate_by_block
from section_mapping.measures import grid_initialization

SUBFIELDS = ("CA1", "CA2", "CA3", "CA4", "DG", "SB", "EC", "TEC")
OD_BINS = 8
COLORS = dict(zip(SUBFIELDS, ("#df5355", "#eaa339", "#9ab735", "#2d9e8b", "#527adb",
                              "#ac6acc", "#e57db0", "#a37051"), strict=True))


def halo_polygons(paths):
    """Preserve original annotation names, positive rings and NegativeROA rings."""
    polygons = defaultdict(list)
    for path in map(Path, paths):
        for annotation in ET.parse(path).iter("Annotation"):
            name = annotation.attrib["Name"].strip()
            if not re.fullmatch(r"(?:" + "|".join(SUBFIELDS) + r")-[LR]", name):
                raise ValueError(f"Unknown hippocampal annotation {name!r} in {path}")
            for region in annotation.iter("Region"):
                xy = np.array([(float(v.attrib["X"]), float(v.attrib["Y"])) for v in region.iter("V")])
                if len(xy) >= 3:
                    polygons[name].append((xy, region.get("NegativeROA") == "1"))
    return dict(polygons)


def crop_transform(baseline_shape, level_shape, row_col=(0, 0)):
    """Map level-0 HALO (x, y, 1) to the native orientation of the cropped pyramid level."""
    sy, sx = np.asarray(level_shape) / baseline_shape
    row, col = row_col
    return np.array([[sx, 0, -col], [0, sy, -row], [0, 0, 1]], dtype=float)


def halo_to_native_baseline(baseline_shape, rotated_180=False):
    """Convert the known HALO frame to native WSI level-0 pixel coordinates."""
    if not rotated_180:
        return np.eye(3)
    height, width = baseline_shape
    return np.array([[-1., 0., width - 1.], [0., -1., height - 1.], [0., 0., 1.]])


def transform_xy(xy, matrix):
    return xy @ matrix[:2, :2].T + matrix[:2, 2]


def rasterize(polygons, shape, transform):
    """Rasterize each original label independently, including its exclusions."""
    masks = {}
    for name, rings in polygons.items():
        canvas = Image.new("1", shape[::-1])
        draw = ImageDraw.Draw(canvas)
        for xy, hole in sorted(rings, key=lambda item: item[1]):
            draw.polygon(list(map(tuple, transform_xy(xy, transform))), fill=int(not hole))
        masks[name] = np.asarray(canvas, dtype=bool)
    return masks


def component_evidence(components, mask, annotations, pixel_area):
    """Assign components only when there is direct, single-side HALO evidence.

    An unanchored or mixed component is retained for review. Component IDs describe
    extraction geometry and are never used as anatomical side evidence.
    """
    labels = np.where(mask, components, 0)
    counts = np.bincount(labels.ravel())
    votes = {}
    for side in ("L", "R"):
        matching = [m for name, m in annotations.items() if name.endswith(f"-{side}")]
        union = np.logical_or.reduce(matching) if matching else np.zeros_like(mask)
        votes[side] = np.bincount(labels[union], minlength=len(counts))
    evidence = {}
    for component in np.flatnonzero(counts[1:]) + 1:
        sides = {side: int(votes[side][component]) for side in votes}
        supported = [side for side, count in sides.items() if count]
        evidence[int(component)] = {
            "hemisphere": supported[0] if len(supported) == 1 else None,
            "evidence": ("slide-specific HALO" if len(supported) == 1 else
                         "conflicting HALO" if supported else "unanchored"),
            "tissue_mm2": float(counts[component] * pixel_area),
            "halo_overlap_mm2": {side: count * pixel_area for side, count in sides.items()},
        }
    return labels, evidence


def add_reviewed_anchors(labels, evidence, anchors):
    """Resolve visually identified, unannotated tissue bodies at reviewed WSI pixels."""
    for side, anchor in anchors.items():
        row, col = anchor["level_pixel_rc"]
        component = int(labels[row, col])
        if component not in evidence or evidence[component]["evidence"] != "unanchored":
            raise ValueError(f"Reviewed {side} seed {(row, col)} does not identify a distinct unanchored component")
        evidence[component].update(hemisphere=side, evidence="reviewed gross morphology", review=anchor)


def split_reviewed_contact(components, mask, pixel_size_rc, anchors):
    """Partition a manually verified physical contact, with no tissue pixels removed."""
    from skimage.segmentation import watershed

    seeds = [tuple(anchor["level_pixel_rc"]) for anchor in anchors.values()]
    shared = {int(components[rc]) for rc in seeds}
    if len(shared) != 1 or 0 in shared or not all(mask[rc] for rc in seeds):
        raise ValueError("Contact seeds must be inside one connected tissue body")
    component = shared.pop()
    contact = (components == component) & mask
    markers = np.zeros_like(components)
    for i, rc in enumerate(seeds, start=1):
        markers[rc] = i
    separated = watershed(-ndi.distance_transform_edt(contact, sampling=pixel_size_rc), markers, mask=contact)
    result = components.copy()
    result[separated == 2] = components.max() + 1
    return result


def add_nearby_fragments(labels, evidence, pixel_size_rc, max_gap_mm=.35):
    """Keep close fragments when a directly identified side is much closer than the other."""
    ids = {side: [i for i, record in evidence.items() if record["hemisphere"] == side] for side in ("L", "R")}
    if not all(ids.values()):
        return
    unanchored = {i: {} for i, record in evidence.items() if record["evidence"] == "unanchored"}
    if not unanchored:
        return
    boxes = ndi.find_objects(labels)
    for side, components in ids.items():
        distance = ndi.distance_transform_edt(~np.isin(labels, components), sampling=pixel_size_rc)
        for component, gaps in unanchored.items():
            box = boxes[component - 1]
            gaps[side] = float(distance[box][labels[box] == component].min())
        del distance
    for component, gaps in unanchored.items():
        ordered = sorted((gap, side) for side, gap in gaps.items())
        (near, side), (far, _) = ordered
        record = evidence[component]
        record["distance_to_anchored_tissue_mm"] = gaps
        if near <= max_gap_mm and far > near * 2 + max_gap_mm:
            record.update(hemisphere=side, evidence="nearby fragment of anchored tissue")


def section_particles(mask, px_mm, gmwm, od_categories, annotation_masks, bin_mm):
    """Aligned area measures on one grid. Exclude label conflicts from supervision."""
    indices = np.column_stack([*np.nonzero(mask), np.zeros(int(mask.sum()), dtype=int)])
    area = float(np.prod(px_mm))
    factor = downsample_factor_for(px_mm, bin_mm)
    X, groups, tissue, white = _aggregate_by_block(
        indices, gmwm[mask].astype(np.float64), (*mask.shape, 1), pixel_affine(px_mm), factor,
        "affine_world", "block_center", area,
    )
    white = np.minimum(white, tissue)  # avoid negative residuals from summing probabilities at one

    def mass(values):
        return np.bincount(groups, weights=values * area, minlength=len(X))

    selected = annotation_masks[:, mask]
    label_count = selected.sum(axis=0)
    supported = label_count == 1
    labels = np.column_stack([mass(feature & supported) for feature in selected])
    values = od_categories[mask]
    categories = np.column_stack([mass(values == k) for k in range(OD_BINS)])
    return {"X": X, "nu_Tissue": tissue[:, None], "nu_Sub": np.column_stack([tissue - white, white]),
            "nu_All": categories, "nu_Annot": labels, "annotation_support_mm2": labels.sum(axis=1),
            "annotation_union_mm2": mass(label_count > 0), "annotation_conflict_mm2": mass(label_count > 1),
            "bin_mm_row_col": np.asarray(px_mm) * factor}


def compress_section(particles, h_mm):
    """Reuse block compression with tissue-weighted positions and exact sums for every feature."""
    keys = ("nu_Tissue", "nu_Sub", "nu_All", "nu_Annot", "annotation_union_mm2", "annotation_conflict_mm2")
    arrays = [particles[key].reshape(len(particles["X"]), -1) for key in keys]
    # The existing compressor weights centroids by the sum of channels. Supply
    # complementary annotation support so this weight is a constant times tissue.
    complement = np.maximum(0, particles["nu_Tissue"] - arrays[3].sum(axis=1, keepdims=True))
    annotation_unknown = [np.maximum(0, particles["nu_Tissue"] - values) for values in arrays[4:]]
    XY, masses = grid_initialization(particles["X"], np.column_stack([*arrays, complement, *annotation_unknown]), h_mm)
    edges = np.cumsum([a.shape[1] for a in arrays])
    result = {key: values.reshape((-1, *particles[key].shape[1:]))
              for key, values in zip(keys, np.split(masses[:, :edges[-1]], edges[:-1], axis=1), strict=True)}
    result["X"] = np.column_stack([XY, np.zeros(len(XY))])
    result["annotation_support_mm2"] = result["nu_Annot"].sum(axis=1)
    result["bin_mm_row_col"] = np.full(2, h_mm)
    return result
