"""NeuN-anchored rigid inter-stain alignment of hippocampal crops with the MTG search and the
native xIV feature law (formerly ``qnp_hippocampus_rigid.py``).
"""

from __future__ import annotations


import numpy as np
from scipy import ndimage as ndi

from preprocess.qnp_hippocampus import SUBFIELDS
from qnp_mapping.hippocampus_sections import loaded
from section_mapping.alignment import FootprintScorer, refine, search

STAINS = ("NEUN", "ASYN", "AT", "GFAP", "I6", "LFB")
FIT_LABELS = [i for i, label in enumerate(SUBFIELDS) if label not in ("CA2", "DG")]


def matrix(pose):
    affine = np.eye(3)
    affine[:2, :2] = np.linalg.inv(pose.matrix)
    affine[:2, 2] = pose.tau
    return affine


def apply(points, affine):
    return points[:, :2] @ affine[:2, :2].T + affine[:2, 2]


def prepare_pair(source, target, mode, sigmas, flip=None):
    def inputs(product, size):
        data = loaded(product / ("halo_fit" if mode == "halo" else "appearance") / f"joint_{size:g}mm.npz")
        features = data["nu"][:, FIT_LABELS] if mode == "halo" else data["w"][:, None]
        keep = features.sum(axis=1) > 0
        return data["X"][keep, :2], features[keep]

    p, mu = inputs(source, 1.)
    x, nu = inputs(target, 1.)
    pf, muf = inputs(source, .5)
    xf, nuf = inputs(target, .5)
    active = (nuf.sum(axis=0) * muf.sum(axis=0)) > 0
    coarse = FootprintScorer(x, nu[:, active], sigmas)
    fine = FootprintScorer(xf, nuf[:, active], sigmas)
    candidates = search(coarse, p, mu[:, active], thetas=np.arange(0, 360, 10.), scales=[1.],
                        flips=[False, True] if flip is None else [flip], scale_bounds=(1., 1.),
                        h=.5, blur_mm=1., refine_top=4)
    return refine(fine, pf, muf[:, active], candidates[0][1], (1., 1.), max_evals=200)


def warped(image, moving_px, target_px, shape, affine, *, order=0, cval=0):
    if image.ndim == 3:
        return np.stack([warped(image[..., c], moving_px, target_px, shape, affine, order=order, cval=cval)
                         for c in range(image.shape[-1])], axis=-1)
    to_xy = np.eye(3)
    to_xy[:2, :2] = [[0, target_px[1]], [target_px[0], 0]]
    from_xy = np.eye(3)
    from_xy[:2, :2] = [[0, 1. / moving_px[0]], [1. / moving_px[1], 0]]
    backward = from_xy @ np.linalg.inv(affine) @ to_xy
    return ndi.affine_transform(image, backward[:2, :2], offset=backward[:2, 2], output_shape=shape,
                                order=order, cval=cval)


def anatomical_metrics(moving, fixed, moving_px, fixed_px, pose):
    """Independent QC of a stain -> reference pose: tissue Dice and per-subfield HALO Dice.

    ``pose`` maps moving crop mm to reference crop mm (:func:`matrix`).  The pose search sees tissue
    only, so the HALO subfield overlap is not what it optimised.
    """
    # Keep approximate 32-um sampling for the independent QC only.
    step = 4
    target = fixed["tissue"][::step, ::step]
    mp, fp = np.asarray(moving_px) * step, np.asarray(fixed_px) * step
    incoming = warped(moving["tissue"][::step, ::step], mp, fp, target.shape, pose)
    target_labels = fixed["halo_labels"][::step, ::step]
    source_labels = warped(moving["halo_labels"][::step, ::step], mp, fp, target.shape, pose)
    area = float(np.prod(fp))
    dice = lambda a, b: float(2 * (a & b).sum() / (a.sum() + b.sum())) if a.any() and b.any() else None
    comparable = (target_labels > 0) & (source_labels > 0)
    return {"tissue_dice": dice(target, incoming), "target_tissue_unmatched_mm2": float((target & ~incoming).sum() * area),
            "moving_visible_unmatched_mm2": float((incoming & ~target).sum() * area),
            "joint_positive_halo_support_mm2": float(comparable.sum() * area),
            "halo_dice": {name: dice(target_labels == i, source_labels == i) for i, name in enumerate(SUBFIELDS, 1)}}


