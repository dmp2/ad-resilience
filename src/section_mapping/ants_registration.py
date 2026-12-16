"""ANTs (ANTsPyX) volumetric registration: the only module that imports ``ants``.

ANTsPyX is an optional dependency.  This module estimates the atlas -> donor-MRI registration
and applies saved ANTs transforms to label images and to points.  Everything else (reference
preparation, transformation graphs, section localization, figures from saved runs) works
without it; an operation that needs it raises :class:`MissingOptionalDependency` with the
pinned installation command.

Conventions handled here and nowhere else: ANTs physical points are LPS, and points move
through the transform list of the *opposite* image-warp direction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

RAS_LPS = np.diag([-1, -1, 1, 1])
REQUIREMENTS = "configs/requirements-ants.txt"
INSTALL = (
    "This operation needs ANTsPyX, an optional dependency that is not importable.\n"
    "Install the pinned version into a separate prefix and put it on PYTHONPATH:\n"
    '  python -m pip install --no-deps --target "$ANTS_PREFIX" -r ' + REQUIREMENTS + "\n"
    '  export PYTHONPATH="$PYTHONPATH:$ANTS_PREFIX"\n'
    "(docs/qnp_donor_native.md, 'Optional ANTsPyX')."
)


class MissingOptionalDependency(ImportError):
    """An optional backend that the requested operation needs is not installed."""


def load():
    """The ``ants`` module, or a clear error naming the pinned installation."""
    try:
        import ants
    except ImportError as error:
        raise MissingOptionalDependency(INSTALL) from error
    return ants


def write_seed(seed_ras: np.ndarray, path: Path) -> None:
    """Write a 4x4 RAS atlas -> native seed as an ANTs (LPS) affine transform file."""
    ants = load()
    lps = RAS_LPS @ seed_ras @ RAS_LPS
    ants.write_transform(ants.create_ants_transform(matrix=lps[:3, :3], translation=lps[:3, 3]), str(path))


def estimate(fixed: Mapping[str, Path], moving: Mapping[str, Path], seed: Path, output: Path) -> dict:
    """Shape-distance affine, then masked SyN with a FLAIR/T1 Mattes term and a shape term.

    ``fixed`` / ``moving``: {shape, intensity, mask} NIfTI paths on the atlas and scan grids.
    Writes the ``shape_*`` and ``native_to_mni_*`` transforms and ``flair_in_mni.nii.gz``;
    returns the forward (native -> atlas image) and inverse transform paths.
    """
    ants = load()
    atlas_shape, atlas_intensity, atlas_mask = (ants.image_read(str(fixed[k])) for k in ("shape", "intensity", "mask"))
    native_shape, native_intensity, native_mask = (ants.image_read(str(moving[k]))
                                                   for k in ("shape", "intensity", "mask"))
    affine_reg = ants.registration(
        atlas_shape, native_shape, "Affine", initial_transform=str(seed),
        outprefix=str(output / "shape_"), aff_metric="meansquares", aff_random_sampling_rate=0.55,
        aff_iterations=(100, 80, 45, 15), verbose=True,
    )
    reg = ants.registration(
        atlas_intensity, native_intensity, "SyNOnly", initial_transform=affine_reg["fwdtransforms"],
        outprefix=str(output / "native_to_mni_"), mask=atlas_mask, moving_mask=native_mask,
        mask_all_stages=True, syn_metric="mattes", reg_iterations=(32, 20, 10),
        multivariate_extras=[("MeanSquares", atlas_shape, native_shape, 0.25, 0)],
        verbose=True,
    )
    ants.image_write(reg["warpedmovout"], str(output / "flair_in_mni.nii.gz"))
    return {"fwdtransforms": list(reg["fwdtransforms"]), "invtransforms": list(reg["invtransforms"])}


def apply_to_labels(reference: Path, labels: Path, transforms: Sequence[str], output: Path) -> None:
    """Nearest-neighbour warp of a label image onto ``reference``'s grid."""
    ants = load()
    warped = ants.apply_transforms(ants.image_read(str(reference)), ants.image_read(str(labels)), list(transforms),
                                   interpolator="nearestNeighbor")
    ants.image_write(warped, str(output))


def apply_to_points(folder: Path, record: Mapping, points, to_atlas: bool = True) -> np.ndarray:
    """Scanner-RAS points -> atlas RAS (``to_atlas``) or back, through a saved registration record."""
    import pandas as pd

    ants = load()
    direction = "atlas_to_native" if to_atlas else "native_to_atlas"
    names = record[f"{direction}_image_transform_list"]
    paths = [str(Path(folder) / name) for name in names]
    lps = np.array([-1, -1, 1])
    table = pd.DataFrame(np.asarray(points) * lps, columns=list("xyz"))
    placed = ants.apply_transforms_to_points(3, table, paths,
                                            whichtoinvert=[name.endswith(".mat") and to_atlas for name in names])
    return placed[list("xyz")].to_numpy() * lps
