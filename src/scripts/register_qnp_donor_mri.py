#!/usr/bin/env python3
"""Register the imaged ACT right hemisphere to right AHRAv2 using ANTs."""

import argparse
import ast
import csv
import json
from pathlib import Path

import ants
import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation

from inspect_qnp_donor_mri import ACT_ROOT, DONORS, scan_path

AHRA = Path("data/raw/allen/ahrav2/2025")
RAS_LPS = np.diag([-1, -1, 1, 1])
# Coarse manual pose from orthogonal QC. Parameters are pitch and native RAS offsets.
INITIAL = {"H20.33.034": (-4, (0, -25, 3)), "H20.33.043": (9, (-3, -8, 5))}


def save_image(data, affine, path):
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


def mri_volume(image, mask, output, name):
    """Write soft outer distance and masked intensity on the same bounded grid."""
    spacing = image.header.get_zooms()[:3]
    distance = ndi.distance_transform_edt(mask, sampling=spacing)
    distance -= ndi.distance_transform_edt(~mask, sampling=spacing)
    soft = np.clip(distance / 12, -1, 1).astype(np.float32)
    raw = image.get_fdata(dtype=np.float32)
    low, high = np.percentile(raw[mask], [1, 99])
    values = (np.clip((raw - low) / (high - low), 0, 1) * mask).astype(np.float32)
    result = []
    for key, data in (("shape", soft), ("intensity", values), ("mask", mask.astype(np.uint8))):
        path = output / f"{name}_{key}.nii.gz"
        save_image(data, image.affine, path)
        result.append(ants.image_read(str(path)))
    return result


def hindbrain_codes(terminology):
    names = {"cerebellum", "hindbrain", "pons", "medulla oblongata", "midbrain"}
    with terminology.open(newline="") as handle:
        return {code for row in csv.DictReader(handle) if row["name"] in names
                for code in ast.literal_eval(row["descendant_annotation_values"])}


def fit(donor, root, atlas, output):
    output.mkdir(parents=True, exist_ok=True)
    native_path = scan_path(root, donor)
    flair = ants.image_read(str(native_path))
    template_path = atlas / "ahrav2_icbm2009b_symmetric_template_500um_1mm.nii.gz"
    geom = nib.load(template_path)
    labels = {}
    for family in ("gyral", "brodmann"):
        img = nib.load(atlas / f"ahrav2_{family}_annotations_500um.nii.gz")
        values = np.array(img.dataobj, dtype=np.int16)
        values[img.affine[0, 3] + img.affine[0, 0] * np.arange(img.shape[0]) < 0] = 0
        path = output / f"mni_right_{family}.nii.gz"
        save_image(values, img.affine, path)
        labels[family] = path

    geom = geom.slicer[83:184, 19:217, 20:165]
    sampled = resample_from_to(nib.load(labels["gyral"]), geom, order=0)
    excluded = hindbrain_codes(atlas / "ahrav2_homba_terminology_2025.csv")
    values = np.asarray(sampled.dataobj)
    mask = (values > 0) & ~np.isin(values, list(excluded | {464}))
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
    if mask.sum() < 200_000:
        raise ValueError("Unilateral AHRAv2 mask misses substantial cerebral coverage")
    for family, path in labels.items():
        raw = nib.load(path)
        data = np.array(raw.dataobj, dtype=np.int16)
        data[np.isin(data, list(excluded | {464}))] = 0
        save_image(data, raw.affine, path)
    atlas_shape, atlas_intensity, atlas_mask = mri_volume(geom, mask, output, "atlas")

    support = nib.load(output / "mri_support.nii.gz")
    mri = resample_from_to(nib.load(native_path), support, order=1)
    native_shape, native_intensity, native_mask = mri_volume(
        mri, np.asarray(support.dataobj, dtype=bool), output, "flair")
    seed_file = output / "initial_atlas_to_native.mat"
    pitch, shift = INITIAL[donor]
    seed = np.eye(4)
    seed[:3, :3] = Rotation.from_euler("x", pitch, degrees=True).as_matrix()
    seed[:3, 3] = shift
    lps = RAS_LPS @ seed @ RAS_LPS
    ants.write_transform(
        ants.create_ants_transform(matrix=lps[:3, :3], translation=lps[:3, 3]), str(seed_file)
    )
    affine_reg = ants.registration(
        atlas_shape, native_shape, "Affine", initial_transform=str(seed_file),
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
    for family, path in labels.items():
        warped = ants.apply_transforms(flair, ants.image_read(str(path)), reg["invtransforms"],
                                       interpolator="nearestNeighbor")
        ants.image_write(warped, str(output / f"native_{family}.nii.gz"))
    record = {
        "donor": donor, "side": "R", "flair": str(native_path), "atlas": str(template_path),
        "method": "ANTs shape-distance affine, masked SyN with FLAIR/T1 Mattes and shape term",
        "initial_atlas_to_native_ras": seed.tolist(),
        "atlas_to_native_image_transform_list": [Path(p).name for p in reg["invtransforms"]],
        "native_to_atlas_image_transform_list": [Path(p).name for p in reg["fwdtransforms"]],
        "point_coordinate_convention": "ANTs physical LPS mm, opposite image-warp direction",
        "anatomical_acceptance": "unresolved pending landmark and transferred region QC",
    }
    (output / "registration.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ACT_ROOT)
    parser.add_argument("--atlas-dir", type=Path, default=AHRA)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--donor", choices=DONORS, required=True)
    args = parser.parse_args()
    fit(args.donor, args.input_dir, args.atlas_dir, args.output_dir / args.donor)


if __name__ == "__main__":
    main()
