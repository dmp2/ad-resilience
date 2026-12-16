#!/usr/bin/env python3
"""Fit saved QNP section measures to right-hemisphere ACT MRI cut faces."""

import argparse
import json
from tempfile import NamedTemporaryFile
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi
from scipy.special import expit
import yaml

from inspect_qnp_donor_mri import ACT_ROOT, DONORS, scan_path
from section_mapping.atlas import build_slab_prior, locate_landmark
from section_mapping.measures import compress
from section_mapping.stacking import distinct_minima, make_scorer, noise_delta, search_depths, window

QNP = Path("data/derivatives/sea-ad/qnp")
FRONTAL = Path("results/review/qnp_dlpfc")
ROOT = Path("results/analysis/qnp_donor_native")
SPACING = 0.8
HIP = (60, 62, 63)
EC = (749, 750, 751, 752, 753, 755, 756, 757, 758)
DEFINITIONS = {
    "MTG": {"MTG": (30,), "STG": (29,), "ITG": (31,), "fusiform": (2032,)},
    "DLPFC": {"MFG": (5,), "SFG": (4,)},
    "A12_R": {"head": (60,), "body": (62,), "tail": (63,), "EC": EC},
}
STAIN_ORDER = ("LFB", "NEUN", "AT", "I6", "ASYN", "GFAP")


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    content = json.dumps(record, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as handle:
        handle.write(content)
    Path(handle.name).replace(path)


def positive_halo(data, names):
    keep = np.isin([name.rsplit("-", 1)[0] for name in data["feature_names"]], names)
    return data["nu"][:, keep].sum(1)


def section(donor, region, stain, fine):
    if region == "MTG":
        aligned = QNP / "particles/middle-temporal-gyrus" / donor / "aligned"
        folder = aligned if fine else aligned / "compressed"
        level = "500um" if fine else "h1.0"
        path = next(folder.glob(f"*-{stain}_tissue_classes_{level}_local.npz"))
        with np.load(path) as data:
            return data["X"][:, :2], data["nu_Sub"], path
    if region == "DLPFC":
        path = sorted((FRONTAL / donor / "anatomical_review").glob(f"*_{stain}_*.npz"))[0]
        with np.load(path) as data:
            return data["source_qnp_xy_mm"], data["source_mass_mm2"], path
    path = QNP / "hippocampus/stage1/sections" / f"{donor}-A12-{stain}_R" / "halo"
    path /= "joint_0.5mm.npz" if fine else "joint_1mm.npz"
    with np.load(path) as data:
        mass = positive_halo(data, ("CA1", "CA2", "CA3", "CA4", "DG", "SB"))[:, None]
        if donor.endswith("043"):
            mass = np.column_stack([mass, positive_halo(data, ("EC",))])
        keep = mass.sum(1) > 0
        return data["X"][keep, :2], mass[keep], path


def read_case(run, donor, region):
    folder = run / donor
    gy = nib.load(folder / "native_gyral.nii.gz")
    brod = nib.load(folder / "native_brodmann.nii.gz")
    image = brod if region == "A12_R" else gy
    codes = sum(DEFINITIONS[region].values(), ())
    vox = np.nonzero(np.isin(np.asarray(image.dataobj, dtype=np.int16), codes))
    world = nib.affines.apply_affine(image.affine, np.column_stack(vox))
    lo = np.floor((world.min(0) - 10) / SPACING) * SPACING
    hi = np.ceil((world.max(0) + 10) / SPACING) * SPACING
    affine = np.diag([SPACING, SPACING, SPACING, 1.])
    affine[:3, 3] = lo
    target = (tuple(np.rint((hi - lo) / SPACING).astype(int) + 1), affine)
    source = nib.load(scan_path(ACT_ROOT, donor))
    flair = resample_from_to(source, target, order=1).get_fdata(dtype=np.float32)
    gyral = np.asarray(resample_from_to(gy, target, order=0).dataobj, dtype=np.int16)
    brodmann = np.asarray(resample_from_to(brod, target, order=0).dataobj, dtype=np.int16)
    axes = [start + SPACING * np.arange(size) for size, start in zip(target[0], lo)]
    support = np.asarray(resample_from_to(nib.load(folder / "mri_support.nii.gz"), target, order=0).dataobj, bool)
    return flair, gyral, brodmann, axes, support


def label_profile(labels, affine, codes):
    vox = np.column_stack(np.where(np.isin(np.asarray(labels.dataobj, dtype=np.int16), codes)))
    world = nib.affines.apply_affine(affine, vox)
    if not len(world):
        return None
    medial = world[world[:, 0] <= np.percentile(world[:, 0], 25)]
    return {"centroid_ras_mm": world.mean(0).tolist(),
            "medial_quartile_centroid_ras_mm": medial.mean(0).tolist(),
            "bounds_ras_mm": np.vstack([world.min(0), world.max(0)]).tolist(),
            "voxel_count": len(world)}


def landmark_domains(folder, slab):
    image = nib.load(folder / "native_gyral.nii.gz")
    landmarks = {name: label_profile(image, image.affine, codes) for name, codes in
                 {"LGN": (174,), "anterior commissure": (222,), "corpus callosum": (223,)}.items()}
    # The warped volumes are oblique. Make an axial-RAS local lattice for
    # computing the acquisition-rule coronal area, preserving native mm.
    lgn = np.asarray(landmarks["LGN"]["bounds_ras_mm"])
    low = (np.floor(lgn[0] / SPACING) - 2) * SPACING
    high = (np.ceil(lgn[1] / SPACING) + 2) * SPACING
    affine = np.diag([SPACING] * 3 + [1.])
    affine[:3, 3] = low
    grid = np.asarray(resample_from_to(image, (tuple(np.rint((high-low)/SPACING).astype(int)+1), affine),
                                       order=0).dataobj, dtype=np.int16)
    landmarks["LGN anterior appearance"] = locate_landmark(grid, affine, slab["landmark"])
    prior = build_slab_prior(landmarks["LGN anterior appearance"], slab)
    ac = landmarks["anterior commissure"]["medial_quartile_centroid_ras_mm"][1]
    cc = landmarks["corpus callosum"]["bounds_ras_mm"][1][1]
    return {"status": "atlas-transferred proposals in native RAS mm",
            "landmarks": landmarks, "MTG_lgn_rule": prior,
            "DLPFC_diagnostic_ac_y_mm": [ac - 4, ac + 4],
            "DLPFC_anterior_cc_y_mm": [cc, cc + 8]}


def native_features(flair, labels, brod, region, white_codes, donor):
    if region == "A12_R":
        # Restrict propagated formation/EC to observed MRI tissue. The resulting
        # measures retain the atlas anatomical label provenance.
        hip = np.isin(brod, HIP)
        ec = np.isin(brod, EC)
        reference = flair[ndi.binary_erosion(hip)]
        low, high = np.percentile(reference, [2, 98])
        soft = expit((flair - low) / max((high - low) / 6, 1))
        mass = [hip * soft]
        if donor.endswith("043"):
            mass.append(ec * soft)
        return np.stack(mass, axis=-1), {"model": "propagated anatomy weighted by native FLAIR",
                                           "formation_flair_p02_p98": [float(low), float(high)]}

    gray = np.isin(labels, sum(DEFINITIONS[region].values(), ()))
    local = ndi.distance_transform_edt(~gray, sampling=SPACING) <= 6
    white = np.isin(labels, white_codes) & local
    # Fit an intensity likelihood to interior seeds. Smooth multiplicative
    # intensity variation by using a local log-intensity contrast.
    log_image = np.log1p(np.maximum(flair, 0))
    contrast = log_image - ndi.gaussian_filter(log_image, sigma=3 / SPACING)
    interiors = [ndi.binary_erosion(tissue) for tissue in (gray, white)]
    if not all(mask.any() for mask in interiors):
        raise ValueError(f"{donor} {region}: transferred cortical or white-matter seed is empty")
    center = [float(np.median(contrast[mask])) for mask in interiors]
    gap = center[0] - center[1]
    scale = max(abs(gap) / 2, 0.015)
    probability = expit(np.sign(gap) * (contrast - np.mean(center)) / scale)
    support = (gray | white) & (flair > 0)
    return np.stack([probability * support, (1 - probability) * support], axis=-1), {
        "model": "native FLAIR local contrast likelihood, initialized from warped tissue labels",
        "gray_white_contrast_medians": center, "logistic_scale": scale, "support_margin_mm": 6,
        "gray_white_seed_voxels": [int(mask.sum()) for mask in interiors],
    }


def measures(features, axes, indices, step):
    values = []
    for j in indices:
        grid = features[::step, j, ::step]
        i, k = np.nonzero(grid.sum(-1) > 0)
        values.append((np.column_stack([axes[0][::step][i], axes[2][::step][k]]),
                       grid[i, k] * (SPACING * step)**2))
    return values


def fit_case(run, donor, region):
    config = yaml.safe_load(Path("configs/project_config.yaml").read_text())["qnp_section_defaults"]["atlas_scan"]
    folder = run / donor
    output = folder / region
    output.mkdir(exist_ok=True)
    domains = landmark_domains(folder, config["stacking"]["landmark_slab"])
    write(folder / "acquisition_domains.json", domains)
    flair, gyral, brod, axes, support = read_case(run, donor, region)
    feature, representation = native_features(flair, gyral, brod, region, config["white_matter_codes"], donor)
    feature *= support[..., None]
    available = np.flatnonzero(np.any(feature > 0, axis=(0, 2, 3)))
    if not len(available):
        raise ValueError(f"{donor} {region}: transferred region has no overlap with MRI tissue support")
    prior = None
    if region == "MTG":
        prior = sorted(domains["MTG_lgn_rule"]["search_interval"]["y_mm"])
    if region == "DLPFC":
        prior = [domains["DLPFC_diagnostic_ac_y_mm"][0], domains["DLPFC_anterior_cc_y_mm"][1]]
    # Scan the full usable AP extent at coarse spacing, keeping a separate
    # acquisition-constrained comparison. Run fresh searches at fine depth.
    indices = available[::4]
    model = {**config["stacking"]["search"], "steps": 65}
    coarse = measures(feature, axes, indices, 2)
    stains = {"MTG": ("NEUN", "LFB"), "DLPFC": ("LFB",),
              "A12_R": ("AT", "GFAP")}[region]
    rows = {}
    fine_profiles = {}
    for stain in stains:
        x, nu, path = section(donor, region, stain, False)
        if region == "DLPFC":
            x, nu, compression = compress(x, nu, 1.0)
            np.savez_compressed(output / "lfb_joint_1mm.npz", X=x, nu_Sub=nu)
            write(output / "lfb_joint_1mm.json", compression)
        scorer = make_scorer(x, nu, (2, 1))
        fits = search_depths(scorer, coarse, model, chunk=4)
        profile = [float(r[0][0]) for r in fits]
        candidate_y = distinct_minima(axes[1][indices], profile, 2, 6)
        if prior:
            inside = (axes[1][indices] >= prior[0]) & (axes[1][indices] <= prior[1])
            if np.any(inside):
                candidate_y.append(float(axes[1][indices][np.flatnonzero(inside)[np.argmin(np.asarray(profile)[inside])]]))
        if region == "DLPFC":
            for name in ("DLPFC_diagnostic_ac_y_mm", "DLPFC_anterior_cc_y_mm"):
                low, high = domains[name]
                constrained = np.flatnonzero((axes[1][indices] >= low) & (axes[1][indices] <= high))
                if len(constrained):
                    candidate_y.append(float(axes[1][indices][constrained[np.argmin(np.asarray(profile)[constrained])]]))
        fine_index = available[np.any(np.abs(axes[1][available, None] - candidate_y) <= 3.3, axis=1)]
        x_full, nu_full, source = section(donor, region, stain, True)
        score = make_scorer(x_full, nu_full, (2, 1, 0.5))
        fine = search_depths(score, measures(feature, axes, fine_index, 1),
                             config["stacking"]["search"], chunk=2)
        records = [{"y_mm": float(axes[1][i]), "score": float(r[0][0]), "pose": r[0][1].as_dict(),
                    "best_by_flip": {str(flip): next((float(s) for s, p in r if p.flip == flip), None)
                                     for flip in (False, True)}}
                   for i, r in zip(fine_index, fine)]
        if not records:
            raise ValueError(f"{donor} {region} {stain}: no valid MRI cut-face candidates")
        rows[stain] = {"coarse_source": str(path), "fine_source": str(source),
                       "coarse_profile": [[float(axes[1][j]), s] for j, s in zip(indices, profile)],
                       "fine_candidates": records, "best": min(records, key=lambda r: r["score"])}
        fine_profiles[stain] = {r["y_mm"]: r["score"] for r in records}
        print(donor, region, stain, rows[stain]["best"], flush=True)
    shared_planes = set.intersection(*(set(profile) for profile in fine_profiles.values()))
    delta = noise_delta(fine_profiles) if len(stains) > 1 and shared_planes else None
    if delta and delta.get("delta") is not None:
        for stain in stains:
            rows[stain]["score_window"] = window(fine_profiles[stain], delta["delta"], SPACING)
    write(output / "candidates.json", {
        "donor": donor, "region": region, "stains": rows, "prior_y_mm": prior,
        "mri_representation": representation, "noise_delta": delta,
        "acceptance": "unresolved", "cortical_provenance": "conditional on the A7/A02 hemisphere crosswalk",
    })
    np.savez_compressed(output / "cut_faces.npz", flair=flair, gyral=gyral, brodmann=brod,
                        x=axes[0], y=axes[1], z=axes[2], features=feature.astype(np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--donor", choices=DONORS, required=True)
    parser.add_argument("--region", choices=tuple(DEFINITIONS), required=True)
    args = parser.parse_args()
    fit_case(args.output_dir, args.donor, args.region)


if __name__ == "__main__":
    main()
