"""Registration-ready appearance/annotation measures on the reviewed hippocampal crops
(formerly ``reconcile_qnp_hippocampus.py``).
"""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from dense_image_utils import _aggregate_by_block
from qnp_mapping.hippocampus_preparation import DERIVATIVES, QC_ROOT
from preprocess.particle_approximation import optimize_particles
from preprocess.qnp_hippocampus import SUBFIELDS
from preprocess.qnp_particles import downsample_factor_for, optical_density, pixel_affine
from section_mapping.measures import compression_sigma, grid_initialization

OUTPUT = DERIVATIVES / "stage1"
QC = QC_ROOT / "stage1"
SCALES = (1., .5, .25)
REFERENCE_MM = .125
CLUSTERS = 4
PILOT_PREFIX = "H20.33.034-A12-"


def fit_appearance(rgb, mask, background):
    """Fit a section-local K-means law to all three unstandardized RGB OD channels."""
    from sklearn.cluster import KMeans

    od, _ = optical_density(rgb, background_rgb=background)
    values = np.ascontiguousarray(od[mask], dtype=np.float32)
    size = min(100_000, len(values))
    sample = values[np.random.default_rng(0).choice(len(values), size=size, replace=False)]
    model = KMeans(n_clusters=CLUSTERS, init="k-means++", n_init=10, random_state=0, algorithm="lloyd").fit(sample)
    labels = np.zeros(mask.shape, np.uint8)
    labels[mask] = model.predict(values) + 1
    return labels, model.cluster_centers_, size


def indexed_reference(labels, px_mm, channels, bin_mm):
    """Use MTG block-center aggregation with hard pixel labels and area weights."""
    area = float(np.prod(px_mm))
    selected = labels > 0
    coordinates = np.column_stack([*np.nonzero(selected), np.zeros(selected.sum(), dtype=int)])
    values = labels[selected] - 1
    factor = downsample_factor_for(px_mm, bin_mm)
    X, groups, _, _ = _aggregate_by_block(coordinates, values, (*labels.shape, 1), pixel_affine(px_mm), factor,
                                          "affine_world", "block_center", area)
    masses = np.bincount(groups * channels + values, minlength=len(X) * channels).reshape(-1, channels) * area
    return X, masses, (factor * np.asarray(px_mm)).tolist()


def joint(X, nu, output, meta, device, scales=SCALES):
    """The MTG grid initializer followed by its production joint XY/weighted-feature fit."""
    output.mkdir(parents=True, exist_ok=True)
    active = nu.sum(axis=0) > 0
    X = np.asarray(X, dtype=np.float64)
    center = X[:, :2].mean(axis=0)
    for scale in scales:
        archive = output / f"joint_{scale:g}mm.npz"
        if archive.exists():
            continue
        Z0, masses = grid_initialization(X, nu[:, active], scale)
        order = np.lexsort((X[:, 1], X[:, 0]))
        exact_native = (len(Z0) == len(X) and np.allclose(Z0, X[order, :2], atol=1e-10, rtol=0)
                        and np.allclose(masses, nu[order][:, active], atol=1e-12, rtol=0))
        sigma = compression_sigma(scale)
        initial = np.column_stack([Z0, np.zeros(len(Z0))])
        offset = np.r_[center, 0.]
        if exact_native:
            # Native samples already realize the global zero-distance optimum.
            positions, fitted = initial, masses
            history, iterations, seconds, self_norm = [0., 0.], 0, 0., None
        else:
            fit = optimize_particles(X - offset, nu[:, active], initial - offset, masses, sigma_mm=sigma,
                                     optimize_positions=True, outer_steps=30, max_pairs=125_000_000 if device != "cpu" else 16_000_000,
                                     device=device, precision="float32" if device != "cpu" else "float64")
            positions, fitted = fit.X + offset, fit.nu
            history, iterations, seconds, self_norm = fit.objective_history, fit.iterations, fit.seconds, fit.reference_self_norm
        nu0 = np.zeros((len(initial), nu.shape[1]))
        nu_final = np.zeros_like(nu0)
        nu0[:, active], nu_final[:, active] = masses, fitted
        weights = nu_final.sum(axis=1)
        p = np.divide(nu_final, weights[:, None], out=np.zeros_like(nu_final), where=weights[:, None] > 0)
        movement = np.linalg.norm(initial[:, :2] - positions[:, :2], axis=1)
        report = {**meta, "nominal_grid_spacing_mm": scale, "approximation_gaussian_exp_minus_d2_over_sigma2_mm": sigma,
                  "backend": "preprocess.particle_approximation.optimize_particles", "device": device,
                  "optimizer": "L-BFGS strong Wolfe, 30 outer steps, max_iter=10, max_eval=10, history_size=3",
                  "status": "exact_native_solution" if exact_native else "jointly_optimized",
                  "lbfgs_iterations": iterations, "seconds": seconds, "objective_history": history,
                  "reference_self_norm": self_norm, "reference_particles": len(X), "particles": len(positions),
                  "compression_ratio_vs_reference": len(X) / len(positions),
                  "native_to_particle_ratio": meta["native_particles"] / len(positions),
                  "reference_feature_mass_mm2": nu.sum(0).tolist(), "initial_feature_mass_mm2": nu0.sum(0).tolist(),
                  "final_feature_mass_mm2": nu_final.sum(0).tolist(), "max_displacement_mm": float(movement.max()),
                  "median_displacement_mm": float(np.median(movement))}
        temporary = archive.with_suffix(".part.npz")
        np.savez_compressed(temporary, X=positions, X_initial=initial, nu=nu_final, nu_initial=nu0, w=weights, p=p,
                            feature_names=meta["feature_names"], displacement_mm=movement, metadata_json=json.dumps(report))
        temporary.replace(archive)
        print(f"{output.parent.name}/{output.name} {scale:g} mm: {len(X)} -> {len(positions)}, "
              f"{history[0]:.5g} -> {history[-1]:.5g}, {seconds:.2f} s", flush=True)


def sections(device, subset, *, derivatives=DERIVATIVES, output=OUTPUT):
    records = json.loads((derivatives / "section_manifest.json").read_text())
    crops = [(record, crop) for record in records for crop in record["crops"] if crop["hemisphere"]]
    crops.sort(key=lambda pair: (not (pair[1]["id"].startswith(PILOT_PREFIX) and pair[1]["hemisphere"] == "L"),
                                 pair[0]["stain"] != "NEUN", pair[1]["id"]))
    for record, crop in crops:
        identifier = crop["id"]
        if subset and identifier not in subset:
            continue
        source = derivatives / record["donor"] / record["public_section_identifier"]
        destination = output / "sections" / identifier
        destination.mkdir(parents=True, exist_ok=True)
        with np.load(source / f"{identifier}_maps.npz") as maps:
            tissue, annotations, names = maps["mask"], maps["annotation_masks"], list(maps["annotation_names"])
        indexed = destination / "native_features.npz"
        px = crop["pixel_size_mm_rc"]
        halo = np.zeros(tissue.shape, np.uint8)
        availability = [f"{field}-{crop['hemisphere']}" in names for field in SUBFIELDS]
        union = annotations.sum(axis=0)
        for plane, name in zip(annotations, names):
            halo[plane & tissue & (union == 1)] = SUBFIELDS.index(name.split("-")[0]) + 1
        if indexed.exists():
            with np.load(indexed) as native:
                appearance = native["appearance_labels"]
        else:
            with Image.open(source / f"{identifier}.png") as image:
                appearance, centers, sample = fit_appearance(np.asarray(image), tissue, record["background_rgb"])
            np.savez_compressed(indexed, appearance_labels=appearance, appearance_centers_od_rgb=centers,
                                pixel_to_mm=pixel_affine(px), pixel_area_mm2=np.prod(px), tissue=tissue,
                                halo_labels=halo, halo_available=availability, halo_names=SUBFIELDS,
                                halo_union=union > 0, halo_conflict=union > 1,
                                background_rgb=record["background_rgb"], kmeans_fit_pixels=sample,
                                source_crop=str(source / f"{identifier}.png"),
                                source_crop_manifest=json.dumps(crop))
        for name, labels, names in (("appearance", appearance, [f"cluster_{i}" for i in range(1, CLUSTERS + 1)]),
                                     ("halo", halo, [f"{f}-{crop['hemisphere']}" for f in SUBFIELDS])):
            if not labels.any():
                continue
            if all((destination / name / f"joint_{h:g}mm.npz").exists() for h in SCALES):
                continue
            X, nu, reference_px = indexed_reference(labels, px, len(names), REFERENCE_MM)
            joint(X, nu, destination / name, {
                "feature_names": names, "native_particles": int((labels > 0).sum()),
                "reference_mm_rc": reference_px, "native_pixel_area_mm2": float(np.prod(px)),
                "reference": "mass-preserving 0.125 mm block centers from indexed native pyramid pixels",
                "coordinate_space": "native crop XY mm, y down, planar z=0 for array compatibility",
            }, device)


