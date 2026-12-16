"""Donor-native MRI as an anatomical reference: preparation, label transfer, transport and cut faces.

A donor MRI reference is prepared once per scan, independently of any specimen:

``inspect``    header record and orthogonal native-RAS review sheet of the acquired volume;
``support``    a coarse tissue envelope from local texture, bounded per scan and with a reviewed
               medial floor that removes container artifacts;
``register``   registration of the unilateral AHRAv2 template to the scan, which transfers the
               gyral and Brodmann labels into the scan.  The estimator is ANTs (shape-distance
               affine, then masked SyN; :mod:`section_mapping.ants_registration`, optional);
``qc``         transferred outlines on the scan, point round-trip error and envelope overlap;
``landmarks``  atlas-transferred acquisition landmarks (LGN anterior appearance, AC, CC) and the
               slab and commissural search envelopes in scanner RAS mm.

Specimen mapping then reuses the resulting labels, support and point transport
(:func:`transform_points`), and samples axis-aligned cut faces of the scan on a regular lattice
(:func:`cut_face_lattice`, :func:`mri_features`, :func:`face_measures`).  Labels on the scan are
always *atlas-transferred proposals*; only the acquired intensity is observed.

Responsibilities are kept apart: preparing the reference volumes (here, nibabel only),
estimating the transformation (``register``, the backend named in ``registration.json``),
applying saved transformations to labels and points (:func:`transform_points`, dispatching on
that record's ``backend``; records without the field are ANTs) and composing graph paths
(:mod:`section_mapping.transform_graph`, via :func:`registration_resolver`).  Only point
transport, registration and transfer QC need the backend; everything downstream reads saved
labels, cut faces and mapped coordinates.  Coordinates are scanner RAS mm.
"""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import nibabel as nib
import numpy as np
from nibabel.processing import resample_from_to, resample_to_output
from scipy import ndimage as ndi
from scipy.special import expit

from section_mapping.atlas import build_slab_prior, locate_landmark, voxel_labels
QC_COLORS = ("#ec7936", "#3889ac", "#79a76c", "#bc69b3", "#e7c54f", "#6e9da2")
# Transferred outlines drawn on the QC sheet: gyral MTG, MFG, SFG, LGN, AC, CC; Brodmann HF head/body/tail.
QC_GYRAL = (30, 5, 4, 174, 222, 223)
QC_BRODMANN = (60, 62, 63)
LANDMARK_CODES = {"LGN": (174,), "anterior commissure": (222,), "corpus callosum": (223,)}


def read_json(path) -> Any:
    return json.loads(Path(path).read_text())


def save_image(data, affine, path):
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, path)


# --------------------------------------------------------------------------------------
# inspect / support
# --------------------------------------------------------------------------------------

def inspect_scan(path: Path, output: Path, spacing: float = 0.8) -> dict:
    """Header record and orthogonal review sheet; nothing is modified."""
    import matplotlib.pyplot as plt

    output.mkdir(parents=True, exist_ok=True)
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    valid = np.isfinite(data)
    signal = data[valid & (data > 0)]
    limits = np.percentile(signal, [1, 99.5])
    native = resample_to_output(image, voxel_sizes=(spacing,) * 3, order=1)
    affine = native.affine
    volume = np.asarray(native.dataobj, dtype=np.float32)
    support = np.column_stack(np.where(volume > limits[0]))
    p = np.percentile(support, [2, 50, 98], axis=0)
    center = nib.affines.apply_affine(affine, p[1])
    labels = ("R", "A", "S")
    planes = ("Sagittal", "Coronal", "Axial")
    fig, axes = plt.subplots(3, 5, figsize=(15, 9), layout="constrained")
    for normal, row in enumerate(axes):
        u, v = [axis for axis in range(3) if axis != normal]
        cuts = np.percentile(support[:, normal], [10, 30, 50, 70, 90]).astype(int)
        for ax, cut in zip(row, cuts):
            face = np.take(volume, cut, axis=normal)
            extent = [
                affine[u, 3], affine[u, 3] + affine[u, u] * (volume.shape[u] - 1),
                affine[v, 3], affine[v, 3] + affine[v, v] * (volume.shape[v] - 1),
            ]
            ax.imshow(face.T, extent=extent, origin="lower", cmap="gray", vmin=limits[0], vmax=limits[1])
            point = affine[normal, 3] + affine[normal, normal] * cut
            ax.set_title(f"{planes[normal]} · {labels[normal]} {point:+.1f} mm", fontsize=9)
            ax.set_xlabel(f"{labels[u]} (mm)", fontsize=8)
            ax.set_ylabel(f"{labels[v]} (mm)", fontsize=8)
            ax.tick_params(labelsize=7)
    fig.suptitle(f"{path.parent.name} FLAIR · native scanner RAS · {spacing:g} mm review reslice")
    fig.savefig(output / f"{path.parent.name}_orthogonal.png", dpi=170)
    plt.close(fig)
    report = {
        "path": str(path),
        "shape": image.shape,
        "dtype": str(image.get_data_dtype()),
        "voxel_sizes": [float(x) for x in image.header.get_zooms()],
        "units": image.header.get_xyzt_units(),
        "orientation": nib.aff2axcodes(image.affine),
        "affine": image.affine.tolist(),
        "qform": image.get_qform().tolist(),
        "sform": image.get_sform().tolist(),
        "qform_code": int(image.header["qform_code"]),
        "sform_code": int(image.header["sform_code"]),
        "zero_fraction": float(np.mean(data == 0)),
        "nonfinite_fraction": float(np.mean(~valid)),
        "positive_signal_percentiles": dict(zip((1, 10, 50, 90, 99.5), np.percentile(signal, [1, 10, 50, 90, 99.5]))),
        "display_support_ras_mm_2_50_98pct": nib.affines.apply_affine(affine, p).tolist(),
        "display_center_ras_mm": center.tolist(),
    }
    (output / f"{path.parent.name}_header.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def tissue_envelope(scan: Path, output: Path, bounds_mm: Sequence[Sequence[float]],
                    medial_floor: Sequence[float], *, texture_threshold: float = 4300.,
                    display_range: Sequence[float] = (14000, 105000), title: str = "") -> np.ndarray:
    """Coarse 1 mm FLAIR tissue envelope from local texture (``mri_support.nii.gz``).

    ``bounds_mm`` [[x, y, z] low, high] crops the scan.  ``medial_floor`` (a, b, y0) keeps
    x >= a + b (y - y0): the reviewed floor that removes medial container pegs and streaks.
    """
    import matplotlib.pyplot as plt

    low, hi = np.array(bounds_mm)
    a = np.eye(4)
    a[:3, 3] = low
    src = nib.load(scan)
    img = resample_from_to(src, (tuple(hi - low + 1), a), order=1)
    d = img.get_fdata(dtype=np.float32)
    smooth = ndi.gaussian_filter(d, 1.)
    res = smooth - ndi.gaussian_filter(d, 3)
    texture = np.sqrt(ndi.gaussian_filter(res**2, 1.8))
    x, y, z = np.ogrid[low[0]:hi[0] + 1, low[1]:hi[1] + 1, low[2]:hi[2] + 1]
    intercept, slope, y0 = medial_floor
    allowed = x >= intercept + slope * (y - y0)
    mask = ndi.binary_closing((texture > texture_threshold) & allowed, iterations=3)
    groups, _ = ndi.label(mask)
    mask = groups == np.argmax(np.bincount(groups.flatten())[1:]) + 1
    mask = np.stack([ndi.binary_fill_holes(mask[:, j, :]) for j in range(mask.shape[1])], axis=1)
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask, iterations=2))
    mask = ndi.binary_erosion(mask, iterations=2)
    fig, axs = plt.subplots(3, 6, figsize=(15, 8), layout='constrained')
    for axis, row in enumerate(axs):
        cuts = np.percentile(np.where(mask)[axis], [7, 22, 37, 53, 68, 85]).astype(int)
        u, v = [i for i in range(3) if i != axis]
        for ax, j in zip(row, cuts):
            ax.imshow(np.take(d, j, axis=axis).T, origin='lower', cmap='gray', vmin=display_range[0],
                      vmax=display_range[1], extent=[low[u], hi[u], low[v], hi[v]])
            if np.take(mask, j, axis=axis).any():
                ax.contour(np.arange(low[u], hi[u] + 1), np.arange(low[v], hi[v] + 1), np.take(mask, j, axis=axis).T,
                           [0.5], colors=['#ffad41'], linewidths=.7)
            ax.set_title(f"{'RAS'[axis]} {low[axis] + j} mm")
    fig.suptitle(f'{title} · FLAIR-derived initialization envelope · native scanner RAS')
    output.mkdir(parents=True, exist_ok=True)
    fig.savefig(output / 'mri_support_qc.png', dpi=125)
    plt.close(fig)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), a), output / 'mri_support.nii.gz')
    print(title, np.sum(mask), np.stack(np.where(mask)).min(1) + low, np.stack(np.where(mask)).max(1) + low)
    return mask


# --------------------------------------------------------------------------------------
# register (AHRAv2 -> scan)
# --------------------------------------------------------------------------------------

def _mri_volume(image, mask, output, name):
    """Write soft outer distance, masked intensity and mask on the same bounded grid; return paths."""
    spacing = image.header.get_zooms()[:3]
    distance = ndi.distance_transform_edt(mask, sampling=spacing)
    distance -= ndi.distance_transform_edt(~mask, sampling=spacing)
    soft = np.clip(distance / 12, -1, 1).astype(np.float32)
    raw = image.get_fdata(dtype=np.float32)
    low, high = np.percentile(raw[mask], [1, 99])
    values = (np.clip((raw - low) / (high - low), 0, 1) * mask).astype(np.float32)
    result = {}
    for key, data in (("shape", soft), ("intensity", values), ("mask", mask.astype(np.uint8))):
        path = output / f"{name}_{key}.nii.gz"
        save_image(data, image.affine, path)
        result[key] = path
    return result


def _hindbrain_codes(terminology):
    names = {"cerebellum", "hindbrain", "pons", "medulla oblongata", "midbrain"}
    with terminology.open(newline="") as handle:
        return {code for row in csv.DictReader(handle) if row["name"] in names
                for code in ast.literal_eval(row["descendant_annotation_values"])}


def register_atlas(scan: Path, atlas: Path, output: Path, initial_pose: Mapping[str, Any], *,
                   donor: str, side: str = "R", template_crop: Sequence[Sequence[int]] = ((83, 184), (19, 217), (20, 165))):
    """Unilateral AHRAv2 -> scan registration; writes ``native_{gyral,brodmann}.nii.gz``.

    ``initial_pose`` {pitch_deg, shift_mm}: the coarse manual atlas-to-native pose from the
    orthogonal QC.  Requires ``mri_support.nii.gz`` in ``output``.  Estimation and label warping
    use ANTs (optional dependency, :mod:`section_mapping.ants_registration`).
    """
    from scipy.spatial.transform import Rotation

    from section_mapping import ants_registration

    if side != "R":
        raise ValueError("Only the right-hemisphere template crop is configured")
    ants_registration.load()  # fail before writing anything if the backend is missing
    output.mkdir(parents=True, exist_ok=True)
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

    geom = geom.slicer[tuple(slice(*bounds) for bounds in template_crop)]
    sampled = resample_from_to(nib.load(labels["gyral"]), geom, order=0)
    excluded = _hindbrain_codes(atlas / "ahrav2_homba_terminology_2025.csv")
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
    atlas_volumes = _mri_volume(geom, mask, output, "atlas")

    support = nib.load(output / "mri_support.nii.gz")
    mri = resample_from_to(nib.load(scan), support, order=1)
    native_volumes = _mri_volume(mri, np.asarray(support.dataobj, dtype=bool), output, "flair")
    seed_file = output / "initial_atlas_to_native.mat"
    seed = np.eye(4)
    seed[:3, :3] = Rotation.from_euler("x", initial_pose["pitch_deg"], degrees=True).as_matrix()
    seed[:3, 3] = initial_pose["shift_mm"]
    ants_registration.write_seed(seed, seed_file)
    reg = ants_registration.estimate(atlas_volumes, native_volumes, seed_file, output)
    for family, path in labels.items():
        ants_registration.apply_to_labels(scan, path, reg["invtransforms"], output / f"native_{family}.nii.gz")
    record = {
        "donor": donor, "side": side, "flair": str(scan), "atlas": str(template_path),
        "backend": "ants",
        "method": "ANTs shape-distance affine, masked SyN with FLAIR/T1 Mattes and shape term",
        "initial_atlas_to_native_ras": seed.tolist(),
        "atlas_to_native_image_transform_list": [Path(p).name for p in reg["invtransforms"]],
        "native_to_atlas_image_transform_list": [Path(p).name for p in reg["fwdtransforms"]],
        "point_coordinate_convention": "ANTs physical LPS mm, opposite image-warp direction",
        "anatomical_acceptance": "unresolved pending landmark and transferred region QC",
    }
    (output / "registration.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def transform_points(folder: Path, points, to_atlas: bool = True) -> np.ndarray:
    """Scanner-RAS points -> atlas RAS (``to_atlas``) or back, through the reference's saved transforms.

    Dispatches on ``registration.json``'s ``backend`` (default ``ants``: the records written
    before the field existed).  Only this call and registration need the backend installed.
    """
    record = read_json(folder / "registration.json")
    backend = record.get("backend", "ants")
    if backend != "ants":
        raise ValueError(f"{folder}: no point transport for registration backend {backend!r}")
    from section_mapping import ants_registration

    return ants_registration.apply_to_points(folder, record, points, to_atlas)


def require_transport(folder: Path) -> None:
    """Raise now (not after partial outputs) if the reference's point transport is unavailable."""
    if read_json(folder / "registration.json").get("backend", "ants") == "ants":
        from section_mapping import ants_registration

        ants_registration.load()


def registration_resolver(folder: Path, to_atlas: bool = True):
    """:func:`section_mapping.transform_graph.compose` resolver for a saved reference registration edge."""
    return lambda edge: (lambda points: transform_points(folder, points, to_atlas))


# --------------------------------------------------------------------------------------
# qc / landmarks
# --------------------------------------------------------------------------------------

def transfer_qc(folder: Path, scan: Path, donor: str, write) -> dict:
    """Transferred outlines on the scan, point round trip and envelope overlap (needs point transport)."""
    import matplotlib.pyplot as plt

    require_transport(folder)
    flair = nib.load(scan)
    gy = nib.load(folder / "native_gyral.nii.gz")
    brod = nib.load(folder / "native_brodmann.nii.gz")
    gvalues = np.asarray(gy.dataobj, dtype=np.int16)
    vox = np.array(np.nonzero(gvalues > 0)).T[::16]
    points = nib.affines.apply_affine(gy.affine, vox)
    low = np.floor(points.min(0)) - 8
    high = np.ceil(points.max(0)) + 8
    affine = np.eye(4)
    affine[:3, 3] = low
    native = (tuple((high - low + 1).astype(int)), affine)
    axes = [np.arange(size) + origin for size, origin in zip(native[0], low)]
    intensity = resample_from_to(flair, native, order=1).get_fdata(dtype=np.float32)
    gyral = np.asarray(resample_from_to(gy, native, order=0).dataobj, dtype=np.int16)
    brodmann = np.asarray(resample_from_to(brod, native, order=0).dataobj, dtype=np.int16)
    cuts = np.percentile(points, [12, 27, 42, 57, 72, 87], axis=0)
    vmin, vmax = np.percentile(intensity[gyral > 0], [1, 99.5])
    fig, panels = plt.subplots(3, 6, figsize=(18, 10), layout="constrained")
    for axis, row in enumerate(panels):
        u, v = [i for i in range(3) if i != axis]
        for ax, cut in zip(row, cuts[:, axis]):
            i = np.argmin(np.abs(axes[axis] - cut))
            ax.imshow(np.take(intensity, i, axis=axis).T, cmap="gray", origin="lower",
                      extent=[axes[u][0], axes[u][-1], axes[v][0], axes[v][-1]], vmin=vmin, vmax=vmax)
            g = np.take(gyral, i, axis=axis)
            b = np.take(brodmann, i, axis=axis)
            for mask, color in [(g > 0, "#e7e3aa"), *[(g == code, color) for code, color in zip(QC_GYRAL, QC_COLORS)],
                                *[(b == code, color) for code, color in zip(QC_BRODMANN, QC_COLORS[2:])]]:
                if np.any(mask):
                    ax.contour(axes[u], axes[v], mask.T, [.5], colors=[color], linewidths=.65)
            normal = "RAS"[axis]
            ax.set(title=f"{normal} {axes[axis][i]:+.0f} mm", xlabel=f"{'RAS'[u]} (mm)", ylabel=f"{'RAS'[v]} (mm)")
            ax.tick_params(labelsize=7)
    fig.suptitle(f"{donor} · FLAIR in native scanner RAS\nAHRAv2-transferred outlines: MTG, MFG/SFG, LGN, AC, CC and hippocampal head/body/tail", fontsize=15)
    fig.savefig(folder / "atlas_transfer_qc.png", dpi=150)
    plt.close(fig)
    sample = points[::max(1, len(points) // 500)]
    atlas_points = transform_points(folder, sample)
    recovery = transform_points(folder, atlas_points, to_atlas=False)
    d = np.linalg.norm(sample - recovery, axis=1)
    support = np.asarray(resample_from_to(nib.load(folder / "mri_support.nii.gz"), native, order=0).dataobj, bool)
    template_mask = gyral > 0
    cerebral = template_mask & (np.abs(intensity) > 0)
    overlap = support & cerebral
    record = {"count": len(sample),
              "round_trip_mm_median_p95_max": [float(np.median(d)), float(np.percentile(d, 95)), float(d.max())],
              "support_dice": float(2 * overlap.sum() / (support.sum() + cerebral.sum())),
              "roi_support_fraction": {name: float(support[labels].mean())
                                       for name, labels in {"MTG": gyral == 30, "MFG": gyral == 5,
                                                            "SFG": gyral == 4, "LGN": gyral == 174,
                                                            "hippocampal formation": np.isin(brodmann, (60, 62, 63))}.items()
                                       if np.any(labels)}}
    write(folder / "point_transport_qc.json", record)
    return record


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


def landmark_domains(folder: Path, slab: Mapping[str, Any], spacing: float = 0.8) -> dict:
    """Transferred acquisition landmarks and the slab / commissural envelopes (scanner RAS mm)."""
    image = nib.load(folder / "native_gyral.nii.gz")
    landmarks = {name: label_profile(image, image.affine, codes) for name, codes in LANDMARK_CODES.items()}
    # The warped volumes are oblique. Make an axial-RAS local lattice for
    # computing the acquisition-rule coronal area, preserving native mm.
    lgn = np.asarray(landmarks["LGN"]["bounds_ras_mm"])
    low = (np.floor(lgn[0] / spacing) - 2) * spacing
    high = (np.ceil(lgn[1] / spacing) + 2) * spacing
    affine = np.diag([spacing] * 3 + [1.])
    affine[:3, 3] = low
    grid = np.asarray(resample_from_to(image, (tuple(np.rint((high - low) / spacing).astype(int) + 1), affine),
                                       order=0).dataobj, dtype=np.int16)
    landmarks["LGN anterior appearance"] = locate_landmark(grid, affine, slab["landmark"])
    prior = build_slab_prior(landmarks["LGN anterior appearance"], slab)
    ac = landmarks["anterior commissure"]["medial_quartile_centroid_ras_mm"][1]
    cc = landmarks["corpus callosum"]["bounds_ras_mm"][1][1]
    return {"status": "atlas-transferred proposals in native RAS mm",
            "landmarks": landmarks, "MTG_lgn_rule": prior,
            "DLPFC_diagnostic_ac_y_mm": [ac - 4, ac + 4],
            "DLPFC_anterior_cc_y_mm": [cc, cc + 8]}


def landmark_qc(folder: Path, scan: Path, donor: str, slab: Mapping[str, Any], write) -> dict:
    """Transferred landmark proposals on sagittal FLAIR faces; writes ``acquisition_domains.json``."""
    import matplotlib.pyplot as plt

    domains = landmark_domains(folder, slab)
    write(folder / "acquisition_domains.json", domains)
    image = nib.load(scan)
    labels = nib.load(folder / "native_gyral.nii.gz")
    support = nib.load(folder / "mri_support.nii.gz")
    atlas_points = domains["landmarks"]
    fig, panels = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    descriptions = [
        ("LGN anterior appearance", "LGN and MTG slab envelope", 174,
         domains["MTG_lgn_rule"]["search_interval"]["y_mm"], QC_COLORS[0]),
        ("anterior commissure", "AC and diagnostic MFG envelope", 222,
         domains["DLPFC_diagnostic_ac_y_mm"], QC_COLORS[1]),
        ("corpus callosum", "CC and anterior frontal envelope", 223,
         domains["DLPFC_anterior_cc_y_mm"], QC_COLORS[2]),
    ]
    for ax, (name, title, code, interval, color) in zip(panels, descriptions):
        landmark = atlas_points[name]
        center = np.array(landmark["centroid_mm"] if name == "LGN anterior appearance"
                          else landmark["medial_quartile_centroid_ras_mm"])
        y, z = center[1:]
        low_y, high_y = min(y - 18, min(interval) - 7), max(y + 18, max(interval) + 7)
        if name == "corpus callosum":
            high_y = max(interval) + 8
        spacing = .8
        grid = np.diag([spacing] * 3 + [1.])
        grid[:3, 3] = [center[0], low_y, z - 24]
        shape = (1, int((high_y - low_y) / spacing) + 1, 61)
        flair = resample_from_to(image, (shape, grid), order=1).get_fdata(dtype=np.float32)[0]
        label = np.asarray(resample_from_to(labels, (shape, grid), order=0).dataobj)[0]
        tissue = np.asarray(resample_from_to(support, (shape, grid), order=0).dataobj, bool)[0]
        a_axis = low_y + spacing * np.arange(shape[1])
        s_axis = z - 24 + spacing * np.arange(shape[2])
        vmin, vmax = np.percentile(flair[tissue], (2, 99)) if tissue.any() else np.percentile(flair, (2, 99))
        ax.imshow(flair.T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax,
                  extent=(a_axis[0], a_axis[-1], s_axis[0], s_axis[-1]))
        ax.axvspan(*sorted(interval), color=color, alpha=.22)
        if (label == code).any():
            ax.contour(a_axis, s_axis, (label == code).T, [.5], colors=[color], linewidths=1.25)
        ax.scatter(y, z, s=19, facecolor=color, edgecolor="white", lw=.5)
        ax.set(title=f"{title}\nR {center[0]:+.1f} mm", xlabel="Native A (mm)", ylabel="Native S (mm)")
    fig.suptitle(f"{donor} · atlas-transferred landmark proposals on native FLAIR")
    fig.savefig(folder / "acquisition_landmarks.png", dpi=160)
    plt.close(fig)
    return domains


# --------------------------------------------------------------------------------------
# cut faces and MRI features (specimen mapping reuses these)
# --------------------------------------------------------------------------------------

def cut_face_lattice(folder: Path, scan: Path, codes: Sequence[int], family: str, spacing: float = 0.8,
                     margin: float = 10.):
    """Scan, transferred labels and support on an axis-aligned RAS lattice around ``codes``."""
    gy = nib.load(folder / "native_gyral.nii.gz")
    brod = nib.load(folder / "native_brodmann.nii.gz")
    image = brod if family == "brodmann" else gy
    vox = np.nonzero(np.isin(np.asarray(image.dataobj, dtype=np.int16), codes))
    world = nib.affines.apply_affine(image.affine, np.column_stack(vox))
    lo = np.floor((world.min(0) - margin) / spacing) * spacing
    hi = np.ceil((world.max(0) + margin) / spacing) * spacing
    affine = np.diag([spacing, spacing, spacing, 1.])
    affine[:3, 3] = lo
    target = (tuple(np.rint((hi - lo) / spacing).astype(int) + 1), affine)
    source = nib.load(scan)
    flair = resample_from_to(source, target, order=1).get_fdata(dtype=np.float32)
    gyral = np.asarray(resample_from_to(gy, target, order=0).dataobj, dtype=np.int16)
    brodmann = np.asarray(resample_from_to(brod, target, order=0).dataobj, dtype=np.int16)
    axes = [start + spacing * np.arange(size) for size, start in zip(target[0], lo)]
    support = np.asarray(resample_from_to(nib.load(folder / "mri_support.nii.gz"), target, order=0).dataobj, bool)
    return flair, gyral, brodmann, axes, support


def formation_features(flair, brodmann, channels: Sequence[Sequence[int]], reference_codes: Sequence[int]):
    """Transferred formation / EC labels weighted by a soft FLAIR tissue likelihood.

    The resulting measures keep the atlas label provenance; FLAIR only restricts them to
    observed tissue.
    """
    reference = flair[ndi.binary_erosion(np.isin(brodmann, reference_codes))]
    low, high = np.percentile(reference, [2, 98])
    soft = expit((flair - low) / max((high - low) / 6, 1))
    mass = [np.isin(brodmann, codes) * soft for codes in channels]
    return np.stack(mass, axis=-1), {"model": "propagated anatomy weighted by native FLAIR",
                                     "formation_flair_p02_p98": [float(low), float(high)]}


def gray_white_features(flair, labels, gray_codes: Sequence[int], white_codes: Sequence[int], spacing: float,
                        *, margin_mm: float = 6, name: str = ""):
    """Gray / white channels from a local FLAIR contrast likelihood seeded by transferred labels."""
    gray = np.isin(labels, gray_codes)
    local = ndi.distance_transform_edt(~gray, sampling=spacing) <= margin_mm
    white = np.isin(labels, white_codes) & local
    # Fit an intensity likelihood to interior seeds. Smooth multiplicative
    # intensity variation by using a local log-intensity contrast.
    log_image = np.log1p(np.maximum(flair, 0))
    contrast = log_image - ndi.gaussian_filter(log_image, sigma=3 / spacing)
    interiors = [ndi.binary_erosion(tissue) for tissue in (gray, white)]
    if not all(mask.any() for mask in interiors):
        raise ValueError(f"{name}: transferred cortical or white-matter seed is empty")
    center = [float(np.median(contrast[mask])) for mask in interiors]
    gap = center[0] - center[1]
    scale = max(abs(gap) / 2, 0.015)
    probability = expit(np.sign(gap) * (contrast - np.mean(center)) / scale)
    support = (gray | white) & (flair > 0)
    return np.stack([probability * support, (1 - probability) * support], axis=-1), {
        "model": "native FLAIR local contrast likelihood, initialized from warped tissue labels",
        "gray_white_contrast_medians": center, "logistic_scale": scale, "support_margin_mm": margin_mm,
        "gray_white_seed_voxels": [int(mask.sum()) for mask in interiors],
    }


def face_measures(features, axes, indices, step, spacing: float):
    """Coronal (x, z) particles of each lattice face j in ``indices``, mass = feature × pixel area."""
    values = []
    for j in indices:
        grid = features[::step, j, ::step]
        i, k = np.nonzero(grid.sum(-1) > 0)
        values.append((np.column_stack([axes[0][::step][i], axes[2][::step][k]]),
                       grid[i, k] * (spacing * step)**2))
    return values


def landing(volume: Path, points, mass, definitions: Mapping[str, Sequence[int]]) -> dict:
    """Mass fraction of mapped points on each transferred label group (QC only)."""
    image = nib.load(volume)
    label_ids = voxel_labels({"labels": np.asarray(image.dataobj, dtype=np.int16), "affine": image.affine}, points)
    total = mass.sum(1)
    fractions = {name: float(total[np.isin(label_ids, codes)].sum() / total.sum())
                 for name, codes in definitions.items()}
    fractions["outside_transferred_labels"] = float(total[label_ids == 0].sum() / total.sum())
    return fractions
