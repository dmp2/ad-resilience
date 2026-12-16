#!/usr/bin/env python3
"""Inspect ACT postmortem FLAIR headers and make orthogonal native-RAS review sheets."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.processing import resample_to_output

ACT_ROOT = Path("data/raw/sea-ad/act_423_antemortem_postmortem_sea_ad/ACT_423")
DONORS = ("H20.33.034", "H20.33.043")


def scan_path(root, donor):
    return root / f"{donor}_99" / f"{donor}_99_FLAIR.nii"


def inspect(path, output):
    image = nib.load(path)
    data = np.asarray(image.dataobj, dtype=np.float32)
    valid = np.isfinite(data)
    signal = data[valid & (data > 0)]
    limits = np.percentile(signal, [1, 99.5])
    native = resample_to_output(image, voxel_sizes=(0.8,) * 3, order=1)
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
    fig.suptitle(f"{path.parent.name} FLAIR · native scanner RAS · 0.8 mm review reslice")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ACT_ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--donor", action="append", help="Repeat for multiple donors")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for donor in args.donor or DONORS:
        inspect(scan_path(args.input_dir, donor), args.output_dir)


if __name__ == "__main__":
    main()
