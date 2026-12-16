"""Prepare a coarse FLAIR tissue envelope for volume initialization."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
from nibabel.processing import resample_from_to
import numpy as np
from scipy import ndimage as ndi

from inspect_qnp_donor_mri import ACT_ROOT, DONORS, scan_path

BOUNDS = {
    'H20.33.034': ((-6,-141,-58),(69,48,66)),
    'H20.33.043': ((-10,-104,-55),(67,79,69)),
}
def prepare(donor, output):
    low, hi = np.array(BOUNDS[donor])
    a = np.eye(4)
    a[:3,3] = low
    src = nib.load(scan_path(ACT_ROOT, donor))
    img = resample_from_to(src, (tuple(hi-low+1),a),order=1)
    d = img.get_fdata(dtype=np.float32)
    smooth = ndi.gaussian_filter(d,1.)
    res = smooth - ndi.gaussian_filter(d,3)
    texture = np.sqrt(ndi.gaussian_filter(res**2,1.8))
    # The visible container pegs and susceptibility streaks sit medial to
    # the hemisphere. The coarse manually reviewed floor removes that strip.
    x, y, z = np.ogrid[low[0]:hi[0]+1, low[1]:hi[1]+1, low[2]:hi[2]+1]
    medial = 2.0 + .018 * (y + 55) if donor.endswith("034") else -4.5 + .025 * (y + 20)
    allowed = x >= medial
    mask = ndi.binary_closing((texture > 4300) & allowed, iterations=3)
    groups,n = ndi.label(mask)
    mask = groups == np.argmax(np.bincount(groups.flatten())[1:])+1
    mask = np.stack([ndi.binary_fill_holes(mask[:,j,:]) for j in range(mask.shape[1])],axis=1)
    mask = ndi.binary_fill_holes(ndi.binary_closing(mask,iterations=2))
    mask = ndi.binary_erosion(mask, iterations=2)
    fig, axs = plt.subplots(3,6,figsize=(15,8),layout='constrained')
    for axis,row in enumerate(axs):
        cuts = np.percentile(np.where(mask)[axis],[7,22,37,53,68,85]).astype(int)
        u,v = [i for i in range(3) if i!=axis]
        for ax,j in zip(row,cuts):
            ax.imshow(np.take(d,j,axis=axis).T, origin='lower',cmap='gray',vmin=14000,vmax=105000,
                      extent=[low[u],hi[u],low[v],hi[v]])
            if np.take(mask,j,axis=axis).any():
                ax.contour(np.arange(low[u],hi[u]+1),np.arange(low[v],hi[v]+1),np.take(mask,j,axis=axis).T,
                           [0.5],colors=['#ffad41'],linewidths=.7)
            ax.set_title(f"{'RAS'[axis]} {low[axis]+j} mm")
    fig.suptitle(f'{donor} · FLAIR-derived initialization envelope · native scanner RAS')
    out = output / donor
    out.mkdir(exist_ok=True)
    fig.savefig(out/'mri_support_qc.png',dpi=125)
    plt.close(fig)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), a),out/'mri_support.nii.gz')
    print(donor,np.sum(mask), np.stack(np.where(mask)).min(1)+low,np.stack(np.where(mask)).max(1)+low)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--donor", choices=DONORS, action="append")
    args = parser.parse_args()
    for donor in args.donor or DONORS:
        prepare(donor, args.output_dir)


if __name__ == "__main__":
    main()
