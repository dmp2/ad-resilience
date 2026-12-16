"""Hippocampal section measures as loaded for mapping (``section_inputs``, ``loaded``; formerly
``qnp_hippocampus_stage1_qc.py``).
"""

from __future__ import annotations

import json

import numpy as np
from PIL import Image

from qnp_mapping.hippocampus_measures import OUTPUT



def loaded(path):
    with np.load(path) as data:
        return dict(data)


def section_inputs(identifier, *, particles=OUTPUT):
    product = particles / "sections" / identifier
    native = loaded(product / "native_features.npz")
    crop = json.loads(str(native["source_crop_manifest"]))
    with Image.open(str(native["source_crop"])) as image:
        rgb = np.asarray(image)
    historic = loaded(str(native["source_crop"]).removesuffix(".png") + "_maps.npz")
    return native, crop, rgb, historic


