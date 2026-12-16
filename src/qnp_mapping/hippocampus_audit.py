"""Compression endpoint checks of the hippocampal joint measures (formerly ``qnp_hippocampus_stage1_audit.py``).
"""

from __future__ import annotations

import json

import numpy as np
import torch



def endpoints(x, nu, archives, device):
    """Re-evaluate the same Gaussian IV norm at fixed endpoints in float64."""
    active = nu.sum(axis=0) > 0
    as_double = lambda values: torch.as_tensor(np.ascontiguousarray(values), dtype=torch.float64, device=device)
    origin = x.mean(axis=0)
    x, nu = as_double(x - origin), as_double(nu[:, active])

    def inner(a, u, b, v, sigma):
        return sum(float(((torch.exp(-torch.cdist(rows, b, compute_mode="use_mm_for_euclid_dist").square()
                                     / sigma**2) @ v) * weights).sum())
                   for rows, weights in zip(a.split(768), u.split(768)))

    self_terms = {}
    rows = {}
    for tag, archive in archives.items():
        meta = json.loads(str(archive["metadata_json"]))
        sigma = meta["approximation_gaussian_exp_minus_d2_over_sigma2_mm"]
        if meta["status"] == "exact_native_solution":
            rows[tag] = {"start_iv_squared": 0., "end_iv_squared": 0., "verified": True, "exact_native": True}
            continue
        if sigma not in self_terms:
            self_terms[sigma] = inner(x, nu, x, nu, sigma)
        reference = self_terms[sigma]
        scores = []
        for coords, masses in (("X_initial", "nu_initial"), ("X", "nu")):
            z, w = as_double(archive[coords] - origin), as_double(archive[masses][:, active])
            scores.append(inner(z, w, z, w, sigma) - 2 * inner(z, w, x, nu, sigma) + reference)
        rows[tag] = {"start_iv_squared": scores[0], "end_iv_squared": scores[1], "reference_self": reference,
                     "verified": bool(-1e-10 <= scores[1] <= scores[0] + 1e-10)}
    return rows


