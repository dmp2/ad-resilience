"""Common metadata for regional QNP runs and their physical transforms."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from config_setup.qnp_jobs import deep_merge
from section_mapping.alignment import Similarity2D


def resolve_specimen(config: dict, job_id: str) -> dict:
    """Resolve numerical defaults, region policy and specimen inputs in that order."""
    job = config["jobs"][job_id]
    region_id = job["region"]
    region = config["regions"][region_id]
    if "review" in job or "review" in region or "review" in config.get("defaults", {}):
        raise ValueError("Provide review decisions separately from specimen and regional configuration")
    specimen = {
        **deep_merge(deep_merge(config.get("defaults", {}), region), job),
        "job_id": job_id,
    }
    if specimen.get("adapter") == "mtg":
        specimen.setdefault("legacy_job", job_id)
    return specimen


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(payload)
    Path(stream.name).replace(path)


def open_run(root: Path, specimen: dict) -> Path:
    """Create or reopen a dedicated run directory with the same resolved input record."""
    root = root.absolute()
    if root.resolve() != root:
        raise ValueError(f"Run directory must not cross a symlink: {root}")
    payload = json.dumps(specimen, allow_nan=False, indent=2, sort_keys=True) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "resolved_job.json"
    if metadata.is_symlink():
        raise ValueError(f"Run metadata must not be a symlink: {metadata}")
    if metadata.exists():
        if metadata.read_text() != payload:
            raise ValueError(f"Run already belongs to a different resolved job: {root}")
    elif any(root.iterdir()):
        raise ValueError(f"Use a new run directory or one initialized for this job: {root}")
    else:
        with metadata.open("x") as stream:
            stream.write(payload)
    return root


def relative_affine(source_to_common, target_to_common):
    """Return source-to-target using crop-to-common homogeneous matrices."""
    return np.linalg.inv(target_to_common) @ source_to_common


def similarity_candidate(*, stain: str, depth_mm: float, score: float, pose: Similarity2D,
                         source_frame: str, policy: str, evidence: str, target_frame: str | None = None) -> dict:
    """Record a crop-to-atlas candidate independently of any review decision."""
    return {
        "stain": stain,
        "y_mm": float(depth_mm),
        "score": float(score),
        "policy": policy,
        "evidence": evidence,
        "transform": {
            "from": source_frame,
            "to": target_frame or f"mni_coronal_xz_mm:y={depth_mm:g}",
            "units": "mm",
            "pose": pose.as_dict(),
        },
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
