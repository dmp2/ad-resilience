"""Native MERFISH assets of the SEA-AD MTG release (public bucket), for a bounded two-section pilot.

Bucket ``sea-ad-spatial-transcriptomics`` (AWS Open Data, anonymous HTTPS), key layout
``middle-temporal-gyrus/<donor>/<specimen barcode>/<file>``; the specimen barcode is the h5ad
``Specimen Barcode`` and maps one-to-one to a ``Section``. Per specimen the bucket holds:

* ``cellpose-detected_transcripts.csv`` (0.3-2 GB): one row per decoded transcript, gene-major then fov
  order; columns ``barcode_id, global_x, global_y, global_z, x, y, fov, gene, transcript_id, cell_id``
  (µm global coordinates; fov-local pixels; ``cell_id`` = cellpose cell, -1 = unassigned). Blank barcodes are
  rows too.
* ``DAPI_Max.tif`` / ``PolyT_Max.tif`` (16-28 GB each; a few specimens also ``Aux1_Max.tif``): uncompressed
  16-bit single-strip BigTIFF max projections. No pixel <-> µm transform ships with them; it is estimated here
  by registering a coarse image overview to the transcript density (:func:`estimate_image_transform`).

No segmentation masks or boundary files are published for MTG. Whole images are not acquired: windows are read
with HTTP byte ranges (each image row of a window is one contiguous range), which keeps a pilot window to a few MB.
Every acquisition is recorded (key, ETag, size, byte ranges, sha256) in the specimen's ``acquisition_manifest.json``.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import struct
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .mtg_merfish import PROJECT

BUCKET = "https://sea-ad-spatial-transcriptomics.s3.us-west-2.amazonaws.com/"
REGION_PREFIX = "middle-temporal-gyrus"
NATIVE_ROOT = PROJECT / "data/raw/sea-ad/merfish/MTG_native"
TRANSCRIPTS = "cellpose-detected_transcripts.csv"


def key(donor: str, barcode: str, name: str) -> str:
    return f"{REGION_PREFIX}/{donor}/{barcode}/{name}"


def local_dir(donor: str, barcode: str) -> Path:
    return NATIVE_ROOT / donor / str(barcode)


def _request(k: str, headers: dict | None = None, method: str = "GET", retries: int = 4):
    url = BUCKET + urllib.parse.quote(k)
    for attempt in range(retries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}, method=method),
                                          timeout=120)
        except Exception:  # noqa: BLE001 - network retry
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt)


def head(k: str) -> dict:
    r = _request(k, method="HEAD")
    return {"key": k, "bytes": int(r.headers["Content-Length"]), "etag": r.headers.get("ETag", "").strip('"'),
            "last_modified": r.headers.get("Last-Modified")}


def ranged(k: str, start: int, stop: int) -> bytes:
    """Bytes [start, stop) of an object."""
    return _request(k, {"Range": f"bytes={start}-{stop - 1}"}).read()


def list_keys(prefix: str) -> pd.DataFrame:
    import re
    out, tok = [], None
    while True:
        q = {"list-type": "2", "prefix": prefix}
        if tok:
            q["continuation-token"] = tok
        t = urllib.request.urlopen(BUCKET + "?" + urllib.parse.urlencode(q), timeout=60).read().decode()
        out += [{"key": k, "bytes": int(s)} for k, s in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", t, re.S)]
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if not m:
            return pd.DataFrame(out)
        tok = m.group(1)


# --------------------------------------------------------------------------- manifest
def _manifest_path(donor: str, barcode: str) -> Path:
    return local_dir(donor, barcode) / "acquisition_manifest.json"


def record(donor: str, barcode: str, entry: dict) -> None:
    p = _manifest_path(donor, barcode)
    p.parent.mkdir(parents=True, exist_ok=True)
    m = json.loads(p.read_text()) if p.exists() else {"donor": donor, "specimen_barcode": str(barcode),
                                                      "bucket": BUCKET, "entries": []}
    entry = entry | {"retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    m["entries"] = [e for e in m["entries"] if e.get("local") != entry.get("local")] + [entry]
    p.write_text(json.dumps(m, indent=2))


# --------------------------------------------------------------------------- transcripts
def fetch_transcripts(donor: str, barcode: str, max_bytes: int) -> Path:
    """Stream the transcript table once; store it gzip-compressed (lossless) with the sha256 of the original bytes."""
    k = key(donor, barcode, TRANSCRIPTS)
    h = head(k)
    if h["bytes"] > max_bytes:
        raise SystemExit(f"{k}: {h['bytes'] / 1e9:.2f} GB exceeds the cap {max_bytes / 1e9:.2f} GB")
    out = local_dir(donor, barcode) / (TRANSCRIPTS + ".gz")
    out.parent.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256()
    n = 0
    with _request(k) as r, gzip.open(out.with_suffix(".gz.part"), "wb", compresslevel=4) as fh:
        while chunk := r.read(1 << 22):
            sha.update(chunk)
            fh.write(chunk)
            n += len(chunk)
    if n != h["bytes"]:
        raise SystemExit(f"{k}: received {n} of {h['bytes']} bytes")
    out.with_suffix(".gz.part").rename(out)
    record(donor, barcode, h | {"local": str(out.relative_to(PROJECT)), "kind": "whole object (gzip of original)",
                                "sha256_original": sha.hexdigest(), "bytes_received": n})
    return out


def read_transcripts(donor: str, barcode: str, usecols=None) -> pd.DataFrame:
    p = local_dir(donor, barcode) / (TRANSCRIPTS + ".gz")
    cols = usecols or ["global_x", "global_y", "fov", "gene", "cell_id"]
    dt = {"global_x": "float32", "global_y": "float32", "fov": "int32", "gene": "category", "cell_id": "int64",
          "x": "float32", "y": "float32", "global_z": "float32", "barcode_id": "int16"}
    return pd.read_csv(p, usecols=cols, dtype={c: dt[c] for c in cols if c in dt})


# --------------------------------------------------------------------------- images
def tiff_layout(k: str) -> dict:
    """Width, height, bits and strip offset of an uncompressed single-strip BigTIFF (read from its header)."""
    h = ranged(k, 0, 1 << 16)
    if h[:4] != b"II+\x00":
        raise ValueError(f"{k}: not a little-endian BigTIFF")
    off = struct.unpack("<Q", h[8:16])[0]
    n = struct.unpack("<Q", h[off:off + 8])[0]
    tags = {}
    for i in range(n):
        e = h[off + 8 + 20 * i: off + 28 + 20 * i]
        tag, typ = struct.unpack("<HH", e[:4])
        val = e[12:20]
        v = struct.unpack("<H", val[:2])[0] if typ == 3 else struct.unpack("<Q", val)[0]
        tags[tag] = v
    lay = {"width": tags[256], "height": tags[257], "bits": tags[258], "compression": tags[259],
           "strip_offset": tags[273], "rows_per_strip": tags[278]}
    if lay["compression"] != 1 or lay["rows_per_strip"] != lay["height"] or lay["bits"] != 16:
        raise ValueError(f"{k}: unexpected layout {lay}")
    return lay


def read_window(k: str, lay: dict, x0: int, y0: int, w: int, h: int, step: int = 1,
                workers: int = 16) -> tuple[np.ndarray, int]:
    """Pixels [y0:y0+h:step, x0:x0+w:step] of the image, one byte range per image row; returns (array, bytes)."""
    W = lay["width"]
    ys = range(max(0, y0), min(lay["height"], y0 + h), step)
    x0c, x1c = max(0, x0), min(W, x0 + w)

    def row(y):
        a = lay["strip_offset"] + 2 * (y * W + x0c)
        return ranged(k, a, a + 2 * (x1c - x0c))

    with ThreadPoolExecutor(workers) as ex:
        data = list(ex.map(row, ys))
    arr = np.stack([np.frombuffer(d, "<u2") for d in data])[:, ::step]
    return arr, sum(len(d) for d in data)


def estimate_image_transform(overview: np.ndarray, step: int, tx: pd.DataFrame,
                             scales=np.arange(9.10, 9.42, 0.02)) -> dict:
    """Pixel = s * µm + t: scale s and offset t that best align a coarse image overview with transcript density.

    ``overview`` is the image sampled every ``step`` pixels in x and y. For each candidate scale the transcript
    density is binned on the overview's grid and the offset found by FFT cross-correlation of the two
    (standardized, log) maps; the scale with the highest peak correlation wins.
    """
    from numpy.fft import fft2, ifft2
    img = np.log1p(overview.astype(float))
    img = (img - img.mean()) / img.std()
    best = None
    for s in scales:
        px = tx["global_x"].to_numpy() * s / step
        py = tx["global_y"].to_numpy() * s / step
        H, _, _ = np.histogram2d(py, px, bins=[np.arange(img.shape[0] + 1), np.arange(img.shape[1] + 1)])
        d = np.log1p(H)
        d = (d - d.mean()) / d.std()
        cc = np.real(ifft2(fft2(img) * np.conj(fft2(d)))) / img.size
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
        dy = iy if iy < img.shape[0] // 2 else iy - img.shape[0]
        dx = ix if ix < img.shape[1] // 2 else ix - img.shape[1]
        if best is None or cc.max() > best["corr"]:
            best = {"scale_px_per_um": float(s), "tx_px": float(dx * step), "ty_px": float(dy * step),
                    "corr": float(cc.max())}
    return best


def refine_transform(k: str, lay: dict, tx: pd.DataFrame, guess: dict, centres_um: list[tuple[float, float]],
                     half_um: float = 120.0, step: int = 4, search_um: float = 80.0) -> dict:
    """Refine pixel = s * µm + t from native-resolution windows (DAPI/PolyT vs transcript density).

    For each window centre the image is read at ``step`` px around the position predicted by ``guess`` (with a
    ``search_um`` margin) and cross-correlated with the transcript density binned on the same grid; the residual
    shift of each window gives a point correspondence. With >= 2 windows, scale and offset are re-fitted by least
    squares on the correspondences (one scale for x and y). Returns the fit, per-window shifts and bytes read.
    """
    from numpy.fft import fft2, ifft2
    s0, tx0, ty0 = guess["scale_px_per_um"], guess["tx_px"], guess["ty_px"]
    pts, nbytes = [], 0
    for cx, cy in centres_um:
        hw = int((half_um + search_um) * s0)
        px, py = int(cx * s0 + tx0), int(cy * s0 + ty0)
        img, nb = read_window(k, lay, px - hw, py - hw, 2 * hw, 2 * hw, step=step)
        nbytes += nb
        g = tx[(tx["global_x"].between(cx - half_um - search_um, cx + half_um + search_um)) &
               (tx["global_y"].between(cy - half_um - search_um, cy + half_um + search_um))]
        gx = (g["global_x"].to_numpy() * s0 + tx0 - (px - hw)) / step
        gy = (g["global_y"].to_numpy() * s0 + ty0 - (py - hw)) / step
        H, _, _ = np.histogram2d(gy, gx, bins=[np.arange(img.shape[0] + 1), np.arange(img.shape[1] + 1)])
        from scipy import ndimage
        a = np.log1p(img.astype(float))
        b = ndimage.gaussian_filter(H, 1.5)
        a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
        cc = np.real(ifft2(fft2(a) * np.conj(fft2(b)))) / a.size
        iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
        dy = iy if iy < a.shape[0] // 2 else iy - a.shape[0]
        dx = ix if ix < a.shape[1] // 2 else ix - a.shape[1]
        pts.append({"cx_um": cx, "cy_um": cy, "dx_px": dx * step, "dy_px": dy * step, "corr": float(cc.max()),
                    "px_x": cx * s0 + tx0 + dx * step, "px_y": cy * s0 + ty0 + dy * step})
    P = pd.DataFrame(pts)
    if len(P) >= 2:
        A = np.r_[np.c_[P["cx_um"], np.ones(len(P)), np.zeros(len(P))],
                  np.c_[P["cy_um"], np.zeros(len(P)), np.ones(len(P))]]
        y = np.r_[P["px_x"], P["px_y"]]
        s, t_x, t_y = np.linalg.lstsq(A, y, rcond=None)[0]
    else:
        s, t_x, t_y = s0, float(P["px_x"][0] - s0 * P["cx_um"][0]), float(P["px_y"][0] - s0 * P["cy_um"][0])
    return {"scale_px_per_um": float(s), "tx_px": float(t_x), "ty_px": float(t_y), "windows": P.to_dict("records"),
            "bytes_read": int(nbytes)}


def nuclei_from_dapi(dapi: np.ndarray, um_per_px: float, polyt: np.ndarray | None = None,
                     min_area_um2: float = 20.0, max_area_um2: float = 400.0) -> pd.DataFrame:
    """Simple nucleus detection in a DAPI window (smooth, Otsu threshold, split touching nuclei by distance peaks).

    Exploratory only: enough to count nuclei per mm² and read per-nucleus DAPI / PolyT intensity, not a
    segmentation. Returns one row per nucleus: centroid (window px), area µm², mean DAPI, mean PolyT.
    """
    from scipy import ndimage
    from skimage.filters import threshold_otsu
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed
    sm = ndimage.gaussian_filter(dapi.astype(float), 1.0 / um_per_px)
    fg = sm > threshold_otsu(sm)
    dist = ndimage.distance_transform_edt(fg)
    peaks = peak_local_max(dist, min_distance=max(1, int(3.0 / um_per_px)), labels=ndimage.label(fg)[0])
    markers = np.zeros(dist.shape, int)
    markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    lab = watershed(-dist, markers, mask=fg)
    idx = np.arange(1, lab.max() + 1)
    area = ndimage.sum(np.ones_like(lab), lab, idx) * um_per_px ** 2
    cy, cx = np.array(ndimage.center_of_mass(fg, lab, idx)).T
    out = pd.DataFrame({"cx_px": cx, "cy_px": cy, "area_um2": area,
                        "dapi": ndimage.mean(dapi.astype(float), lab, idx)})
    if polyt is not None:
        out["polyt"] = ndimage.mean(polyt.astype(float), lab, idx)
    return out[(out["area_um2"] >= min_area_um2) & (out["area_um2"] <= max_area_um2)].reset_index(drop=True)
